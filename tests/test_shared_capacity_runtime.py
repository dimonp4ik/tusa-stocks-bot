import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event, RLock, current_thread
from unittest.mock import patch
import pytest
from src import db,okx_trader as okx
from src.shared_capacity_store import CapacityStore,CapacityError
from src.shared_capacity_transport import LocalCapacityTransport,CapacityUnavailable
from src.shared_capacity_runtime import ReservationRefused, SharedCapacityRuntime


@pytest.fixture
def runtime(tmp_path,monkeypatch):
    monkeypatch.setattr(db,'DB_PATH',str(tmp_path/'intents.sqlite'))
    db.init_db();db.at_add_allowed(7,1)
    clock=[time.time()]
    store=CapacityStore(tmp_path/'shared.sqlite',clock=lambda:clock[0],startup_grace=0)
    transport=LocalCapacityTransport(store,'x'*48)
    store.sync('crypto',db.at_shared_instance_id(),[])
    store.sync('stocks','stocks-instance',[])
    runtime=SharedCapacityRuntime('crypto',transport=transport,clock=lambda:clock[0])
    runtime.test_clock=clock
    assert runtime.prepare(lambda _:None)
    return runtime


def positions():
    return dict(count=0,margin_usd=0.,inst_ids=[],margin_by_inst={})


def account():
    return okx.account_key({'account_uid':'123'})


def intent():
    return db.at_create_entry_intent(1,7,'TEST-X','LONG',1.,100.,3.,99.,'entry-1',account_key=account())


def begin(runtime,pos_id):
    cid=runtime.reserve(pos_id,account(),'TEST-X','entry-1',3.,positions(),100.,runtime.clock())
    runtime.begin(cid,positions(),100.,runtime.clock())
    return cid['claim_id']


def test_entry_resize_is_persisted_before_claim_and_refused_afterward(runtime):
    pos_id = intent()
    assert db.at_resize_unsent_entry(pos_id, .38, 100.01, 3.81)
    with db._conn() as conn:
        saved = conn.execute(
            "SELECT sz, entry_px, margin_usd FROM autotrade_positions WHERE id = ?", (pos_id,),
        ).fetchone()
    assert tuple(saved) == (.38, 100.01, 3.81)
    runtime.reserve(pos_id, account(), 'TEST-X', 'entry-1', 3.81, positions(), 128., runtime.clock())
    assert not db.at_resize_unsent_entry(pos_id, .37, 100., 3.7)


def test_lost_begin_response_leaves_claim_until_closed_unsent_reconciliation(runtime):
    pos_id=intent()
    real=runtime.transport.call
    def lost(action,payload):
        result=real(action,payload)
        if action=='begin':
            raise CapacityUnavailable('response lost')
        return result
    runtime.transport.call=lost
    with pytest.raises(CapacityUnavailable):
        begin(runtime,pos_id)
    assert runtime.transport.store.status()['active_claims']==1
    assert db.at_shared_positions()[0]['entry_submit_started_at']==0
    db.at_close_position(pos_id,'ENTRY_SHARED_REFUSED')
    runtime.transport.call=real
    runtime.maintenance(lambda _:None)
    assert runtime.transport.store.status()['active_claims']==0
    assert db.at_shared_positions()==[]


def test_submitted_closed_claim_is_retained_until_terminal_order_and_two_flat_reads(runtime):
    pos_id=intent();begin(runtime,pos_id)
    assert db.at_mark_entry_submitting(pos_id)
    db.at_close_position(pos_id,'EXCHANGE_CLOSED')
    runtime.test_clock[0]+=91
    with (patch.object(okx,'get_account_configuration',return_value=(True,{'account_uid':'123'})),
          patch.object(okx,'get_order_by_client_id',return_value=(True,{'state':'filled','instId':'TEST-X'})),
          patch.object(okx,'pending_entries_clear',return_value=(True,None)),
          patch.object(okx,'get_position_size',side_effect=[(True,0),(True,1)])):
        runtime.maintenance(lambda _:{'test':True})
    assert runtime.transport.store.status()['active_claims']==1
    with (patch.object(okx,'get_account_configuration',return_value=(True,{'account_uid':'123'})),
          patch.object(okx,'get_order_by_client_id',return_value=(True,{'state':'filled','instId':'TEST-X'})),
          patch.object(okx,'pending_entries_clear',return_value=(True,None)) as pending,
          patch.object(okx,'get_position_size',return_value=(True,0)) as sizes):
        runtime.maintenance(lambda _:{'test':True})
    assert sizes.call_count==2
    pending.assert_called_once_with({'test':True},inst_id='TEST-X')
    assert runtime.transport.store.status()['active_claims']==0
    assert db.at_shared_positions()==[]


def test_close_proof_batch_does_not_spend_slots_on_too_recent_orders(runtime):
    intents = []
    for i in range(3):
        symbol = f"TEST{i}-X"
        client = f"entry-{i}"
        pos = db.at_create_entry_intent(i + 1, 7, symbol, "LONG", 1., 100., 3., 99.,
                                       client, account_key=account())
        claim = runtime.reserve(pos, account(), symbol, client, 3., positions(), 100., runtime.clock())
        runtime.begin(claim, positions(), 100., runtime.clock())
        assert db.at_mark_entry_submitting(pos)
        db.at_close_position(pos, "EXCHANGE_CLOSED")
        intents.append(pos)
    with db._conn() as conn:
        conn.execute("UPDATE autotrade_positions SET opened_at = ? WHERE id = ?",
                     (runtime.clock() - 91, intents[-1]))
    with patch.object(runtime, "_release_closed") as verify:
        runtime.maintenance(lambda _: {"test": True})
    verify.assert_called_once()
    assert verify.call_args.args[0]["id"] == intents[-1]
    assert runtime.transport.store.status()["active_claims"] == 3


def test_account_refusal_preserves_known_reason_and_hides_unknown_reply(runtime):
    pos_id = intent()
    begin(runtime, pos_id)
    with pytest.raises(ReservationRefused) as refused:
        runtime.reserve(999, account(), "TEST-X", "entry-2", 3., positions(), 100., runtime.clock())
    assert refused.value.reason == "instrument_occupied"
    with patch.object(runtime.transport, "call", return_value={"allowed": False, "reason": "arbitrary response"}):
        with pytest.raises(ReservationRefused) as unknown:
            runtime.reserve(999, account(), "TEST-X", "entry-2", 3., positions(), 100., runtime.clock())
    assert unknown.value.reason == "unavailable"
    assert "arbitrary response" not in str(unknown.value)


@pytest.mark.parametrize('pending,released',[
    ([],True),
    ([dict(instType='FUTURES',instId='TEST-X',reduceOnly='true')],True),
    ([dict(instType='FUTURES',instId='TEST-X',reduceOnly='false')],False),
    ([dict(instType='FUTURES',instId='OTHER-X',reduceOnly='true')],False),
])
def test_closed_claim_uses_its_instrument_pending_orders(runtime,pending,released):
    pos_id=intent();begin(runtime,pos_id);db.at_mark_entry_submitting(pos_id)
    db.at_close_position(pos_id,'EXCHANGE_CLOSED')
    runtime.test_clock[0]+=91
    other_entry=dict(instType='FUTURES',instId='OTHER-X',reduceOnly='false')

    def exchange(creds,method,path,params=None):
        assert method=='GET'
        if path.endswith('/orders-pending'):
            if params.get('instId') is None:
                return True,[other_entry]
            assert params=={'limit':'100','instType':'FUTURES','instId':'TEST-X'}
            return True,pending
        if path.endswith('/positions'):
            assert params=={'instId':'TEST-X'}
            return True,[]
        if path.endswith('/order'):
            return True,[dict(ordId='42',clOrdId='entry-1',instId='TEST-X',state='filled')]
        raise AssertionError(path)

    with (patch.object(okx,'get_account_configuration',return_value=(True,{'account_uid':'123'})),
          patch.object(okx,'_request',side_effect=exchange)):
        runtime.maintenance(lambda _:{'test':True})
        assert okx.get_open_position_margin({})[0] is False
    assert runtime.transport.store.status()['active_claims']==int(not released)


@pytest.mark.parametrize('days,match,released',[
    (0,'exact',True),(12,'exact',True),(0,'absent',False),
    (0,'duplicated',False),(0,'foreign',False),(0,'old',False),(0,'live',False),
])
def test_closed_claim_recovers_only_a_verified_history_entry(runtime,days,match,released):
    pos_id=intent();begin(runtime,pos_id);db.at_mark_entry_submitting(pos_id)
    db.at_close_position(pos_id,'EXCHANGE_CLOSED')
    runtime.test_clock[0]+=days*86400+91
    row=db.at_shared_positions()[0]
    submitted=row['entry_submit_started_at']
    historical=dict(ordId='42',clOrdId='entry-1',instId='TEST-X',instType='FUTURES',
                    tdMode='isolated',ordType='market',state='filled',cTime=str(int(submitted*1000)))
    history={
        'absent':[], 'duplicated':[historical,historical],
        'foreign':[dict(historical,instId='OTHER-X')],
        'old':[dict(historical,cTime=str(int((submitted-61)*1000)))],
        'live':[dict(historical,state='live')], 'exact':[historical],
    }[match]
    path='/api/v5/trade/orders-history'+('-archive' if days else '')
    with (patch.object(okx,'get_account_configuration',return_value=(True,{'account_uid':'123'})),
          patch.object(okx,'get_order_by_client_id',return_value=(False,'Order does not exist (code 51603)')),
          patch.object(okx,'_request',return_value=(True,history)) as request,
          patch.object(okx,'pending_entries_clear',return_value=(True,None)),
          patch.object(okx,'get_position_size',return_value=(True,0))):
        runtime._release_closed(row,lambda _:{'test':True})
    request.assert_called_once()
    assert request.call_args.args[2]==path
    assert runtime.transport.store.status()['active_claims']==int(not released)


def test_closed_submitted_claim_is_seeded_after_coordinator_database_replacement(runtime,tmp_path):
    pos_id=intent();begin(runtime,pos_id)
    db.at_mark_entry_submitting(pos_id);db.at_close_position(pos_id,'EXCHANGE_CLOSED')
    old_epoch=runtime.epoch
    replacement=CapacityStore(tmp_path/'replacement.sqlite',clock=runtime.clock,startup_grace=0)
    runtime.transport=LocalCapacityTransport(replacement,'x'*48)
    runtime.maintenance(lambda _:None)
    assert runtime.epoch!=old_epoch
    assert replacement.status()['active_claims']==1
    assert not runtime.ready  # the second service has not synchronized
    assert db.at_shared_positions()[0]['shared_epoch']==runtime.epoch


def test_closed_unsent_claims_are_released_during_entry_preparation(runtime):
    for instrument in ("TEST0-X", "TEST1-X", "TEST2-X"):
        pos = db.at_create_entry_intent(1, 7, instrument, "LONG", 1., 100., 3., 99.,
                                       instrument, account_key=account())
        claim = runtime.reserve(pos, account(), instrument, instrument, 3.,
                                positions(), 100., runtime.clock())
        runtime.begin(claim, positions(), 100., runtime.clock())
        assert db.at_release_unsent_entry(pos)
    assert runtime.transport.store.status()['active_claims'] == 3
    runtime.test_clock[0] += 21
    with patch.object(runtime, '_release_closed') as verify:
        assert runtime.prepare(lambda _: None)
    verify.assert_not_called()
    assert runtime.transport.store.status()['active_claims'] == 0
    assert db.at_shared_positions() == []


def test_lost_sync_release_response_is_recovered_without_resurrection(runtime):
    pos_id=intent();begin(runtime,pos_id)
    db.at_close_position(pos_id,'ENTRY_UNSENT')
    real=runtime.transport.call
    def lost(action,payload):
        result=real(action,payload)
        if action=='sync':raise CapacityUnavailable('response lost')
        return result
    runtime.transport.call=lost
    runtime.maintenance(lambda _:None)
    assert runtime.transport.store.status()['active_claims']==0
    assert len(db.at_shared_positions())==1
    runtime.transport.call=real
    runtime.maintenance(lambda _:None)
    assert db.at_shared_positions()==[]


def test_completed_release_does_not_invalidate_concurrent_sync(runtime, monkeypatch):
    pos_id = intent()
    begin(runtime, pos_id)
    assert db.at_mark_entry_submitting(pos_id)
    db.at_close_position(pos_id, 'EXCHANGE_CLOSED')
    runtime.test_clock[0] += 91
    row = db.at_shared_positions()[0]
    sync_read = Event()
    release_ready_to_bind = Event()
    release_thread = None
    real_call = runtime.transport.call
    real_mark = db.at_mark_shared_released

    class ObservedLock:
        lock = RLock()

        def __enter__(self):
            if current_thread() is release_thread:
                release_ready_to_bind.set()
            return self.lock.__enter__()

        def __exit__(self, *exc):
            return self.lock.__exit__(*exc)

    def call(action, payload):
        result = real_call(action, payload)
        if action == 'sync':
            assert not result['released']
            sync_read.set()
            assert release_ready_to_bind.wait(5)
        return result

    def mark(*args):
        result = real_mark(*args)
        release_ready_to_bind.set()
        return result

    def release():
        nonlocal release_thread
        release_thread = current_thread()
        runtime._release_closed(row, lambda _: {'test': True})

    monkeypatch.setattr(db, 'at_get', lambda _: {'active': 1})
    monkeypatch.setattr(okx, 'get_account_configuration', lambda _: (True, {'account_uid': '123'}))
    monkeypatch.setattr(okx, 'get_position_size', lambda *_: (True, 0))
    monkeypatch.setattr(okx, 'get_entry_order_for_release', lambda *_, **__: (True, {'state': 'filled'}))
    monkeypatch.setattr(okx, 'pending_entries_clear', lambda *_, **__: (True, None))
    monkeypatch.setattr(runtime, 'lock', ObservedLock())
    monkeypatch.setattr(runtime.transport, 'call', call)
    monkeypatch.setattr(db, 'at_mark_shared_released', mark)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sync = pool.submit(runtime.maintenance, lambda _: None, reconcile=False)
        assert sync_read.wait(5)
        pool.submit(release).result(timeout=5)
        sync.result(timeout=5)

    assert runtime.transport.store.status()['active_claims'] == 0
    assert db.at_shared_positions() == []
    assert runtime.ready and runtime.error is None


def test_duplicate_release_keeps_first_confirmed_timestamp(runtime, monkeypatch, caplog):
    pos_id = intent()
    claim_id = begin(runtime, pos_id)
    db.at_close_position(pos_id, 'ENTRY_UNSENT')
    first = runtime.clock()
    monkeypatch.setattr(db.time_mod, 'time', lambda: first)
    with caplog.at_level('INFO', logger=db.__name__):
        assert db.at_mark_shared_released(pos_id, claim_id, runtime.epoch)
        monkeypatch.setattr(db.time_mod, 'time', lambda: first + 60)
        assert not db.at_mark_shared_released(pos_id, claim_id, runtime.epoch)
    with db._conn() as conn:
        release_time = conn.execute('SELECT shared_released_at FROM autotrade_positions WHERE id=?',
                                    (pos_id,)).fetchone()[0]
    assert release_time == first
    records = [r for r in caplog.records if r.message.startswith('Shared claim release committed')]
    assert [r.message for r in records] == [
        f'Shared claim release committed position={pos_id} released_ms={round(first * 1000)}']


def test_malformed_successful_reservation_cannot_authorize_order_submission(runtime):
    pos_id=intent();real=runtime.transport.call
    runtime.transport.call=lambda action,payload:dict(allowed=True) if action=='reserve' else real(action,payload)
    with pytest.raises(CapacityError):
        begin(runtime,pos_id)
    assert db.at_shared_positions()[0]['shared_claim_id'] is None


def test_local_claim_cannot_be_rebound_to_another_account(runtime):
    pos_id=intent();cid=begin(runtime,pos_id)
    assert not db.at_set_shared_claim(pos_id,cid,runtime.epoch,'0'*64)
    assert db.at_shared_positions()[0]['account_key']==account()


def test_wrong_but_well_formed_claim_id_is_rejected_at_begin(runtime):
    store=runtime.transport.store
    other=store.reserve('crypto',runtime.epoch,dict(account='0'*64,instrument='OTHER-X',intent='other',margin=3.),
        dict(positions(),equity=100.,captured_at=runtime.clock()))
    pos_id=intent();real=runtime.transport.call
    def wrong_id(action,payload):
        answer=real(action,payload)
        return answer|{'claim_id':other['claim_id']} if action=='reserve' else answer
    runtime.transport.call=wrong_id
    with pytest.raises(CapacityError,match='identity'):
        begin(runtime,pos_id)
    assert store.status()['active_claims']==2


def test_invalid_enabled_configuration_never_falls_back_to_independent_entries(monkeypatch):
    monkeypatch.setenv('SHARED_CAPACITY_MODE','invalid')
    runtime=SharedCapacityRuntime('crypto')
    runtime.initialize()
    assert runtime.enabled
    assert not runtime.prepare(lambda _:None)
    assert 'не готова' in runtime.status_text()


def test_successful_eu_probe_does_not_authorize_entry_on_wrong_order_host(runtime):
    pos_id=db.at_create_entry_intent(1,7,'TEST-X','LONG',1.,100.,3.,99.,'old-entry')
    assert db.at_mark_entry_submitting(pos_id)
    def config(creds,**kwargs):
        if kwargs.get('base_url')=='https://eea.okx.com':
            return True,{'account_uid':'123'}
        return False,"API key doesn't exist (code 50119)"
    with patch.object(okx,'get_account_configuration',side_effect=config) as calls,\
            patch.object(okx,'_base_url',return_value='https://my.okx.com'):
        runtime.maintenance(lambda _:{'test':True})
        assert calls.call_count==2
        assert not runtime.ready and runtime.error
        runtime.maintenance(lambda _:{'test':True})
        assert calls.call_count==3  # probe is throttled; config still checked
    assert runtime.transport.store.status()['active_claims']==0


@pytest.mark.parametrize('error',['Order failed (sCode 51008)', 'Order expired (code 50037)',
                                  'Request deadline expired (sCode 50036)'])
def test_definitive_rejection_does_not_leave_a_permanent_claim(runtime, error):
    pos_id=intent();begin(runtime,pos_id);db.at_mark_entry_submitting(pos_id)
    db.at_close_position(pos_id,'ENTRY_REJECTED',error=error)
    runtime.test_clock[0]+=91
    with (patch.object(okx,'get_account_configuration',return_value=(True,{'account_uid':'123'})),
          patch.object(okx,'get_order_by_client_id') as order,
          patch.object(okx,'pending_entries_clear',return_value=(True,None)),
          patch.object(okx,'get_position_size',return_value=(True,0))):
        runtime.maintenance(lambda _:{'test':True})
    order.assert_not_called()
    assert runtime.transport.store.status()['active_claims']==0
    assert db.at_shared_positions()==[]


@pytest.mark.parametrize('code',['51008','50036','50037'])
def test_nested_okx_error_preserves_definitive_rejection_code(code):
    reply=dict(code='1',msg='All operations failed',data=[dict(sCode=code,sMsg='Order refused',ordId='')])
    with patch.object(okx.requests,'post',return_value=type('Reply',(),{'json':lambda _:reply})()):
        allowed,error=okx.place_market_entry(dict(api_key='test',api_secret='test',passphrase='test'),
            'TEST-X','LONG',1,'test-order')
    assert not allowed and error.endswith(f'(sCode {code})')


def test_dispatch_aborted_before_any_request_releases_claim_without_broker_lookup(runtime):
    pos_id=intent();begin(runtime,pos_id);assert db.at_mark_entry_submitting(pos_id)
    assert db.at_abort_entry_before_request(pos_id)
    assert not db.at_abort_entry_before_request(pos_id)
    with patch.object(okx,'get_position_size') as position:
        runtime.maintenance(lambda _:{'test':True})
    position.assert_not_called()
    assert runtime.transport.store.status()['active_claims']==0
    assert db.at_shared_positions()==[]


@pytest.mark.parametrize('outer,inner',[('50037','0'),('1','50037'),('0','50036')])
def test_order_id_with_expiry_code_requires_ambiguous_order_reconciliation(outer, inner):
    reply = dict(code=outer, data=[dict(sCode=inner, ordId='12345')])
    with patch.object(okx.requests,'post',return_value=type('Reply',(),{'json':lambda _:reply})()):
        allowed,error=okx.place_market_entry(dict(api_key='test',api_secret='test',passphrase='test'),
            'TEST-X','LONG',1,'test-order')
    assert not allowed and okx.is_ambiguous_request_error(error)


def inactive_legacy_position():
    db.at_add_allowed(8, 1)
    db.at_set_active(8, False)
    return db.at_log_position(99, 8, 'LEGACY-X', 'LONG', 1., 100., 3., 'old-stop', 99.)


def test_inactive_unbound_legacy_key_cannot_block_a_current_account(runtime):
    old_id = inactive_legacy_position()
    before = next(r for r in db.at_shared_positions() if r['id'] == old_id)
    with patch.object(okx, 'get_account_configuration') as lookup:
        runtime.maintenance(lambda _: None)
    lookup.assert_not_called()
    assert runtime.ready and runtime.legacy_unbound_count == 1
    after = next(r for r in db.at_shared_positions() if r['id'] == old_id)
    assert after == before  # no invented UID, closure, claim or release
    assert begin(runtime, intent())
    assert runtime.transport.store.status()['active_claims'] == 1


def test_broker_positions_still_count_when_legacy_rows_cannot_be_identified(runtime):
    inactive_legacy_position()
    runtime.maintenance(lambda _: None)
    assert runtime.ready
    view = dict(count=11, margin_usd=33., inst_ids=['LEGACY-X'] + [f'OTHER-{i}' for i in range(10)],
                margin_by_inst={'LEGACY-X': 3.} | {f'OTHER-{i}': 3. for i in range(10)})
    store = runtime.transport.store
    snapshot = dict(view, equity=100., captured_at=runtime.clock())
    duplicate = store.reserve('crypto', runtime.epoch,
        dict(account=account(), instrument='LEGACY-X', intent='duplicate', margin=3.), snapshot)
    assert duplicate['reason'] == 'instrument_occupied'
    claim = runtime.reserve(intent(), account(), 'TEST-X', 'entry-1', 3., view, 100., runtime.clock())
    runtime.begin(claim, view, 100., runtime.clock())
    overflow = store.reserve('stocks', runtime.epoch,
        dict(account=account(), instrument='STOCK-X', intent='stock-entry', margin=3.), snapshot)
    assert overflow['reason'] == 'position_limit'


@pytest.mark.parametrize('kind', ['active', 'missing_user', 'submission_marker', 'claim_binding'])
def test_uncertain_live_or_submitted_intent_is_not_excluded_from_migration(runtime, kind):
    old_id = inactive_legacy_position()
    if kind == 'active':
        db.at_set_active(8, True)
    else:
        with db._conn() as c:
            if kind == 'missing_user':
                c.execute('DELETE FROM autotrade_users WHERE user_id=8')
            elif kind == 'submission_marker':
                c.execute('UPDATE autotrade_positions SET entry_submit_started_at=1 WHERE id=?', (old_id,))
            else:
                c.execute('UPDATE autotrade_positions SET shared_claim_id=? WHERE id=?', ('a' * 32, old_id))
    runtime.maintenance(lambda _: None)
    assert not runtime.ready and runtime.error


def test_known_account_for_inactive_owner_still_seeds_and_holds_its_position(runtime):
    old_id = inactive_legacy_position()
    with db._conn() as c:
        c.execute('UPDATE autotrade_positions SET account_key=? WHERE id=?', (account(), old_id))
    runtime.maintenance(lambda _: None)
    assert runtime.ready
    assert runtime.transport.store.status()['active_claims'] == 1
    with pytest.raises(CapacityError, match='refused'):
        runtime.reserve(intent(), account(), 'LEGACY-X', 'entry-1', 3., positions(), 100., runtime.clock())
