import json
import time
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock,patch
import pytest
from src import autotrader as at
from src.shared_capacity_runtime import ReservationRefused
from src.shared_capacity_transport import CapacityUnavailable


def entry_harness(prepare=True,reserve_error=False,begin_error=False,expire=False,
                  refresh_ask=None, *, native_direction=None, backing_level=None,
                  submit_allowed=True, latest_equity=None, resize_allowed=True,
                  dispatch_delay=None, refusal_code=None, previous_position=None, execution_book=None):
    spec=dict(ctVal=1,lotSz=.001,minSz=.001,tickSz=.01)
    sig=dict(id=1,symbol='TEST',direction='LONG',entry_price=100,sl=98,tp1=102,tp2=110)
    if native_direction is not None:
        sig.update(source='stock_xperp_native_shadow', direction=native_direction,
                   strategy_entry_bar_ts=time.time(), _native_backing_level=backing_level)
        if native_direction == 'SHORT':
            sig.update(sl=102, tp1=98, tp2=90)
    shared=SimpleNamespace(enabled=True,prepare=Mock(return_value=prepare),
        reserve=Mock(return_value='a'*32),begin=Mock(),maintenance=Mock())
    if reserve_error:shared.reserve.side_effect=CapacityUnavailable('lost reserve response')
    if refusal_code:shared.reserve.side_effect=ReservationRefused(refusal_code)
    if begin_error:shared.begin.side_effect=CapacityUnavailable('lost begin response')
    clock=[100.]
    wall = [time.time()]
    if expire:shared.begin.side_effect=lambda *args:clock.__setitem__(0,116.)
    if refresh_ask is not None:
        shared.begin.side_effect=lambda *args:wall.__setitem__(0,wall[0]+4)
    with ExitStack() as stack:
        for name,value in [('_creds_of',{'test':True}),('at_has_open_position',False),
            ('at_set_balance',None),('get_bot_state',None),
            ('set_signal_size_mult',None),('at_all_open_positions',[]),('_dm',None)]:
            stack.enter_context(patch.object(at,name,return_value=value))
        shared.skip = stack.enter_context(patch.object(at,'_entry_skip'))
        for name,value in [('validate_autotrade_account',(True,dict(account_uid='123',position_mode='net_mode'))),
            ('get_balance',(True,128.)),('get_open_position_margin',(True,dict(count=0,inst_ids=(),margin_usd=0.,margin_by_inst={}))),
            ('get_xperp_spec',spec),('get_last_price',100.),('get_position_size',(True,0)),
            ('ensure_leverage',(True,None)),('get_order_book',dict(ts=time.time()*1000,
                bids=[[99.99,1000]],asks=[[100.01,1000]]))]:
            stack.enter_context(patch.object(at.okx,name,return_value=value))
        shared.record_risk = stack.enter_context(patch.object(at, 'set_bot_state'))
        stack.enter_context(patch.object(at, 'AUTOTRADE_MAX_DAILY_LOSS', .01))
        stack.enter_context(patch.object(at, 'AUTOTRADE_MAX_DRAWDOWN', .03))
        if latest_equity is not None:
            at.okx.get_balance.side_effect = [(True, 128.), (True, latest_equity)]
        if execution_book is not None:
            at.okx.get_order_book.return_value = dict(execution_book, ts=time.time()*1000)
        if previous_position is not None:
            old = dict(id=19, user_id=7, inst_id="OTHER-X", status="OPEN")
            own = dict(id=91, user_id=7, inst_id="TEST-X", status="ENTRY_PENDING")
            first = dict(count=1, inst_ids=("OTHER-X",), margin_usd=3., margin_by_inst={"OTHER-X": 3.})
            latest = dict(count=0, inst_ids=(), margin_usd=0., margin_by_inst={})
            at.okx.get_open_position_margin.side_effect = [(True, first), (True, latest)]
            current = [own]
            if previous_position in {"OPEN", "ENTRY_PENDING"}:
                current.append(dict(old, status=previous_position))
            if previous_position == "DB_ERROR":
                current = RuntimeError("position read failed")
            at.at_all_open_positions.side_effect = [[old], current]
        stack.enter_context(patch.object(at,'_shared_capacity',shared))
        stack.enter_context(patch.object(at.time,'monotonic',side_effect=lambda:clock[0]))
        if refresh_ask is not None or dispatch_delay is not None:
            stack.enter_context(patch.object(at.time,'time',side_effect=lambda:wall[0]))
        if refresh_ask is not None:
            at.okx.get_order_book.side_effect = [
                dict(ts=wall[0]*1000, bids=[[99.99,1000]], asks=[[100.01,1000]]),
                dict(ts=(wall[0]+4)*1000, bids=[[refresh_ask-.02,1000]], asks=[[refresh_ask,1000]]),
            ]
        create=stack.enter_context(patch.object(at,'at_create_entry_intent',return_value=91))
        shared.resize = stack.enter_context(patch.object(at,'at_resize_unsent_entry',return_value=resize_allowed))
        mark=stack.enter_context(patch.object(at,'at_mark_entry_submitting',return_value=submit_allowed))
        shared.abort_dispatch = stack.enter_context(patch.object(
            at, 'at_abort_entry_before_request', return_value=True))
        if dispatch_delay is not None:
            def slow_claim(*args, **kwargs):
                if dispatch_delay == 'book':
                    wall[0] += 4
                elif dispatch_delay == 'account':
                    clock[0] += 16
                return submit_allowed
            mark.side_effect = slow_claim
        shared.release_unsent=stack.enter_context(patch.object(at,'at_release_unsent_entry'))
        close=stack.enter_context(patch.object(at,'at_close_position'))
        order=stack.enter_context(patch.object(at.okx,'place_market_entry',return_value=(False,'rejected')))
        at._open_for_user(dict(user_id=7,size_mode='percent',size_value=3),sig,'TEST-X','TEST')
    return shared,create,mark,close,order


@pytest.mark.parametrize('failure',['reserve','begin'])
def test_shared_network_failure_closes_only_unsent_intent_and_never_places_order(failure):
    shared,create,mark,close,order=entry_harness(reserve_error=failure=='reserve',begin_error=failure=='begin')
    create.assert_called_once();mark.assert_not_called();order.assert_not_called()
    close.assert_called_once_with(91,'ENTRY_SHARED_REFUSED')
    if failure=='reserve':shared.begin.assert_not_called()


def test_unready_coordinator_refuses_before_creating_entry():
    _,create,mark,close,order=entry_harness(prepare=False)
    create.assert_not_called();mark.assert_not_called();close.assert_not_called();order.assert_not_called()


def test_depth_rejection_shows_fill_price_range_before_any_claim_or_order():
    book = dict(bids=[[99.99, 10]], asks=[[100.01, .2], [100.07, 10]])
    shared, create, mark, _, order = entry_harness(execution_book=book)
    create.assert_not_called()
    shared.reserve.assert_not_called()
    mark.assert_not_called()
    order.assert_not_called()
    message = shared.skip.call_args.args[4]
    assert "среднее" in message
    assert "по худшей цене 0.0600%, предел 0.0500%" in message


def test_reservation_refusal_reports_position_limit_and_sends_no_order():
    shared, _, mark, close, order = entry_harness(refusal_code="position_limit")
    mark.assert_not_called()
    order.assert_not_called()
    close.assert_called_once_with(91, "ENTRY_SHARED_REFUSED")
    assert "position_limit" in shared.skip.call_args.args[3]
    assert "лимит позиций на общем счёте" in shared.skip.call_args.args[4]


def test_confirmed_close_during_preflight_allows_other_instrument_through_shared_checks():
    shared, create, mark, _, order = entry_harness(previous_position="CLOSED")
    create.assert_called_once()
    shared.reserve.assert_called_once()
    shared.begin.assert_called_once()
    mark.assert_called_once()
    order.assert_called_once()


@pytest.mark.parametrize("old_state", ["OPEN", "ENTRY_PENDING", "DB_ERROR"])
def test_unresolved_position_snapshot_mismatch_remains_fail_closed(old_state):
    shared, create, mark, close, order = entry_harness(previous_position=old_state)
    create.assert_called_once()
    shared.reserve.assert_not_called()
    mark.assert_not_called()
    order.assert_not_called()
    close.assert_called_once_with(91, "ENTRY_SNAPSHOT_EXPIRED")


def test_confirmed_close_during_preflight_does_not_override_shared_capacity():
    shared, _, mark, close, order = entry_harness(previous_position="CLOSED", refusal_code="position_limit")
    shared.reserve.assert_called_once()
    mark.assert_not_called()
    order.assert_not_called()
    close.assert_called_once_with(91, "ENTRY_SHARED_REFUSED")


def test_signal_closed_during_reservation_never_submits_to_okx():
    shared,create,mark,_,order=entry_harness(submit_allowed=False)
    create.assert_called_once()
    shared.begin.assert_called_once()
    assert mark.call_args.kwargs['expected_signal_id'] == 1
    order.assert_not_called()
    shared.release_unsent.assert_called_once_with(91)


def test_snapshot_that_expires_during_shared_claim_is_not_submitted():
    _,create,mark,close,order=entry_harness(expire=True)
    create.assert_called_once();mark.assert_not_called();order.assert_not_called()
    close.assert_called_once_with(91,'ENTRY_SHARED_EXPIRED')


@pytest.mark.parametrize('which',['book','account'])
def test_proof_expiring_during_local_claim_never_reaches_okx(which):
    shared, _, mark, close, order = entry_harness(dispatch_delay=which)
    mark.assert_called_once()
    shared.abort_dispatch.assert_called_once_with(91)
    close.assert_not_called()
    order.assert_not_called()


def test_fresh_entry_is_submitted_with_a_short_exchange_deadline():
    shared, _, _, _, order = entry_harness(dispatch_delay='none')
    shared.abort_dispatch.assert_not_called()
    end = order.call_args.kwargs['deadline_ms']
    assert 0 < end-time.time()*1000 <= 3_000


def test_stale_book_refresh_still_refuses_entry_outside_bracket():
    _,create,mark,close,order=entry_harness(refresh_ask=102.01)
    create.assert_called_once();mark.assert_not_called();order.assert_not_called()
    close.assert_called_once_with(91,'ENTRY_BOOK_CHANGED')


def test_stale_book_refresh_can_reduce_quantity_inside_reserved_margin():
    shared, create, mark, _, order = entry_harness(refresh_ask=100.99)
    assert create.call_args.args[4] == .383
    assert shared.reserve.call_args.args[4] == pytest.approx(3.84)
    assert mark.call_args.kwargs['refreshed_entry'] == pytest.approx((.380, 100.99))
    assert order.call_args.args[3] == .380


@pytest.mark.parametrize(('latest_equity', 'reason'), [(125., 'daily loss limit'), (123., 'drawdown limit')])
def test_new_loss_limit_breach_persists_and_closes_intent_before_reserving(latest_equity, reason):
    shared, create, mark, close, order = entry_harness(latest_equity=latest_equity)
    create.assert_called_once()
    close.assert_called_once_with(91, 'ENTRY_LATE_RISK_REFUSED')
    shared.reserve.assert_not_called()
    shared.begin.assert_not_called()
    mark.assert_not_called()
    order.assert_not_called()
    state_key, snapshot = shared.record_risk.call_args.args
    assert state_key == 'risk_guard:7'
    assert json.loads(snapshot)['last_block'] == reason
    assert json.loads(snapshot)['equity'] == latest_equity


@pytest.mark.parametrize(('latest_equity', 'contracts'), [(127., .380), (127.9, .383), (129., .386)])
def test_entry_quantity_and_shared_margin_use_latest_equity(latest_equity, contracts):
    shared, create, mark, _, order = entry_harness(latest_equity=latest_equity)
    shared.reserve.assert_called_once()
    mark.assert_called_once()
    expected_margin = latest_equity*.03
    assert create.call_args.args[4] == .383
    assert shared.resize.call_args.args == pytest.approx((91, contracts, 100.01, expected_margin))
    assert shared.reserve.call_args.args[4] == pytest.approx(expected_margin)
    assert order.call_args.args[3] == contracts


def test_resize_refusal_never_reserves_or_submits():
    shared, _, mark, _, order = entry_harness(latest_equity=127., resize_allowed=False)
    shared.release_unsent.assert_called_once_with(91)
    shared.reserve.assert_not_called()
    mark.assert_not_called()
    order.assert_not_called()


def test_stale_book_refresh_can_pass_with_the_same_reserved_quantity():
    _,create,mark,_,order=entry_harness(refresh_ask=100.0)
    mark.assert_called_once()
    assert order.call_args.args[3] == create.call_args.args[4] == .383


@pytest.mark.parametrize('direction,level', [('LONG', 100.05), ('SHORT', 99.95)])
def test_native_entry_refuses_a_book_beyond_the_original_backing_level(direction,level):
    shared,create,mark,close,order=entry_harness(native_direction=direction,backing_level=level)
    create.assert_not_called();mark.assert_not_called();close.assert_not_called();order.assert_not_called()
    assert 'пробила опорный уровень' in shared.skip.call_args.args[3]


@pytest.mark.parametrize('direction,ask', [('LONG', 99.99), ('SHORT', 100.04)])
def test_native_backing_is_checked_again_after_shared_reservation(direction,ask):
    shared,create,mark,close,order=entry_harness(refresh_ask=ask,native_direction=direction,backing_level=100.)
    create.assert_called_once();mark.assert_not_called();order.assert_not_called()
    close.assert_called_once_with(91,'ENTRY_BOOK_CHANGED')
    assert 'пробила опорный уровень' in shared.skip.call_args.args[3]


@pytest.mark.parametrize('level', [None, float('nan'), 0.])
def test_native_entry_needs_valid_backing(level):
    shared,create,mark,close,order=entry_harness(native_direction='LONG',backing_level=level)
    create.assert_not_called();mark.assert_not_called();close.assert_not_called();order.assert_not_called()
    assert 'уровень сигнала недоступен' in shared.skip.call_args.args[3]


@pytest.mark.parametrize('direction', ['LONG','SHORT'])
def test_native_entry_can_submit_inside_the_backing_level(direction):
    _,create,mark,_,order=entry_harness(native_direction=direction,backing_level=100.)
    create.assert_called_once();mark.assert_called_once();order.assert_called_once()


def test_shared_entry_pause_does_not_stop_management_of_existing_position():
    shared=SimpleNamespace(maintenance=Mock(),prepare=Mock(return_value=False))
    pos=dict(id=1,user_id=7,inst_id='TEST-X',signal_id=2,sl_algo_id='',sz=.01)
    with (patch.object(at,'_shared_capacity',shared),patch.object(at,'AUTOTRADE_ENABLED',True),
          patch.object(at,'at_all_open_positions',return_value=[pos]),
          patch.object(at,'at_get',return_value={'user_id':7}),
          patch.object(at,'_creds_of',return_value={'test':True}),patch.object(at,'_dm'),
          patch.object(at.okx,'get_position_size',return_value=(True,.01)),
          patch.object(at.okx,'close_position_market',return_value=(True,None)) as close,
          patch.object(at,'at_close_position') as record):
        at.poll_exchange_closes()
    shared.maintenance.assert_not_called()  # independent of the TP/SL path
    close.assert_called_once();record.assert_called_once_with(1,'UNPROTECTED_CLOSED')
