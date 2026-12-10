from flask import Flask
import pytest
from src import db
from src.trade_audit_api import register_trade_audit_api

TOKEN='x'*48


@pytest.fixture
def api(tmp_path,monkeypatch):
    monkeypatch.setattr(db,'DB_PATH',str(tmp_path/'signals.sqlite'))
    db.init_db();db.at_add_allowed(7,1)
    db.at_set_keys(7,'NEVER_EXPORT_THIS_KEY','NEVER_EXPORT_THIS_SECRET','NEVER_EXPORT_THIS_PASSWORD')
    signal=db.log_signal(dict(symbol='TEST',direction='LONG',current_price=100,
        reason='NEVER_EXPORT_THIS_TEXT',source='stock_xperp_native_shadow'),101,102,99)
    setup=db.log_setup_candidate(dict(symbol='TEST',direction='LONG',current_price=100,
        reason='NEVER_EXPORT_THIS_TEXT',source='stock_xperp_native_shadow'))
    db.link_setup_to_signal(setup,signal)
    db.record_setup_decision_book(setup,spread_bps=2.,depth_usd=10000.,imbalance=-.4)
    app=Flask(__name__);register_trade_audit_api(app,TOKEN)
    return app,signal


def test_bounded_trade_export_contains_levels_not_credentials_or_narrative(api):
    app,signal=api
    with app.test_client() as c:
        assert c.post('/internal/trade-audit/v1/signals',json={'ids':[signal]}).status_code==401
        response=c.post('/internal/trade-audit/v1/signals',json={'ids':[signal]},
            headers={'Authorization':'Bearer '+TOKEN})
    assert response.status_code==200
    rows=response.get_json()['signals']
    assert len(rows)==1 and rows[0]['entry_price']==100 and rows[0]['sl']==99
    book=response.get_json()['setups'][0]
    assert book['book_imbalance']==-.4 and book['book_sample_kind']=='decision_snapshot'
    assert 'NEVER_EXPORT' not in response.get_data(as_text=True)


@pytest.mark.parametrize('body',[{'ids':['1 OR 1=1']},{'ids':[True]},{'ids':[]},
    {'limit':1000},{'table':'autotrade_users'},{'query':'SELECT * FROM autotrade_users'}])
def test_trade_audit_rejects_arbitrary_queries_and_unbounded_requests(api,body):
    app,_=api
    with app.test_client() as c:
        assert c.post('/internal/trade-audit/v1/signals',json=body,
            headers={'Authorization':'Bearer '+TOKEN}).status_code==400


def test_audit_endpoint_is_absent_without_private_token():
    app=Flask(__name__);register_trade_audit_api(app,None)
    assert app.test_client().post('/internal/trade-audit/v1/signals',json={}).status_code==404


def test_capacity_summary_distinguishes_unbound_old_owner_without_exporting_it(api):
    app,_=api
    position=db.at_create_entry_intent(1,7,'TEST-X','LONG',1.,100.,3.,99.,'PRIVATE_ORDER')
    assert db.at_mark_entry_submitting(position)
    with app.test_client() as c:
        assert c.post('/internal/trade-audit/v1/capacity-summary',json={}).status_code==401
        response=c.post('/internal/trade-audit/v1/capacity-summary',json={},
            headers={'Authorization':'Bearer '+TOKEN})
    data=response.get_json()['summary']
    assert data['unknown_account_intents']==1
    assert data['first_unknown_owner_connected'] is False
    assert 'PRIVATE_ORDER' not in response.get_data(as_text=True)
    assert 'NEVER_EXPORT' not in response.get_data(as_text=True)
    assert 'user_id' not in response.get_data(as_text=True)
    # Audit is read-only; an unsubmitted/unknown record is never released.
    assert len(db.at_shared_positions())==1


def test_capacity_summary_cannot_accept_queries_or_mutations(api):
    app,_=api
    with app.test_client() as c:
        for body in ({'query':'SELECT * FROM autotrade_users'},{'release':True},[],None):
            response=c.post('/internal/trade-audit/v1/capacity-summary',json=body,
                headers={'Authorization':'Bearer '+TOKEN})
            assert response.status_code in (400,413)


def test_capacity_summary_counts_only_the_exact_retained_legacy_shape(api):
    app,_=api
    old=db.at_log_position(99,7,'OLD-X','LONG',1.,100.,3.,'PRIVATE_OLD_STOP',99.)
    with app.test_client() as c:
        for marked,expected in ((None,1),(1,0)):
            with db._conn() as conn:
                conn.execute('UPDATE autotrade_positions SET entry_submit_started_at=? WHERE id=?',(marked,old))
            response=c.post('/internal/trade-audit/v1/capacity-summary',json={},
                headers={'Authorization':'Bearer '+TOKEN})
            assert response.status_code==200
            data=response.get_json()['summary']
            assert data['inactive_unbound_legacy_rows']==expected
            assert data['unknown_account_owner_inactive']==1
            assert data['unknown_account_owner_disallowed']==0
            assert 'PRIVATE' not in response.get_data(as_text=True)
            assert 'NEVER_EXPORT' not in response.get_data(as_text=True)
    assert db.at_shared_positions()[0]['status']=='OPEN'


def test_capacity_summary_buckets_exchange_exit_to_confirmed_release(api, monkeypatch):
    app, _ = api
    monkeypatch.setattr('src.trade_audit_api.time.time', lambda: 1_000_000)
    closed = 999_200
    receipt = '{"last_exit_ms":999180000,"private":"NEVER_EXPORT_RECEIPT"}'
    samples = [
        (closed, 999_240, receipt),
        (closed, 999_380, receipt),
        (closed, 0, receipt),
        (closed, 999_170, receipt),
        (closed, 999_240, '{bad'),
        (closed - 8 * 86400, 0, None),
    ]
    for i, (closed_at, released, data) in enumerate(samples, 10):
        position = db.at_log_position(i, 7, 'TEST-X', 'LONG', 1., 100., 3., 'PRIVATE', 99.)
        with db._conn() as conn:
            conn.execute("""UPDATE autotrade_positions
                SET status='CLOSED', opened_at=?, closed_at=?, shared_released_at=?,
                    exit_receipt_json=?, shared_claim_id='PRIVATE_CLAIM' WHERE id=?""",
                (closed_at - 200, closed_at, released, data, position))
    with app.test_client() as client:
        response = client.post('/internal/trade-audit/v1/capacity-summary', json={},
            headers={'Authorization': 'Bearer ' + TOKEN})
    assert response.status_code == 200
    assert response.get_json()['summary']['release_timing'] == {
        'window_days': 7, 'released': 2, 'confirmed_exit_pending_release': 1,
        'missing_exit_receipt': 1, 'inconsistent_timestamps': 1,
        'released_by_seconds': {'30': 0, '60': 1, '120': 1, '300': 2, '900': 2},
    }
    assert 'PRIVATE' not in response.get_data(as_text=True)
    assert 'NEVER_EXPORT' not in response.get_data(as_text=True)
