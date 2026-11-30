import time
from unittest.mock import Mock, patch

import pytest

from src import db, exit_execution as audit, okx_trader


def entry_order(now, direction='LONG'):
    return dict(ordId='91', instId='TEST-X', clOrdId='entry1', ordType='market', tdMode='isolated',
                side='buy' if direction == 'LONG' else 'sell', state='filled', reduceOnly='false',
                avgPx='100', accFillSz='3', fillTime=str(round((now - 10) * 1000)))


def close_order(order_id, now, *, direction='LONG', size='2', price='99', pnl='-2'):
    return dict(ordId=order_id, instId='TEST-X', ordType='market', tdMode='isolated',
                side='sell' if direction == 'LONG' else 'buy', state='filled', reduceOnly='true',
                avgPx=price, accFillSz=size, pnl=pnl, feeCcy='USDC', ccy='USDC',
                fillTime=str(round((now - 1) * 1000)))


def position(now, direction='LONG'):
    return dict(inst_id='TEST-X', client_order_id='entry1', direction=direction, entry_filled_sz=3.,
                entry_submit_started_at=now-11, entry_last_fill_ms=round((now-10)*1000),
                closed_at=now, sl_algo_id='main', tp1_algo_id='partial', tp1_sz=1.)


def broker_at(now, direction='LONG'):
    broker = Mock()
    broker.get_order_by_client_id.return_value = True, entry_order(now, direction)
    broker.get_protection_order_ids.side_effect = lambda creds, inst, algo, **kw: (
        ('92', '94') if algo == 'main' else ('93',))
    children = {
        '92': close_order('92', now, direction=direction),
        '93': close_order('93', now, direction=direction, size='1', price='101', pnl='1'),
        '94': dict(close_order('94', now, direction=direction), accFillSz='0', state='canceled', fillTime=''),
    }
    broker.get_order_by_exchange_id.side_effect = lambda creds, inst, order, **kw: (True, children[order])
    return broker, children


@pytest.mark.parametrize('direction', ['LONG', 'SHORT'])
def test_protective_receipt_uses_confirmed_partial_and_full_runner(direction):
    now = 1795583400.
    broker, _ = broker_at(now, direction)
    receipt = audit.get_exit_receipt(position(now, direction), {}, broker, now)
    assert receipt['contracts'] == 3 and receipt['tp1_contracts'] == 1
    assert receipt['tp1_exit_px'] == 101 and receipt['runner_exit_px'] == 99
    assert receipt['exit_px'] == pytest.approx(99 + 2/3)
    assert receipt['pnl_usdc'] == -1
    assert 'pnl_after_fees_usdc' not in receipt


def test_fee_totals_include_entry_partial_runner_and_rebate():
    now = 1795583400.
    broker, children = broker_at(now)
    broker.get_order_by_client_id.return_value[1].update(fee='-0.15', feeCcy='USDC')
    children['92']['fee'] = '-0.1'
    children['93']['fee'] = '0.01'
    receipt = audit.get_exit_receipt(position(now), {}, broker, now)
    assert receipt['trading_fee_usdc'] == pytest.approx(-.24)
    assert receipt['pnl_after_fees_usdc'] == pytest.approx(-1.24)


@pytest.mark.parametrize('override', [{'fee': 'NaN'}, {'fee': True}, {'feeCcy': 'USDT'}, {'fee': ''}])
def test_incomplete_entry_fee_retains_verified_gross_receipt(override):
    now = 1795583400.
    broker, children = broker_at(now)
    entry = broker.get_order_by_client_id.return_value[1]
    entry.update(fee='-0.15', feeCcy='USDC')
    entry.update(override)
    children['92']['fee'] = '-0.1'
    children['93']['fee'] = '-0.05'
    receipt = audit.get_exit_receipt(position(now), {}, broker, now)
    assert receipt['pnl_usdc'] == -1
    assert 'pnl_after_fees_usdc' not in receipt


@pytest.mark.parametrize('override', [
    {'ordId': 'wrong'}, {'instId': 'OTHER'}, {'feeCcy': 'USDT'}, {'fillTime': '0'},
    {'pnl': ''}, {'pnl': 'NaN'}, {'reduceOnly': 'false'}, {'tdMode': 'cross'},
    {'state': 'partially_filled'}, {'accFillSz': '1'},
])
def test_unrelated_unpriced_or_incomplete_receipts_are_never_counted(override):
    now = 1795583400.
    broker, children = broker_at(now)
    children['92'].update(override)
    assert audit.get_exit_receipt(position(now), {}, broker, now) is None


def test_exchange_order_lookup_is_read_only_and_verifies_identity():
    details = close_order('92', 1795583400.)
    with patch.object(okx_trader, '_request', return_value=(True, [details])) as request:
        assert okx_trader.get_order_by_exchange_id({}, 'TEST-X', '92') == (True, details)
        request.assert_called_once_with({}, 'GET', '/api/v5/trade/order',
                                      params={'instId': 'TEST-X', 'ordId': '92'}, timeout=2)
        assert okx_trader.get_order_by_exchange_id({}, 'TEST-X', '93')[0] is False


def test_worker_backfills_a_closed_position_once_and_reports_only_to_its_owner(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(db, 'DB_PATH', str(tmp_path / 'positions.sqlite3'))
    db.init_db()
    db.at_add_allowed(7, 1)
    s = db.log_signal(dict(symbol='TEST', direction='LONG', current_price=100.), 101., 102., 99.)
    pos = db.at_create_entry_intent(s, 7, 'TEST-X', 'LONG', 3., 100., 4., 99., 'entry1')
    assert db.at_activate_entry_intent(pos, 3., 100., 4., 'main', 99., 'partial', 1., entry_filled_sz=3.)
    now = time.time()
    with db._conn() as conn:
        conn.execute('UPDATE autotrade_positions SET entry_submit_started_at=?, entry_last_fill_ms=? WHERE id=?',
                     (now-11, round((now-10)*1000), pos))
    assert db.at_exit_fill_checks(now) == []
    db.at_close_position(pos, 'EXCHANGE_FLAT')
    assert 'сверено 0 из 1' in audit.cash_status(7, now)
    broker, children = broker_at(now)
    prior = children['92']['pnl']
    children['92']['pnl'] = ''
    with (caplog.at_level('INFO'), patch.object(audit, 'okx', broker),
          patch('src.autotrader._creds_of', return_value={'opaque': 'connection'})):
        audit.audit_exit_fills()
        assert 'сверено 0 из 1' in audit.cash_status(7, now)
        with db._conn() as conn:
            conn.execute('UPDATE autotrade_positions SET exit_receipt_checked_at=? WHERE id=?', (now-181, pos))
        children['92']['pnl'] = prior
        audit.audit_exit_fills()
        audit.audit_exit_fills()
    assert broker.get_order_by_client_id.call_count == 2
    assert 'сверено 1 из 1' in audit.cash_status(7, now)
    assert '-1.00 USDC' in audit.cash_status(7, now)
    assert audit.cash_status(8, now) == ''
    assert 'exit receipt verified' in caplog.text
    assert 'entry_session=' in caplog.text
    assert 'entry1' not in caplog.text and '-1.00' not in caplog.text

    with db._conn() as conn:
        conn.execute('UPDATE autotrade_positions SET exit_receipt_checked_at=? WHERE id=?', (now-181, pos))
    # A temporary broker failure during the backfill retains the gross receipt.
    with (patch.object(audit, 'okx', broker),
          patch('src.autotrader._creds_of', return_value={'opaque': 'connection'})):
        children['92']['pnl'] = ''
        audit.audit_exit_fills()
        assert '-1.00 USDC' in audit.cash_status(7, now)
        with db._conn() as conn:
            conn.execute('UPDATE autotrade_positions SET exit_receipt_checked_at=? WHERE id=?', (now-181, pos))
        children['92'].update(pnl=prior, fee='-0.1')
        children['93']['fee'] = '-0.05'
        broker.get_order_by_client_id.return_value[1].update(fee='-0.15', feeCcy='USDC')
        audit.audit_exit_fills()
        audit.audit_exit_fills()
    assert broker.get_order_by_client_id.call_count == 4
    assert db.at_exit_fill_checks(now + 181) == []
    status = audit.cash_status(7, now)
    assert 'После торговых комиссий, до фандинга (1 из 1 закрытий)' in status
    assert '-1.30 USDC' in status
    assert not db.at_record_exit_fill_check(pos, 'entry1', now, None)


def test_protected_close_counts_before_entry_receipt_but_unsent_intent_does_not(tmp_path, monkeypatch):
    monkeypatch.setattr(db, 'DB_PATH', str(tmp_path / 'positions.sqlite3'))
    db.init_db()
    db.at_add_allowed(7, 1)
    sig = db.log_signal(dict(symbol='TEST', direction='LONG', current_price=100.), 101., 102., 99.)
    pos = db.at_create_entry_intent(sig, 7, 'TEST-X', 'LONG', 3., 100., 4., 99., 'entry1')
    assert db.at_activate_entry_intent(pos, 3., 100., 4., 'main', 99., entry_filled_sz=3.)
    db.at_close_position(pos, 'EXCHANGE_FLAT')
    unsent = db.at_create_entry_intent(sig, 7, 'OTHER-X', 'LONG', 3., 100., 4., 99., 'entry2')
    assert unsent and db.at_release_unsent_entry(unsent)

    now = time.time()
    assert db.at_exit_fill_checks(now) == []
    assert 'сверено 0 из 1 закрытий · входов ждут сверки 1' in audit.cash_status(7, now)
    assert audit.cash_status(8, now) == ''


@pytest.mark.parametrize("with_partial", [False, True])
def test_market_exit_receipt_combines_verified_direct_fills_and_existing_tp1(with_partial):
    now = 1795583400.
    direction = 'SHORT'
    broker, children = broker_at(now, direction)
    entry = broker.get_order_by_client_id.return_value[1]
    entry.update(fee='-0.15', feeCcy='USDC')
    children['93']['fee'] = '-0.05'
    position_row = position(now, direction)
    if not with_partial:
        position_row.update(tp1_algo_id='', tp1_sz=None)
    close = dict(close_order('95', now, direction=direction, size='2' if with_partial else '3',
                             price='102', pnl='-4' if with_partial else '-6'),
                 clOrdId='close2', fee='-0.10')
    position_row['market_close_client_ids'] = ('close1', 'close2')
    broker.get_protection_order_ids.side_effect = lambda *a, **k: ('93',) if k.get('ord_type') else ()
    broker.get_order_by_client_id.side_effect = lambda _c, _i, order_id, **_k: {
        'entry1': (True, entry), 'close1': (False, 'no order'), 'close2': (True, close),
    }[order_id]

    receipt = audit.get_exit_receipt(position_row, {}, broker, now)
    assert receipt['contracts'] == 3
    assert receipt['tp1_contracts'] == int(with_partial)
    assert receipt['bot_close_contracts'] == (2 if with_partial else 3)
    assert receipt['runner_exit_px'] == 102.
    assert receipt['pnl_after_fees_usdc'] == pytest.approx(-3.30 if with_partial else -6.25)
    close['clOrdId'] = 'another_position'
    assert audit.get_exit_receipt(position_row, {}, broker, now) is None


def test_close_attempts_are_persisted_before_orders_to_okx(tmp_path, monkeypatch):
    from src import autotrader
    monkeypatch.setattr(db, 'DB_PATH', str(tmp_path / 'positions.sqlite3'))
    db.init_db()
    db.at_add_allowed(7, 1)
    signal = db.log_signal(dict(symbol='TEST', direction='LONG', current_price=100.), 101., 102., 99.)
    pos_id = db.at_create_entry_intent(signal, 7, 'TEST-X', 'LONG', 3., 100., 4., 99., 'entry1')
    assert db.at_activate_entry_intent(pos_id, 3., 100., 4., 'main', 99., entry_filled_sz=3.)
    now = time.time()
    assert db.at_record_entry_fill_check(pos_id, 'entry1', now, round((now-10)*1000))
    args = dict(id=pos_id, inst_id='TEST-X', client_order_id='entry1', sl_algo_id='main')
    assert db.at_record_market_close_attempt(pos_id, 'wrong_entry') is None
    sent = []

    def verify(_creds, _inst, *, client_order_id):
        assert len(client_order_id) == 32 and client_order_id.isalnum()
        with db._conn() as conn:
            row = conn.execute('SELECT position_id FROM autotrade_market_closes WHERE client_order_id=?',
                               (client_order_id,)).fetchone()
        assert row[0] == pos_id
        sent.append(client_order_id)
        return len(sent) == 2, []

    with patch.object(okx_trader, 'close_position_market', side_effect=verify):
        assert autotrader._close_tracked_position(args, {})[0] is False
        assert autotrader._close_tracked_position(args, {})[0] is True
    db.at_close_position(pos_id, 'EXPIRED')
    checked, = db.at_exit_fill_checks(time.time())
    assert len(set(sent)) == 2
    assert set(checked['market_close_client_ids']) == set(sent)
    assert db.at_record_market_close_attempt(pos_id, 'entry1') is None


def test_market_exit_still_requests_close_when_receipt_storage_is_unavailable():
    from src import autotrader
    position_row = dict(id=1, inst_id='TEST-X', client_order_id='entry1', sl_algo_id='main')
    with (patch.object(autotrader, 'at_record_market_close_attempt', return_value=None),
          patch.object(okx_trader, 'close_position_market', return_value=(True, [])) as closed):
        assert autotrader._close_tracked_position(position_row, {}) == (True, [])
    closed.assert_called_once_with({}, 'TEST-X')


def test_close_position_sends_documented_client_order_id():
    with (patch.object(okx_trader, '_request', return_value=(True, [])) as request,
          patch.object(okx_trader, 'get_position_size', return_value=(True, 0.)) as flat):
        assert okx_trader.close_position_market({}, 'TEST-X', client_order_id='close1') == (True, [])
    request.assert_called_once_with({}, 'POST', '/api/v5/trade/close-position',
                                   body={'instId': 'TEST-X', 'mgnMode': 'isolated', 'clOrdId': 'close1'})
    assert flat.call_count == 2
