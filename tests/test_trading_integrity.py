import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

os.environ['PYTHON_DOTENV_DISABLED'] = '1'
from src.backtest_integrity import closed_snapshot, simulate_exit
from src.live_accounting import trailing_observation, marked_r
from src.risk_limits import (account_margin_allows, account_position_count_allows, bounded_margin,
                             equity_guard, position_risk)
from src import okx_trader as okx


def candles(rows):
    return {k:[row[i] for row in rows] for i,k in enumerate(('open','high','low','close'))}


class CandleTests(unittest.TestCase):
    def test_no_future_htf_values(self):
        data={'time':[0,3600,7200],'close':[1,2,999]}
        self.assertEqual(closed_snapshot(data,8100,10,9,3600)['close'],[1,2])

    def test_boundary_and_before_first_close(self):
        d={'time':[0,3600],'close':[1,2]}
        self.assertEqual(closed_snapshot(d,3599,10,9,3600)['close'],[])
        self.assertEqual(closed_snapshot(d,3600,10,9,3600)['close'],[1])

    def test_daily_alignment_and_weekend_gaps(self):
        d={'time':[0,3*86400],'close':[1,999]}
        self.assertEqual(closed_snapshot(d,3*86400+1000,10,9,86400)['close'],[1])

    def run_exit(self, rows, **kw):
        params=dict(direction='LONG',entry=100,sl=90,tp1=106,tp2=120,atr=1,
                    tp1_fraction=0.,trail=True,trail_mult=1.,stop_on_close=False,
                    backstop_r=1.5,choose_trail=lambda *a:1.)
        params.update(kw)
        return simulate_exit(candles(rows),range(len(rows)),**params)

    def test_gap_stop_loses_more_than_one_r(self):
        r=self.run_exit([(85,88,80,86)])
        self.assertEqual(r.price,85)
        self.assertAlmostEqual(r.gross_r,-1.5)

    def test_stop_precedes_target_on_ambiguous_bar(self):
        r=self.run_exit([(100,125,85,110)])
        self.assertEqual(r.outcome,'SL')
        self.assertAlmostEqual(r.gross_r,-1)

    def test_trail_cannot_use_this_bar_high(self):
        r=self.run_exit([(103,107,101,106),(110,119,108,115)])
        self.assertEqual(r.outcome,'EXPIRED')
        self.assertEqual(r.price,115)

    def test_backstop_fires_even_if_close_recovers(self):
        r=self.run_exit([(100,105,84,102)],stop_on_close=True)
        self.assertEqual(r.price,85)
        self.assertEqual(r.outcome,'SL')

    def test_expiry_keeps_loss_instead_of_zero(self):
        r=self.run_exit([(100,102,94,95)])
        self.assertEqual(r.outcome,'EXPIRED')
        self.assertAlmostEqual(r.gross_r,-0.5)

    def test_partial_take_profit_and_gap_loss(self):
        r=self.run_exit([(103,107,101,106),(95,97,90,93)],tp1_fraction=0.5)
        self.assertAlmostEqual(r.gross_r,0.05)

    def test_full_tp1_banks_only_tp1(self):
        r=self.run_exit([(103,107,101,106)],tp1_fraction=1.)
        self.assertAlmostEqual(r.gross_r,0.6)

    def test_watched_entry_cannot_claim_pre_entry_high(self):
        r=self.run_exit([(105,125,99,102)],intrabar_entry=True)
        self.assertEqual(r.outcome,'EXPIRED')
        self.assertAlmostEqual(r.gross_r,0.2)

    def test_short_gap_stop(self):
        r=self.run_exit([(115,118,112,114)],direction='SHORT',sl=110,tp1=94,tp2=80)
        self.assertAlmostEqual(r.gross_r,-1.5)


class LiveAccountingTests(unittest.TestCase):
    def test_net_win_excludes_fee_losing_trail(self):
        from src.db import _row_net_r
        row=dict(status='TP1_TRAIL',realized_r=0.01,entry_price=100,sl=99,size_mult=1)
        self.assertLess(_row_net_r(row),0)

    def test_old_low_does_not_trigger_new_trail(self):
        stop,crossed=trailing_observation({'high':[112],'low':[99]},direction='LONG',
                                         entry=100,atr=2,multiple=1,quote=111)
        self.assertEqual(stop,110)
        self.assertFalse(crossed)

    def test_quote_loss_is_not_floored_to_zero(self):
        r=marked_r(direction='LONG',entry=100,exit_price=98,sl=90,tp1=106,reached_tp1=True)
        self.assertAlmostEqual(r,-0.2)

    def test_monitor_uses_quote_instead_of_old_extrema(self):
        source=Path('main.py').read_text(encoding='utf-8')
        fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='_check_open_signals')
        frame={'time':[900],'open':[105],'high':[112],'low':[99],'close':[111],'confirmed':[False]}
        sig=dict(id=1,symbol='TEST',direction='LONG',entry_price=100,sl=90,tp1=106,tp2=130,
                 atr=2,opened_at=1,tp1_hit_at=800,status='TP1_PARTIAL',runner_trail_atr_mult=1)
        trader=types.SimpleNamespace(update_trailing=Mock(),mirror_transition=Mock())
        ns=dict(get_open_signals=lambda:[sig],time=types.SimpleNamespace(time=lambda:1000),
            get_klines_xperp=lambda *a,**kw:frame,get_klines=lambda *a,**kw:frame,
            _last_prices={},_slice_candles_from_open=lambda *a:frame,
            TP1_CLOSE_FRAC=0,TRAIL_RUNNER_ENABLED=True,TRAIL_ATR_MULT=1,
            STOP_CLOSE_CONFIRM=True,SIGNAL_EXPIRY_HOURS=48,SIGNAL_EXPIRY_MAX_DAYS=5,
            session_hours_between=lambda *a:1,autotrader=trader,log=Mock(),
            update_signal_status=Mock(),send_signal_update=Mock())
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'monitor_test','exec'),ns)
        ns['_check_open_signals']()
        ns['log'].warning.assert_not_called()
        ns['update_signal_status'].assert_not_called()
        trader.update_trailing.assert_called_once_with(sig,110)
        frame['high']=[135]
        frame['close']=[134]
        ns['_check_open_signals']()
        self.assertEqual(ns['update_signal_status'].call_args.args[1:3],('TP2_HIT',130))


class RiskTests(unittest.TestCase):
    def margin(self,**kw):
        args=dict(requested=100,equity=128,leverage=10,entry=100,stop=97,
                  direction='LONG',open_risk=0,trade_fraction=.0025,
                  portfolio_fraction=.0075,cost_fraction=.0014)
        args.update(kw)
        return bounded_margin(**args)

    def test_requested_margin_cannot_exceed_money_risk(self):
        self.assertAlmostEqual(self.margin()*10*(.03+.0014),.32)

    def test_open_risk_exhausted_means_no_new_position(self):
        self.assertEqual(self.margin(open_risk=1.),0)

    def test_invalid_data_refuses_entry(self):
        for kw in [dict(entry=float('nan')),dict(stop=101),dict(equity=0),dict(open_risk=-1)]:
            with self.assertRaises(ValueError):self.margin(**kw)

    def test_drawdown_pause_survives_recovery_and_restart(self):
        s,_=equity_guard({},equity=100,day='1',max_daily_loss=.01,max_drawdown=.03)
        s,r=equity_guard(s,equity=96,day='1',max_daily_loss=.01,max_drawdown=.03)
        self.assertEqual(r,'drawdown limit')
        _,r=equity_guard(s,equity=101,day='2',max_daily_loss=.01,max_drawdown=.03)
        self.assertEqual(r,'drawdown limit')

    def test_daily_pause_survives_recovery_until_next_day(self):
        s,_=equity_guard({},equity=100,day='1',max_daily_loss=.01,max_drawdown=.03)
        s,r=equity_guard(s,equity=98.5,day='1',max_daily_loss=.01,max_drawdown=.03)
        self.assertEqual(r,'daily loss limit')
        s,r=equity_guard(s,equity=100,day='1',max_daily_loss=.01,max_drawdown=.03)
        self.assertEqual(r,'daily loss limit')
        _,r=equity_guard(s,equity=100,day='2',max_daily_loss=.01,max_drawdown=.03)
        self.assertIsNone(r)

    def test_known_peak_floor_catches_predeployment_drawdown(self):
        state,reason=equity_guard({},equity=128,day='1',max_daily_loss=.01,
                                  max_drawdown=.03,peak_floor=153)
        self.assertEqual(state['peak'],153)
        self.assertEqual(reason,'drawdown limit')

    def test_peak_floor_cannot_lower_observed_peak(self):
        state,_=equity_guard({'peak':150},equity=149,day='1',max_daily_loss=.01,
                              max_drawdown=.03,peak_floor=140)
        self.assertEqual(state['peak'],150)

    def test_entry_sizing_preserves_exact_minimum_lot(self):
        from src import okx_trader

        spec = {"ctVal": 1, "lotSz": .1, "minSz": .3}
        self.assertEqual(okx_trader.calc_contracts(.03, 10, 1, spec), .3)
        self.assertEqual(okx_trader.calc_contracts(.0299, 10, 1, spec), 0)

    def test_shared_account_margin_reserves_sister_bot_race(self):
        self.assertTrue(account_margin_allows(
            equity=100, occupied_margin=84, requested_margin=3,
            max_fraction=.90, simultaneous_writers=2))
        self.assertFalse(account_margin_allows(
            equity=100, occupied_margin=85, requested_margin=3,
            max_fraction=.90, simultaneous_writers=2))

    def test_shared_account_position_cap_reserves_sister_bot_race(self):
        self.assertTrue(account_position_count_allows(
            occupied_positions=10, max_positions=12,
            simultaneous_writers=2))
        self.assertFalse(account_position_count_allows(
            occupied_positions=11, max_positions=12,
            simultaneous_writers=2))

    def test_environment_cannot_weaken_shared_account_contract(self):
        env = {
            **os.environ,
            "AUTOTRADE_MAX_ACCOUNT_POSITIONS": "99",
            "AUTOTRADE_ACCOUNT_WRITER_COUNT": "1",
        }
        output = subprocess.check_output(
            [sys.executable, "-c",
             "import config; print(config.AUTOTRADE_MAX_ACCOUNT_POSITIONS, "
             "config.AUTOTRADE_ACCOUNT_WRITER_COUNT)"],
            env=env, text=True,
        ).strip()
        self.assertEqual(output, "12 2")


class ExchangeTests(unittest.TestCase):
    def test_shadow_signal_cannot_reach_real_traders(self):
        from src import autotrader as at
        sig = dict(id=17, symbol='TEST', direction='LONG', autotrade_eligible=0)
        with patch.object(at, 'AUTOTRADE_ENABLED', True), \
             patch.object(at, 'at_get_active_traders') as traders:
            at.open_positions_for_signal(sig)
        traders.assert_not_called()

    def test_negative_stock_forward_window_cannot_reach_real_traders(self):
        from src import autotrader as at
        sig = dict(id=18, symbol='AAPLUSDT', direction='LONG',
                   source='stock_xperp_native_shadow', autotrade_eligible=1)
        health = dict(ready=False, resolved=20, window=20,
                      total_r=-5.0, win_rate=25.0)
        with patch.object(at, 'AUTOTRADE_ENABLED', True), \
             patch.object(at, 'get_route_live_readiness', return_value=health), \
             patch.object(at, 'at_get_active_traders') as traders:
            at.open_positions_for_signal(sig)
        traders.assert_not_called()

    def test_market_entry_sends_exchange_deadline_in_header(self):
        creds = {"api_key": "test", "api_secret": "test", "passphrase": "test"}
        with patch.object(okx.requests, "post") as post:
            post.return_value.json.return_value = {
                "code": "0", "data": [{"ordId": "order", "sCode": "0"}]}
            ok, order = okx.place_market_entry(
                creds, "TEST", "LONG", 1, deadline_ms=1800123)
        self.assertEqual((ok, order), (True, "order"))
        self.assertEqual(post.call_args.kwargs["headers"]["expTime"], "1800123")
        self.assertNotIn("expTime", post.call_args.kwargs["data"])

    def test_algo_cancel_needs_matching_ack_or_terminal_state(self):
        cases = (
            ([(True, [{"algoId": "123", "sCode": "0"}])], True),
            ([(True, []), (False, "missing")], False),
            ([(False, "invalid state"), (True, [
                {"algoId": "123", "instId": "TEST", "state": "live"}])], False),
            ([(False, "invalid state"), (True, [
                {"algoId": "123", "instId": "TEST", "state": "effective"}])], True),
        )
        for responses, expected in cases:
            with self.subTest(responses=responses), patch.object(
                    okx, "_request", side_effect=responses):
                self.assertEqual(okx.cancel_protection({}, "TEST", "123")[0],
                                 expected)

    def test_stop_amendment_requires_matching_acknowledgement(self):
        for row, accepted in [
                ([], False), ([{"algoId": "123"}], False),
                ([{"algoId": "456", "sCode": "0"}], False),
                ([{"algoId": "123", "sCode": "51000"}], False),
                ([{"algoId": "123", "sCode": "0"}], True)]:
            with self.subTest(row=row), patch.object(
                    okx, "_request", return_value=(True, row)):
                self.assertEqual(okx.amend_protection_sl(
                    {}, "TEST", "123", 100)[0], accepted)

    def test_tp1_placement_uses_last_price_and_requires_confirmation(self):
        with patch.object(okx, "_request",
                          return_value=(True, [{"algoId": "123"}])) as request:
            self.assertFalse(okx.place_tp1_partial({}, "TEST", "LONG", 110, 1)[0])
            body = request.call_args.kwargs["body"]
            self.assertEqual(body["tpTriggerPxType"], "last")
            self.assertEqual(body["tpOrdPx"], "-1")

    def test_oco_placement_requires_order_id_and_success_code(self):
        for rows, expected in [
                ([], False), ([{"algoId": "", "sCode": "0"}], False),
                ([{"algoId": "123"}], False),
                ([{"algoId": "123", "sCode": "51000"}], False),
                ([{"algoId": "123", "sCode": "0"}], True)]:
            with self.subTest(rows=rows), patch.object(
                    okx, "_request", return_value=(True, rows)):
                ok, result = okx.place_protection_oco({}, "TEST", "LONG", 90, 120)
                self.assertEqual(ok, expected)
                if expected:
                    self.assertEqual(result, "123")

    def test_pending_leveraged_entry_blocks_capacity_check(self):
        for orders in ([{"instType": "FUTURES", "reduceOnly": "false"}],
                       [{"instType": "SWAP", "reduceOnly": "false"}], [{}], [None],
                       [{"reduceOnly": "true"}] * 100):
            with self.subTest(orders=len(orders)), patch.object(
                    okx, "_request", return_value=(True, orders)) as request:
                allowed, _ = okx.get_open_position_margin({})
                self.assertFalse(allowed)
                request.assert_called_once_with(
                    {}, "GET", "/api/v5/trade/orders-pending",
                    params={"limit": "100"})

    def test_exchange_position_margin_uses_conservative_estimate(self):
        rows = [
            {'instId':'BTC-X','pos':'2','margin':'9','ccy':'USDC','usdPx':'1','imr':'8',
             'notionalUsd':'100','lever':'10'},
            {'instId':'AAPL-X','pos':'1','margin':'','imr':'4',
             'notionalUsd':'60','lever':'10'},
            {'instId':'FLAT-X','pos':'0'},
        ]
        with patch.object(okx, '_request', side_effect=[
                (True, [{'reduceOnly': 'true'}, {'instType': 'SPOT'}]),
                (True, rows)]):
            good, value = okx.get_open_position_margin({})
        self.assertTrue(good)
        self.assertEqual(value['margin_usd'], 16)
        self.assertEqual(value['inst_ids'], ('AAPL-X', 'BTC-X'))

    def test_isolated_btc_collateral_counts_toward_the_usd_account_cap(self):
        rows = [dict(instId="BTC-USD-SWAP", pos="1", ccy="BTC", usdPx="88000",
                     margin="0.001", notionalUsd="200", lever="10")]
        with patch.object(okx, "_request", side_effect=[(True, []), (True, rows)]) as request:
            good, snapshot = okx.get_open_position_margin({})
        self.assertTrue(good)
        self.assertEqual(snapshot["margin_by_inst"], {"BTC-USD-SWAP": 88.0})
        self.assertEqual(request.call_count, 2)
        self.assertFalse(account_margin_allows(equity=100., occupied_margin=snapshot["margin_usd"],
            requested_margin=3., max_fraction=.9, simultaneous_writers=1))

    def test_margin_conversion_without_position_price_uses_one_balance_read(self):
        rows = [dict(instId="BTC-USDT", pos="1", ccy="BTC", margin="0.001", usdPx=""),
                dict(instId="ETH-USDT", pos="1", ccy="ETH", margin="0.02", usdPx="")]
        balance = [{"details": [dict(ccy="BTC", eq="0.01", eqUsd="880"),
                                 dict(ccy="ETH", eq="0.5", eqUsd="750")]}]
        with patch.object(okx, "_request", side_effect=[(True, []), (True, rows), (True, balance)]) as request:
            good, snapshot = okx.get_open_position_margin({})
        self.assertTrue(good)
        self.assertEqual(snapshot["margin_usd"], 118.0)
        self.assertEqual(snapshot["margin_by_inst"], {"BTC-USDT": 88.0, "ETH-USDT": 30.0})
        self.assertEqual(request.call_count, 3)
        request.assert_called_with({}, "GET", "/api/v5/account/balance")

    def test_margin_with_unpriced_collateral_cannot_use_only_notional(self):
        rows = [dict(instId="BTC-USD-SWAP", pos="1", ccy="BTC", usdPx="",
                     margin="0.002", notionalUsd="200", lever="10")]
        with patch.object(okx, "_request", side_effect=[(True, []), (True, rows),
                          (True, [{"details": [dict(ccy="BTC", eq="0", eqUsd="0")]}])]):
            good, issue = okx.get_open_position_margin({})
        self.assertFalse(good)
        self.assertIn("position margin USD conversion unavailable", issue)

    def test_okx_identity_uses_subaccount_uid_not_main_uid(self):
        with patch.object(okx, "_request", return_value=(True, [{
                "posMode": "net_mode", "perm": "read_only,trade",
                "uid": "123", "mainUid": "456"}])):
            ok, config = okx.validate_autotrade_account({})
        self.assertTrue(ok)
        self.assertEqual(config["account_uid"], "123")

    def test_position_mode_is_parsed_fail_closed(self):
        with patch.object(okx, '_request', return_value=(True, [{
                'posMode': 'net_mode', 'perm': 'read_only,trade', 'uid': '123'}])):
            self.assertEqual(okx.get_position_mode({}), (True, 'net_mode'))
        with patch.object(okx, '_request', return_value=(True, [{'posMode': 'surprise'}])):
            good, error = okx.get_position_mode({})
        self.assertFalse(good)
        self.assertIn('unknown position mode', error)

    def test_autotrade_account_requires_trade_with_or_without_withdraw(self):
        for permission in ('read_only', 'read_only,withdraw'):
            with patch.object(okx, '_request', return_value=(True, [{
                    'posMode': 'net_mode', 'perm': permission, 'uid': '123'}])):
                good, detail = okx.validate_autotrade_account({})
            self.assertFalse(good)
            self.assertEqual(detail['reason'], 'trade_permission_missing')
        for permission in ('read_only,trade', 'read_only,trade,withdraw'):
            with patch.object(okx, '_request', return_value=(True, [{
                    'posMode': 'net_mode', 'perm': permission, 'uid': '123'}])):
                good, detail = okx.validate_autotrade_account({})
            self.assertTrue(good)
            self.assertEqual(detail['permissions'], tuple(permission.split(',')))

    def test_live_entry_uses_client_margin_without_strategy_resizing(self):
        from src import autotrader as at
        from contextlib import ExitStack
        spec=dict(ctVal=1,lotSz=.001,minSz=.001,tickSz=.01)
        sig=dict(id=1,symbol='TEST',direction='LONG',entry_price=100,sl=98,tp1=102,tp2=110)
        with ExitStack() as stack:
            for name,value in [('_creds_of',{'test':True}),('at_has_open_position',False),
                 ('at_set_balance',None),('get_bot_state',None),
                 ('set_bot_state',None),('set_signal_size_mult',None),('at_all_open_positions',[]),
                 ('at_mark_entry_submitting',True),('at_create_entry_intent',91),('at_close_position',None),('_dm',None)]:
                stack.enter_context(patch.object(at,name,return_value=value))
            for name,value in [('validate_autotrade_account',(True,{'position_mode':'net_mode','permissions':('read_only','trade'),'account_uid':'123'})),('get_balance',(True,128)),('get_xperp_spec',spec),('get_last_price',100),
                 ('get_open_position_margin',(True,{'margin_usd':0,'count':0,'inst_ids':()})),
                 ('get_position_size',(True,0)),('ensure_leverage',(True,None)),
                 ('get_order_book',{'ts':at.time.time()*1000,'bids':[['99.99','1000']],
                                    'asks':[['100.01','1000']]})]:
                stack.enter_context(patch.object(at.okx,name,return_value=value))
            order=stack.enter_context(patch.object(at.okx,'place_market_entry',return_value=(False,'test refusal')))
            at._open_for_user(dict(user_id=7,size_mode='percent',size_value=3),sig,'TEST','TEST')
            order.assert_called_once()
            for bad_book in (None, {'ts':0,'bids':[['99.99','1000']],'asks':[['100.01','1000']]},
                             {'ts':at.time.time()*1000,'bids':[['99','1000']],'asks':[['101','1000']]}):
                with patch.object(at.okx,'get_order_book',return_value=bad_book):
                    at._open_for_user(dict(user_id=7,size_mode='percent',size_value=3),sig,'TEST','TEST')
                order.assert_called_once()  # No additional market entry on refused depth.
            with patch.object(at.okx, "get_balance", side_effect=[
                (True, 128), (False, "snapshot unavailable"),
            ]) as balances, patch.object(at, "at_close_position") as close:
                at._open_for_user(dict(user_id=7, size_mode="percent", size_value=3),
                                  sig, "TEST", "TEST")
                self.assertEqual(balances.call_count, 2)
                close.assert_called_once_with(91, "ENTRY_SNAPSHOT_EXPIRED")
                order.assert_called_once()
            from src.stock_xperp_native_shadow import MAX_SIGNAL_AGE_SECONDS

            expired = dict(sig, source="stock_xperp_native_shadow",
                           strategy_entry_bar_ts=at.time.time() - MAX_SIGNAL_AGE_SECONDS - 60)
            with patch.object(at, "at_create_entry_intent") as reserve:
                at._open_for_user(dict(user_id=7, size_mode="percent", size_value=3),
                                  expired, "TEST", "TEST")
                reserve.assert_not_called()
                order.assert_called_once()
            visible = dict(margin_usd=5, count=1, inst_ids=("OTHER",))
            missing = dict(margin_usd=0, count=0, inst_ids=())
            with patch.object(at, "at_all_open_positions", return_value=[
                dict(user_id=7, inst_id="OTHER", status="OPEN"),
            ]), patch.object(at.okx, "get_open_position_margin", side_effect=[
                (True, visible), (True, missing),
            ]) as snapshot, patch.object(at, "at_close_position") as close:
                at._open_for_user(dict(user_id=7, size_mode="percent", size_value=3),
                                  sig, "TEST", "TEST")
                self.assertEqual(snapshot.call_count, 2)
                close.assert_called_once_with(91, "ENTRY_SNAPSHOT_EXPIRED")
                order.assert_called_once()
        order.assert_called_once()
        quantity=order.call_args.args[3]
        self.assertEqual(quantity, okx.calc_contracts(
            3.84, at.AUTOTRADE_LEVERAGE, 100.01, spec))
        self.assertEqual(len(order.call_args.args[4]), 32)
        self.assertTrue(order.call_args.args[4].startswith('s1'))

    def test_live_entry_refuses_shared_account_position_overflow(self):
        from src import autotrader as at
        from contextlib import ExitStack
        sig = dict(id=1, symbol='TEST', direction='LONG', entry_price=100,
                   sl=98, tp1=102, tp2=110)
        with ExitStack() as stack:
            for name, value in [('_creds_of', {'test': True}),
                                ('at_has_open_position', False),
                                ('at_set_balance', None), ('get_bot_state', None),
                                ('set_bot_state', None),
                                ('set_signal_size_mult', None), ('_dm', None)]:
                stack.enter_context(patch.object(at, name, return_value=value))
            stack.enter_context(patch.object(
                at.okx, 'validate_autotrade_account', return_value=(True, {
                    'position_mode': 'net_mode', 'permissions': ('read_only', 'trade'), 'account_uid': '123'})))
            stack.enter_context(patch.object(
                at.okx, 'get_balance', return_value=(True, 128)))
            stack.enter_context(patch.object(
                at.okx, 'get_open_position_margin', return_value=(True, {
                    'margin_usd': 55, 'count': 11,
                    'inst_ids': tuple(f'OPEN-{i}' for i in range(11)),
                })))
            order = stack.enter_context(patch.object(at.okx, 'place_market_entry'))
            at._open_for_user(
                dict(user_id=7, size_mode='percent', size_value=3),
                sig, 'TEST', 'TEST')
        order.assert_not_called()

    def test_live_entry_refuses_long_short_position_mode(self):
        from src import autotrader as at
        from contextlib import ExitStack
        sig = dict(id=1, symbol='TEST', direction='LONG', entry_price=100,
                   sl=98, tp1=102, tp2=110)
        with ExitStack() as stack:
            for name, value in [('_creds_of', {'test': True}),
                                ('at_has_open_position', False),
                                ('set_bot_state', None), ('_dm', None)]:
                stack.enter_context(patch.object(at, name, return_value=value))
            stack.enter_context(patch.object(
                at.okx, 'validate_autotrade_account', return_value=(False, {
                    'reason': 'long_short_mode'})))
            balance = stack.enter_context(patch.object(at.okx, 'get_balance'))
            order = stack.enter_context(patch.object(at.okx, 'place_market_entry'))
            at._open_for_user(
                dict(user_id=7, size_mode='percent', size_value=3),
                sig, 'TEST', 'TEST')
        balance.assert_not_called()
        order.assert_not_called()

    def test_client_percentage_uses_latest_balance(self):
        from src import autotrader as at
        user = dict(size_mode='percent', size_value=3)
        self.assertAlmostEqual(at._margin_for(user, 100), 3.0)
        self.assertAlmostEqual(at._margin_for(user, 130), 3.9)
        self.assertEqual(at._margin_for(dict(size_mode='fixed', size_value=3), 130), 0.0)

    def test_entry_order_is_market(self):
        with patch.object(okx, '_request', return_value=(True, [{'ordId': '42', 'clOrdId': 'stock123'}])) as request:
            self.assertEqual(okx.place_market_entry(
                {}, 'TEST', 'LONG', 1, 'stock123'), (True, '42'))
        self.assertEqual(request.call_args.kwargs['body']['ordType'], 'market')
        self.assertEqual(request.call_args.kwargs['body']['clOrdId'], 'stock123')

    def test_bad_market_ack_is_ambiguous_and_submitted_only_once(self):
        for payload in ([], None, [{'ordId': '', 'clOrdId': 'test123'}],
                        [{'ordId': '42'}], [{'ordId': '42', 'clOrdId': 'other'}],
                        [{'ordId': '42', 'clOrdId': 'test123'}, {'ordId': '43'}]):
            with self.subTest(payload=payload), patch.object(okx, '_request', return_value=(True, payload)) as request:
                accepted, error = okx.place_market_entry({}, 'TEST', 'LONG', 1, 'test123')
                self.assertFalse(accepted)
                self.assertTrue(okx.is_ambiguous_request_error(error))
                request.assert_called_once()

    def test_order_lookup_requires_matching_client_id(self):
        row = {'ordId': '42', 'clOrdId': 'stock123', 'state': 'filled'}
        with patch.object(okx, '_request', return_value=(True, [row])) as request:
            self.assertEqual(
                okx.get_order_by_client_id({}, 'TEST', 'stock123'),
                (True, row))
        self.assertEqual(request.call_args.kwargs['params']['clOrdId'], 'stock123')

    def test_order_item_error_is_failure_even_with_top_code_zero(self):
        response=Mock()
        response.json.return_value={'code':'0','data':[{'sCode':'51000','sMsg':'invalid order'}]}
        with patch.object(okx.requests,'post',return_value=response):
            success,_=okx._request(dict(api_key='test',api_secret='test',passphrase='test'),'POST','/test')
        self.assertFalse(success)

    def test_close_error_containing_position_is_not_success(self):
        with patch.object(okx,'_request',return_value=(False,'position close rejected')),patch.object(okx,'get_position_size',return_value=(True,2)):
            self.assertFalse(okx.close_position_market({},'TEST')[0])

    def test_accepted_but_unfilled_close_is_not_success(self):
        with patch.object(okx,'_request',return_value=(True,[])),patch.object(okx,'get_position_size',return_value=(True,2)):
            self.assertFalse(okx.close_position_market({},'TEST')[0])

    def test_only_confirmed_flat_is_success(self):
        with patch.object(okx,'_request',return_value=(True,[])),patch.object(okx,'get_position_size',return_value=(True,0)):
            self.assertTrue(okx.close_position_market({},'TEST')[0])

    def test_close_requires_two_flat_reads_before_releasing_protection(self):
        cases = (
            ([(True, 0), (True, 2)], False),
            ([(True, 0), (False, "timeout")], False),
            ([(True, 0), (True, 0)], True),
        )
        for request_ok in (True, False):
            for reads, expected in cases:
                with self.subTest(request_ok=request_ok, reads=reads), patch.object(
                        okx, '_request', return_value=(request_ok, 'close response')) as request, patch.object(
                        okx, 'get_position_size', side_effect=reads) as position:
                    self.assertEqual(okx.close_position_market({}, 'TEST')[0], expected)
                    self.assertEqual(position.call_count, 2)
                    request.assert_called_once()

    def test_position_response_counts_all_rows(self):
        rows=[{'instId':'TEST','pos':'0'},{'instId':'TEST','pos':'-2'}]
        with patch.object(okx,'_request',return_value=(True,rows)):
            self.assertEqual(okx.get_position_size({},'TEST'),(True,2))

    def test_malformed_position_is_not_flat(self):
        for rows in ([{}],[{'pos':'0'}],[{'instId':'OTHER','pos':'0'}]):
            with patch.object(okx,'_request',return_value=(True,rows)):
                self.assertFalse(okx.get_position_size({},'TEST')[0])

    def test_missing_signed_data_does_not_confirm_flat_or_clear_pending(self):
        response=Mock()
        response.json.return_value={'code':'0'}
        creds=dict(api_key='test',api_secret='test',passphrase='test')
        with patch.object(okx.requests,'get',return_value=response):
            self.assertFalse(okx.get_position_size(creds,'TEST')[0])
            self.assertFalse(okx.pending_entries_clear(creds,inst_id='TEST')[0])

    def test_failed_close_keeps_protection_and_tracking(self):
        from src import autotrader as at
        position=dict(id=1,user_id=7,inst_id='TEST',sl_algo_id='stop',tp1_algo_id=None)
        with patch.object(at,'AUTOTRADE_ENABLED',True),patch.object(at,'at_open_positions_for_signal',return_value=[position]),patch.object(at,'at_get',return_value={'user_id':7}),patch.object(at,'_creds_of',return_value={'test':True}),patch.object(at.okx,'close_position_market',return_value=(False,'pending')),patch.object(at.okx,'cancel_protection') as cancel,patch.object(at,'at_close_position') as closed,patch.object(at,'_dm'):
            at.mirror_transition(dict(id=5,symbol='TEST'),'SL_HIT',99)
        cancel.assert_not_called()
        closed.assert_not_called()


class DatabaseTests(unittest.TestCase):
    def test_removal_keeps_credentials_until_pending_entry_is_closed(self):
        from src import db

        with tempfile.TemporaryDirectory() as tmp, patch.object(
                db, "DB_PATH", str(Path(tmp) / "signals.db")):
            db.init_db()
            db.at_add_allowed(7, 1)
            db.at_set_keys(7, "key", "secret", "pass")
            intent = db.at_create_entry_intent(
                1, 7, "TEST", "LONG", .02, 100, 3, 94, "order-1")
            self.assertFalse(db.at_remove(7))
            self.assertEqual(db.at_get(7)["api_key_enc"], "key")
            db.at_close_position(intent, "TEST_CLOSED")
            self.assertTrue(db.at_remove(7))
            self.assertIsNone(db.at_get(7)["api_key_enc"])

    def test_key_rotation_cannot_reassign_pending_order(self):
        from src import db

        with tempfile.TemporaryDirectory() as tmp, patch.object(
                db, "DB_PATH", str(Path(tmp) / "signals.db")):
            db.init_db()
            db.at_add_allowed(7, 1)
            self.assertTrue(db.at_set_keys(7, "old", "secret", "pass"))
            self.assertEqual(db.at_create_entry_intent(
                1, 7, "TEST", "LONG", .02, 100, 3, 94, "order-1",
                account_key="account-a", slot_limit=4, expected_api_key_enc="old"), 0)
            db.at_set_active(7, True)
            self.assertTrue(db.at_create_entry_intent(
                1, 7, "TEST", "LONG", .02, 100, 3, 94, "order-1",
                account_key="account-a", slot_limit=4, expected_api_key_enc="old"))
            self.assertFalse(db.at_set_keys(
                7, "wrong", "secret", "pass", account_key="account-b"))
            self.assertEqual(db.at_get(7)["api_key_enc"], "old")
            self.assertTrue(db.at_set_keys(
                7, "new", "secret", "pass", account_key="account-a"))
            self.assertEqual(db.at_create_entry_intent(
                2, 7, "OTHER", "LONG", .02, 100, 3, 94, "order-2",
                account_key="account-a", slot_limit=4, expected_api_key_enc="old"), 0)

    def test_only_unclaimed_entry_reservations_can_be_released(self):
        from src import db

        with tempfile.TemporaryDirectory() as tmp, patch.object(
                db, "DB_PATH", str(Path(tmp) / "signals.db")):
            db.init_db()
            unsent = db.at_create_entry_intent(
                1, 7, "TEST", "LONG", 1, 100, 3, 98, "unsent")
            claimed = db.at_create_entry_intent(
                2, 7, "TEST2", "LONG", 1, 100, 3, 98, "claimed")
            self.assertTrue(db.at_mark_entry_submitting(claimed))
            self.assertFalse(db.at_release_unsent_entry(claimed))
            self.assertTrue(db.at_release_unsent_entry(unsent))
            self.assertFalse(db.at_mark_entry_submitting(unsent))
            self.assertEqual([row["id"] for row in db.at_all_open_positions()], [claimed])

    def test_account_slots_are_atomic_across_telegram_users(self):
        from concurrent.futures import ThreadPoolExecutor
        from src import db

        with tempfile.TemporaryDirectory() as tmp, patch.object(
                db, "DB_PATH", str(Path(tmp) / "signals.db")):
            db.init_db()

            def reserve(user_id):
                return db.at_create_entry_intent(
                    user_id, user_id, f"TEST-{user_id}", "LONG", .02, 100,
                    3, 94, f"order-{user_id}", account_key="same-account",
                    slot_limit=1)

            with ThreadPoolExecutor(max_workers=2) as workers:
                reservations = list(workers.map(reserve, (1, 2)))
            self.assertEqual(sum(bool(value) for value in reservations), 1)
            self.assertEqual(len(db.at_all_open_positions()), 1)

    def test_entry_intent_is_durable_idempotent_and_activates(self):
        from src import db
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'signals.db')
            with patch.object(db, 'DB_PATH', path):
                db.init_db()
                intent_id = db.at_create_entry_intent(
                    11, 7, 'TEST-X', 'LONG', .02, 100, 3, 94,
                    'client-order-123', account_key='okx-account-test')
                self.assertGreater(intent_id, 0)
                self.assertEqual(db.at_create_entry_intent(
                    11, 7, 'TEST-X', 'LONG', .02, 100, 3, 94,
                    'client-order-123'), 0)
                pending = db.at_all_open_positions()
                self.assertEqual(len(pending), 1)
                self.assertEqual(pending[0]['status'], 'ENTRY_PENDING')
                self.assertEqual(pending[0]['client_order_id'], 'client-order-123')
                self.assertTrue(db.at_activate_entry_intent(
                    intent_id, .019, 100.2, 3.1, 'stop-1', 94,
                    tp1_algo_id='tp1-1', tp1_sz=.009))
                active = db.at_all_open_positions()[0]
                self.assertEqual(active['status'], 'OPEN')
                self.assertEqual(active['account_key'], 'okx-account-test')
                self.assertEqual(active['sl_algo_id'], 'stop-1')
                self.assertEqual(active['tp1_algo_id'], 'tp1-1')
                self.assertAlmostEqual(active['sz'], .019)

    def test_live_rollout_requires_one_time_user_reconsent(self):
        from src import db
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'signals.db')
            with patch.object(db, 'DB_PATH', path):
                db.init_db()
                db.at_add_allowed(7, 1)
                db.at_set_active(7, True)
                with db._conn() as connection:
                    connection.execute(
                        "DELETE FROM bot_state WHERE key = ?",
                        ("autotrade_reconsent_20261104",))
                db.init_db()
                self.assertFalse(db.at_get(7)['active'])

                db.at_set_active(7, True)
                db.init_db()
                self.assertTrue(db.at_get(7)['active'])

    def test_shadow_signal_persists_as_ineligible_for_autotrade(self):
        from src import db
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'signals.db')
            with patch.object(db, 'DB_PATH', path):
                db.init_db()
                base = dict(symbol='TEST', direction='LONG', current_price=100)
                live_id = db.log_signal(base, 106, 120, 90)
                shadow_id = db.log_signal({
                    **base, '_shadow_only': True,
                    'source': 'stock_xperp_native_shadow',
                    'strategy_tp1_close_frac': .70,
                    'strategy_runner_mode': 'fixed_be',
                    'fixed_runner_target_r': 4.0,
                    'strategy_bar_seconds': 300,
                    'strategy_entry_bar_ts': 1234.0,
                    'strategy_stop_on_close': False,
                    'strategy_expire_at': 4321.0,
                }, 106, 120, 90)
                self.assertEqual(db.get_signal_by_id(live_id)['autotrade_eligible'], 1)
                row = db.get_signal_by_id(shadow_id)
                self.assertEqual(row['autotrade_eligible'], 0)
                self.assertEqual(row['strategy_tp1_close_frac'], .70)
                self.assertEqual(row['strategy_runner_mode'], 'fixed_be')
                self.assertEqual(row['strategy_runner_target_r'], 4.0)
                self.assertEqual(row['strategy_bar_seconds'], 300)
                self.assertEqual(row['strategy_entry_bar_ts'], 1234.0)
                self.assertEqual(row['strategy_stop_on_close'], 0)
                self.assertEqual(row['strategy_expire_at'], 4321.0)
                self.assertEqual(row['source'], 'stock_xperp_native_shadow')
                db.update_signal_status(
                    shadow_id, 'TP1_PARTIAL', 106,
                    runner_activation_bar_ts=1500.0)
                self.assertEqual(
                    db.get_signal_by_id(shadow_id)['runner_activation_bar_ts'],
                    1500.0)


if __name__ == '__main__':
    unittest.main()


class ReplayParameterTests(unittest.TestCase):
    def test_requested_trail_distance_changes_actual_exit(self):
        import backtest as bt
        bars={'open':[100,101,108,109], 'high':[101,108,110,110],
              'low':[99,101,107,109], 'close':[100,107,109,109],
              'time':[0,900,1800,2700], 'volume':[1]*4}
        setup={'direction':'LONG','current_price':100,'atr':1}
        with patch.object(bt,'calculate_tp_sl_local',return_value=(106,120,90)), \
             patch.object(bt,'EXIT_PROFILE','constant_research'), \
             patch.object(bt,'_TP1_CLOSE_FRAC',0):
            tight=bt.simulate_trade_direct('TEST',setup,bars,0,4,0,0,
                        exit_policy='trail',trail_atr_mult=.1)
            wide=bt.simulate_trade_direct('TEST',setup,bars,0,4,0,0,
                        exit_policy='trail',trail_atr_mult=2)
        self.assertNotEqual(tight.exit_time,wide.exit_time)
        self.assertNotEqual(tight.gross_r,wide.gross_r)
