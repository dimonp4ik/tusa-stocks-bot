import os
os.environ['PYTHON_DOTENV_DISABLED']='1'
import unittest
from contextlib import ExitStack
from unittest.mock import patch
from src import autotrader as at


def entry_receipt(client_id, **changes):
    return dict(dict(instId='TEST', clOrdId=client_id, ordId='42', state='filled',
                     ordType='market', tdMode='isolated', side='buy', reduceOnly='false',
                     accFillSz='.01', fillTime=str(round(at.time.time() * 1000)), tradeId='431'),
                **changes)


def entry_position(**changes):
    return dict(dict(instId='TEST', pos='.01', posSide='net', mgnMode='isolated', tradeId='431'),
                **changes)

class UnprotectedPositionTests(unittest.TestCase):
    def test_lost_market_response_is_persisted_for_reconciliation(self):
        for error in ("request failed: timed out", "Request timeout (code 50004)"):
            with self.subTest(error=error):
                self._check_market_submission(False, order_error=error)

    def test_market_entry_expires_after_intent_before_submit(self):
        self._check_market_submission(True)

    def test_expired_account_snapshot_blocks_market_submission(self):
        with patch.object(at.time, "monotonic", side_effect=[100, 116]):
            self._check_market_submission(False, stale_snapshot=True)

    def test_market_entry_expires_during_final_snapshot(self):
        self._check_market_submission(False, expires_during_snapshot=True)

    def _check_market_submission(self, expired, stale_snapshot=False,
                                 expires_during_snapshot=False,
                                 order_error="request failed: timed out"):
        spec=dict(ctVal=1,lotSz=.001,minSz=.001,tickSz=.01)
        sig=dict(id=1,symbol='TEST',direction='LONG',entry_price=100,sl=98,tp1=102,tp2=110)
        if expired or expires_during_snapshot:
            sig["source"] = "stock_xperp_native_shadow"
            sig["strategy_entry_bar_ts"] = at.time.time() - 175
            sig["_native_backing_level"] = 99.
        with ExitStack() as stack:
            for name,value in [('_creds_of',{'test':True}),('at_has_open_position',False),
                ('at_set_balance',None),('get_bot_state',None),
                ('set_bot_state',None),('set_signal_size_mult',None),('_dm',None)]:
                stack.enter_context(patch.object(at,name,return_value=value))
            for name,value in [('validate_autotrade_account',(True,{'position_mode':'net_mode','permissions':('read_only','trade'),'account_uid':'123'})),('get_balance',(True,128)),('get_xperp_spec',spec),('get_last_price',100),
                ('get_open_position_margin',(True,{'margin_usd':0,'count':0,'inst_ids':()})),
                ('ensure_leverage',(True,None)),
                ('get_order_book',{'ts':at.time.time()*1000,'bids':[[99.99,1000]],'asks':[[100.01,1000]]}),
                ('place_market_entry',(False,order_error)),
                ('get_order_by_client_id',(False,'not found'))]:
                stack.enter_context(patch.object(at.okx,name,return_value=value))
            stack.enter_context(patch.object(
                at.okx,'get_position_size',side_effect=[(True,0),(True,0)]))
            stack.enter_context(patch.object(at, 'at_mark_entry_submitting', return_value=True))
            create=stack.enter_context(patch.object(at,'at_create_entry_intent',return_value=91))
            if expired:
                clock = stack.enter_context(patch.object(at.time, "time", wraps=at.time.time))

                def reserve_then_expire(*args, **kwargs):
                    clock.return_value = sig["strategy_entry_bar_ts"] + 181
                    return 91

                create.side_effect = reserve_then_expire
            activate=stack.enter_context(patch.object(at,'at_activate_entry_intent',return_value=True))
            close = stack.enter_context(patch.object(at, "at_close_position"))
            stack.enter_context(patch.object(at, "_entry_skip"))
            if expires_during_snapshot:
                clock = stack.enter_context(patch.object(at.time, "time", wraps=at.time.time))
                snapshot = at.okx.get_open_position_margin
                response = snapshot.return_value

                def get_snapshot(*args):
                    if snapshot.call_count == 2:
                        clock.return_value = sig["strategy_entry_bar_ts"] + 181
                    return response

                snapshot.side_effect = get_snapshot
            place = at.okx.place_market_entry
            at._open_for_user(dict(user_id=7,size_mode='percent',size_value=3),sig,'TEST','TEST')
        create.assert_called_once()
        activate.assert_not_called()
        if expired or expires_during_snapshot:
            place.assert_not_called()
            close.assert_called_once_with(91, "ENTRY_EXPIRED")
        elif stale_snapshot:
            place.assert_not_called()
            close.assert_called_once_with(91, "ENTRY_SNAPSHOT_EXPIRED")
        else:
            place.assert_called_once()
            close.assert_not_called()

    def test_invisible_pending_entry_blocks_next_entry(self):
        spec=dict(ctVal=1,lotSz=.001,minSz=.001,tickSz=.01)
        sig=dict(id=1,symbol='TEST',direction='LONG',entry_price=100,sl=98,tp1=102,tp2=110)
        with ExitStack() as stack:
            for name,value in [('_creds_of',{'test':True}),('at_has_open_position',False),
                ('at_set_balance',None),('get_bot_state',None),
                ('set_bot_state',None),('set_signal_size_mult',None),('_dm',None)]:
                stack.enter_context(patch.object(at,name,return_value=value))
            for name,value in [('validate_autotrade_account',(True,{'position_mode':'net_mode','permissions':('read_only','trade'),'account_uid':'123'})),('get_balance',(True,128)),('get_xperp_spec',spec),('get_last_price',100),
                ('get_open_position_margin',(True,{'margin_usd':0,'count':0,'inst_ids':()})),
                ('ensure_leverage',(True,None)),
                ('get_order_book',{'ts':at.time.time()*1000,'bids':[[99.99,1000]],'asks':[[100.01,1000]]}),
                ('place_market_entry',(False,'request failed: timed out')),
                ('get_order_by_client_id',(False,'not found'))]:
                stack.enter_context(patch.object(at.okx,name,return_value=value))
            stack.enter_context(patch.object(
                at.okx,'get_position_size',side_effect=[(True,0),(True,0)]))
            stack.enter_context(patch.object(at, 'at_all_open_positions',
                return_value=[dict(user_id=7, inst_id='PENDING', margin_usd=4)]))
            stack.enter_context(patch.object(at, 'AUTOTRADE_MAX_ACCOUNT_POSITIONS', 12))
            stack.enter_context(patch.object(at, 'AUTOTRADE_ACCOUNT_WRITER_COUNT', 2))
            stack.enter_context(patch.object(at, 'at_mark_entry_submitting', return_value=True))
            create=stack.enter_context(patch.object(at,'at_create_entry_intent',return_value=91))
            activate=stack.enter_context(patch.object(at,'at_activate_entry_intent',return_value=True))
            at._open_for_user(dict(user_id=7,size_mode='percent',size_value=3),sig,'TEST','TEST')
        create.assert_not_called()
        activate.assert_not_called()

    def test_visible_pending_entry_blocks_next_entry(self):
        spec=dict(ctVal=1,lotSz=.001,minSz=.001,tickSz=.01)
        sig=dict(id=1,symbol='TEST',direction='LONG',entry_price=100,sl=98,tp1=102,tp2=110)
        with ExitStack() as stack:
            for name,value in [('_creds_of',{'test':True}),('at_has_open_position',False),
                ('at_set_balance',None),('get_bot_state',None),
                ('set_bot_state',None),('set_signal_size_mult',None),('_dm',None)]:
                stack.enter_context(patch.object(at,name,return_value=value))
            for name,value in [('validate_autotrade_account',(True,{'position_mode':'net_mode','permissions':('read_only','trade'),'account_uid':'123'})),('get_balance',(True,128)),('get_xperp_spec',spec),('get_last_price',100),
                ('get_open_position_margin',(True,{'margin_usd':0,'count':1,'inst_ids':('PENDING',)})),
                ('ensure_leverage',(True,None)),
                ('get_order_book',{'ts':at.time.time()*1000,'bids':[[99.99,1000]],'asks':[[100.01,1000]]}),
                ('place_market_entry',(False,'request failed: timed out')),
                ('get_order_by_client_id',(False,'not found'))]:
                stack.enter_context(patch.object(at.okx,name,return_value=value))
            stack.enter_context(patch.object(
                at.okx,'get_position_size',side_effect=[(True,0),(True,0)]))
            stack.enter_context(patch.object(at, 'at_all_open_positions',
                return_value=[dict(user_id=7, inst_id='PENDING', status='ENTRY_PENDING', margin_usd=4)]))
            stack.enter_context(patch.object(at, 'AUTOTRADE_MAX_ACCOUNT_POSITIONS', 12))
            stack.enter_context(patch.object(at, 'AUTOTRADE_ACCOUNT_WRITER_COUNT', 2))
            stack.enter_context(patch.object(at, 'at_mark_entry_submitting', return_value=True))
            create=stack.enter_context(patch.object(at,'at_create_entry_intent',return_value=91))
            activate=stack.enter_context(patch.object(at,'at_activate_entry_intent',return_value=True))
            at._open_for_user(dict(user_id=7,size_mode='percent',size_value=3),sig,'TEST','TEST')
        create.assert_not_called()
        activate.assert_not_called()

    def test_lost_market_response_recovers_order_and_places_protection(self):
        for mode, stop in ((None, 97), (False, 98), (True, 97)):
            with self.subTest(mode=mode):
                self._check_recovered_order_protection(mode, stop)

    def test_unrelated_position_does_not_get_protection_after_ambiguous_request(self):
        self._check_recovered_order_protection(False, 98, related=False)

    def _check_recovered_order_protection(self, mode, stop, related=True):
        spec=dict(ctVal=1,lotSz=.001,minSz=.001,tickSz=.01)
        sig=dict(id=1,symbol='TEST',direction='LONG',entry_price=100,sl=98,tp1=102,tp2=110)
        sig["strategy_stop_on_close"] = mode
        with ExitStack() as stack:
            stack.enter_context(patch.object(at, "STOP_CLOSE_CONFIRM", True))
            stack.enter_context(patch.object(at, "STOP_EXCHANGE_BACKSTOP_R", 1.5))
            for name,value in [('_creds_of',{'test':True}),('at_has_open_position',False),
                ('at_set_balance',None),('get_bot_state',None),('set_bot_state',None),
                ('set_signal_size_mult',None),('_dm',None)]:
                stack.enter_context(patch.object(at,name,return_value=value))
            for name,value in [('validate_autotrade_account',(True,{'position_mode':'net_mode','permissions':('read_only','trade'),'account_uid':'123'})),('get_balance',(True,128)),('get_xperp_spec',spec),('get_last_price',100),
                ('get_open_position_margin',(True,{'margin_usd':0,'count':0,'inst_ids':()})),
                ('ensure_leverage',(True,None)),('get_position_avg_px',100),
                ('get_order_book',{'ts':at.time.time()*1000,'bids':[[99.99,1000]],'asks':[[100.01,1000]]}),
                ('place_market_entry',(False,'request failed: timed out')),
                ('place_protection_oco',(True,'algo'))]:
                stack.enter_context(patch.object(at.okx,name,return_value=value))
            stack.enter_context(patch.object(
                at.okx, 'get_order_by_client_id',
                side_effect=lambda _, inst, client_id: (True, entry_receipt(client_id))))
            snapshot = [entry_position(tradeId='431' if related else '555')]
            stack.enter_context(patch.object(at.okx, '_request', return_value=(True, snapshot)))
            stack.enter_context(patch.object(
                at.okx,'get_position_size',side_effect=[(True,0),(True,.01)]))
            stack.enter_context(patch.object(at, 'at_mark_entry_submitting', return_value=True))
            stack.enter_context(patch.object(at,'at_create_entry_intent',return_value=91))
            update=stack.enter_context(patch.object(at,'at_update_entry_intent_protection'))
            activate=stack.enter_context(patch.object(at,'at_activate_entry_intent',return_value=True))
            protect=at.okx.place_protection_oco
            observed = []
            def fail_observation(position,*_):
                observed.append((position, protect.called, activate.called))
                raise RuntimeError('simulated shadow observer failure')
            stack.enter_context(patch('src.factor_exposure_observer.record',side_effect=fail_observation))
            at._open_for_user(dict(user_id=7,size_mode='percent',size_value=3),sig,'TEST','TEST')
        if not related:
            protect.assert_not_called()
            update.assert_not_called()
            activate.assert_not_called()
            self.assertEqual(observed, [])
            return
        self.assertEqual(observed, [(91, True, True)])
        protect.assert_called_once()
        update.assert_called_once()
        self.assertEqual(update.call_args.args[:2], (91, 'algo'))
        self.assertEqual(update.call_args.args[2], stop)
        self.assertEqual(protect.call_args.args[3], stop)
        activate.assert_called_once()
        self.assertEqual(activate.call_args.args[4], 'algo')

    def test_failed_protection_remains_tracked(self):
        for close_accepted in (True, False):
            with self.subTest(close_accepted=close_accepted):
                self._check_failed_protection_tracking(close_accepted)

    def _check_failed_protection_tracking(self, close_accepted):
        spec=dict(ctVal=1,lotSz=.001,minSz=.001,tickSz=.01)
        sig=dict(id=1,symbol='TEST',direction='LONG',entry_price=100,sl=98,tp1=102,tp2=110)
        with ExitStack() as stack:
            for name,value in [('_creds_of',{'test':True}),('at_has_open_position',False),
                ('at_set_balance',None),('get_bot_state',None),
                ('set_bot_state',None),('set_signal_size_mult',None),('at_all_open_positions',[]),('_dm',None)]:
                stack.enter_context(patch.object(at,name,return_value=value))
            for name,value in [('validate_autotrade_account',(True,{'position_mode':'net_mode','permissions':('read_only','trade'),'account_uid':'123'})),('get_balance',(True,128)),('get_xperp_spec',spec),('get_last_price',100),
                ('get_open_position_margin',(True,{'margin_usd':0,'count':0,'inst_ids':()})),
                ('ensure_leverage',(True,None)),('get_position_avg_px',100),
                ('get_order_book',{'ts':at.time.time()*1000,'bids':[[99.99,1000]],'asks':[[100.01,1000]]}),
                ('place_market_entry',(True,'order')),('place_protection_oco',(False,'protection rejected')),
                ('close_position_market',(close_accepted,'close response'))]:
                stack.enter_context(patch.object(at.okx,name,return_value=value))
            stack.enter_context(patch.object(at.okx,'get_position_size',side_effect=[(True,0),(True,.01)]))
            stack.enter_context(patch.object(at, 'at_mark_entry_submitting', return_value=True))
            stack.enter_context(patch.object(at,'at_create_entry_intent',return_value=91))
            activate=stack.enter_context(patch.object(at,'at_activate_entry_intent',return_value=True))
            retire=stack.enter_context(patch.object(at,'at_close_position'))
            at._open_for_user(dict(user_id=7,size_mode='percent',size_value=3),sig,'TEST','TEST')
        retire.assert_not_called()
        if close_accepted:
            activate.assert_not_called()
            return
        activate.assert_called_once()
        self.assertEqual(activate.call_args.args[4],'')
        self.assertEqual(activate.call_args.args[1],.01)

    def test_reconciler_closes_unprotected_position_even_with_open_signal(self):
        pos=dict(id=1,user_id=7,inst_id='TEST',signal_id=2,sl_algo_id='',sz=.01)
        with ExitStack() as stack:
            stack.enter_context(patch.object(at,'AUTOTRADE_ENABLED',True))
            stack.enter_context(patch.object(at,'at_all_open_positions',return_value=[pos]))
            stack.enter_context(patch.object(at,'at_get',return_value={'user_id':7}))
            stack.enter_context(patch.object(at,'_creds_of',return_value={'test':True}))
            stack.enter_context(patch.object(at,'_dm'))
            stack.enter_context(patch.object(at.okx,'get_position_size',return_value=(True,.01)))
            close=stack.enter_context(patch.object(at.okx,'close_position_market',return_value=(True,None)))
            record=stack.enter_context(patch.object(at,'at_close_position'))
            cancel=stack.enter_context(patch.object(at.okx,'cancel_protection'))
            at.poll_exchange_closes()
        close.assert_called_once()
        record.assert_called_once_with(1,'UNPROTECTED_CLOSED')
        cancel.assert_not_called()

    def test_reconciler_closes_stale_pending_fill(self):
        pos=dict(id=2,user_id=7,inst_id='TEST',signal_id=3,
                 status='ENTRY_PENDING',direction='LONG',sl_algo_id='',
                 entry_submit_started_at=at.time.time()-600,
                 tp1_algo_id=None,sz=.01,client_order_id='entry123')
        with ExitStack() as stack:
            stack.enter_context(patch.object(at,'AUTOTRADE_ENABLED',True))
            stack.enter_context(patch.object(at,'at_all_open_positions',return_value=[pos]))
            stack.enter_context(patch.object(at,'at_get',return_value={'user_id':7}))
            stack.enter_context(patch.object(at,'_creds_of',return_value={'test':True}))
            stack.enter_context(patch.object(at,'_dm'))
            stack.enter_context(patch.object(at.okx,'get_position_size',side_effect=[(True,.01), (True,.01), (True,.01), (True,0), (True,0)]))
            close=stack.enter_context(patch.object(at.okx,'close_position_market',return_value=(True,None)))
            record=stack.enter_context(patch.object(at,'at_close_position'))
            receipt = entry_receipt('entry123')
            stack.enter_context(patch.object(at.okx, 'get_order_by_client_id', side_effect=[
                (True, dict(receipt, state='partially_filled')), (True, receipt),
                (True, receipt), (True, receipt),
            ]))
            stack.enter_context(patch.object(at.okx, '_request', side_effect=[
                (True, [entry_position(tradeId='555')]), (True, [entry_position()]),
            ]))
            at.poll_exchange_closes()
            close.assert_not_called()
            at.poll_exchange_closes()
            close.assert_not_called()
            at.poll_exchange_closes()
            close.assert_called_once()
            record.assert_not_called()
            at.poll_exchange_closes()
        record.assert_called_once_with(2, 'ENTRY_TERMINAL_FLAT')

    def test_reconciler_retires_stale_pending_nonfill(self):
        pos=dict(id=2,user_id=7,inst_id='TEST',signal_id=3,
                 status='ENTRY_PENDING',opened_at=0,direction='LONG',sl_algo_id='',
                 tp1_algo_id=None,sz=.01,client_order_id='entry123')
        with ExitStack() as stack:
            stack.enter_context(patch.object(at,'AUTOTRADE_ENABLED',True))
            stack.enter_context(patch.object(at,'at_all_open_positions',return_value=[pos]))
            stack.enter_context(patch.object(at,'at_get',return_value={'user_id':7}))
            stack.enter_context(patch.object(at,'_creds_of',return_value={'test':True}))
            stack.enter_context(patch.object(at,'_dm'))
            size=stack.enter_context(patch.object(at.okx,'get_position_size',return_value=(True,0)))
            close=stack.enter_context(patch.object(at.okx,'close_position_market'))
            record=stack.enter_context(patch.object(at,'at_close_position'))
            lookup=stack.enter_context(patch.object(
                at.okx, 'get_order_by_client_id', return_value=(False, 'unknown')))
            at.poll_exchange_closes()
            record.assert_not_called()
            lookup.return_value = (True, entry_receipt('entry123', state='canceled', accFillSz='0'))
            at.poll_exchange_closes()
        self.assertEqual(size.call_count,3)
        close.assert_not_called()
        record.assert_called_once_with(2,'ENTRY_TERMINAL_FLAT')
