from unittest.mock import patch
from types import SimpleNamespace

import pytest

import main
from src import telegram_notifier as notifier
from src import db


def signal(**overrides):
    row = {
        "id": 77,
        "symbol": "TESTUSDT",
        "direction": "LONG",
        "entry_price": 100.0,
        "tp1": 101.0,
        "tp2": 102.0,
        "sl": 99.0,
        "opened_at": 1000.0,
        "status": "OPEN",
        "atr": 1.0,
        "strategy_bar_seconds": 300,
        "strategy_entry_bar_ts": 1000.0,
        "strategy_runner_mode": "fixed_be",
        "strategy_tp1_close_frac": .7,
        "strategy_stop_on_close": 0,
        "strategy_max_bars": 0,
        "strategy_expire_at": 0,
    }
    row.update(overrides)
    return row


def candle(*, high, low, close, confirmed=False):
    return {
        "time": [1000.0],
        "open": [100.0],
        "high": [high],
        "low": [low],
        "close": [close],
        "confirmed": [confirmed],
    }


def run_monitor(row, bars, *, deep_breached=True):
    with patch.object(main, "get_open_signals", return_value=[row]), \
         patch.object(main, "get_klines_xperp", return_value=bars), \
         patch.object(main, "update_signal_status") as update, \
         patch.object(main, "send_signal_update", return_value=True) as notify, \
         patch.object(main.autotrader, "mirror_transition") as mirror, \
         patch.object(main, "_deep_feed_breached", return_value=deep_breached), \
         patch.object(main, "time", SimpleNamespace(time=lambda: 2000.0)):
        main._check_open_signals()
    return update, notify, mirror


def test_one_poll_crossing_both_targets_records_and_notifies_both():
    update, notify, mirror = run_monitor(
        signal(), candle(high=102.4, low=99.5, close=102.2))

    assert [item.args[1] for item in update.call_args_list] == [
        "TP1_PARTIAL", "TP2_HIT"]
    assert [item.args[1] for item in notify.call_args_list] == [
        "TP1_PARTIAL", "TP2_HIT"]
    assert [item.args[1] for item in mirror.call_args_list] == [
        "TP2_HIT"]


def test_monitor_prioritizes_all_exchange_closes_over_telegram_delivery():
    actions = []
    rows = [signal(id=i, tp1=102., strategy_runner_mode="single_target") for i in (77, 78)]
    with patch.object(main, "get_open_signals", return_value=rows), \
         patch.object(main, "get_klines_xperp", return_value=candle(high=102.4, low=99.5, close=102.2)), \
         patch.object(main, "update_signal_status"), \
         patch.object(main, "send_signal_update", side_effect=lambda row, *args: actions.append(("channel", row["id"]))), \
         patch.object(main.autotrader, "_dm", side_effect=lambda uid, message: actions.append(("dm", uid))), \
         patch.object(main, "time", SimpleNamespace(time=lambda: 2000.0)):
        def mirror(row, status, price, *, notify):
            assert status == "TP2_HIT"
            actions.append(("exchange", row["id"]))
            notify(row["id"], "closed")

        with patch.object(main.autotrader, "mirror_transition", side_effect=mirror):
            main._check_open_signals()

    assert actions == [("exchange", 77), ("exchange", 78), ("channel", 77), ("dm", 77),
                       ("channel", 78), ("dm", 78)]


def test_exchange_backstop_wins_over_tp2_inside_same_candle():
    # Even an optional deep-feed disagreement cannot undo a real exchange
    # backstop fill on the traded X-Perp venue.
    with patch.object(main, "STOP_EXCHANGE_BACKSTOP_R", 1.5), \
         patch("config.STOP_REQUIRE_GLOBAL_CONFIRM", True):
        update, notify, _ = run_monitor(
            signal(strategy_stop_on_close=1),
            candle(high=102.4, low=98.4, close=101.5),
            deep_breached=False)

    assert [item.args[1] for item in update.call_args_list] == ["SL_HIT"]
    assert update.call_args.args[2] == 98.5
    assert [item.args[1] for item in notify.call_args_list] == ["SL_HIT"]


def test_single_target_does_not_invent_intermediate_tp1_transition():
    update, notify, mirror = run_monitor(
        signal(tp1=102.0, tp2=102.0, strategy_runner_mode="single_target",
               strategy_tp1_close_frac=1.0),
        candle(high=102.4, low=99.5, close=102.2))

    assert [item.args[1] for item in update.call_args_list] == ["TP2_HIT"]
    assert [item.args[1] for item in notify.call_args_list] == ["TP2_HIT"]
    assert [item.args[1] for item in mirror.call_args_list] == ["TP2_HIT"]


def test_native_market_signal_ignores_price_path_before_publication():
    row = signal(
        source="stock_xperp_native_shadow",
        reason="Native stock X-Perp shadow cross-sectional reversal",
        opened_at=1081.0,
        strategy_bar_seconds=60,
        strategy_entry_bar_ts=1000.0,
        strategy_runner_mode="single_target",
        strategy_tp1_close_frac=1.0,
    )
    bars = {
        "time": [1020.0, 1080.0, 1140.0],
        "open": [100.0, 100.0, 100.0],
        "high": [103.0, 100.2, 100.2],
        "low": [98.0, 99.8, 99.8],
        "close": [100.0, 100.0, 100.0],
        "confirmed": [True, True, False],
    }
    with patch.object(main, "get_open_signals", return_value=[row]), \
         patch.object(main, "get_klines_xperp", return_value=bars) as fetch, \
         patch.object(main, "update_signal_status") as update, \
         patch.object(main, "send_signal_update") as notify, \
         patch.object(main.autotrader, "mirror_transition"), \
         patch.object(main, "time", SimpleNamespace(time=lambda: 1200.0)):
        main._check_open_signals()
    assert fetch.call_args.kwargs["interval"] == "1m"
    update.assert_not_called()
    notify.assert_not_called()


def test_native_gap_through_stop_uses_next_bar_open_and_real_loss_r():
    row = signal(
        source="stock_xperp_native_shadow",
        reason="Native stock X-Perp shadow cross-sectional reversal",
        direction="SHORT", entry_price=100.0, sl=101.0,
        tp1=97.5, tp2=97.5, opened_at=1081.0,
        strategy_bar_seconds=60, strategy_entry_bar_ts=1000.0,
        strategy_runner_mode="single_target", strategy_tp1_close_frac=1.0,
    )
    bars = {
        "time": [1080.0, 1140.0],
        "open": [100.0, 102.5], "high": [100.4, 103.0],
        "low": [99.8, 102.0], "close": [100.1, 102.7],
        "confirmed": [True, False],
    }
    update, notify, mirror = run_monitor(row, bars)

    assert update.call_args.args[1] == "SL_HIT"
    assert update.call_args.args[2] == 102.5
    assert update.call_args.kwargs["realized_r"] == -2.5
    assert notify.call_args.args[2] == 102.5
    assert mirror.call_args.args[2] == 102.5


@pytest.mark.parametrize(('direction', 'target_print', 'stop_print', 'target', 'stop'), [
    ('LONG', 103., 98., 102., 99.),
    ('SHORT', 97., 102., 98., 101.),
])
def test_native_double_touch_uses_target_observed_before_the_stop(direction, target_print, stop_print, target, stop):
    from test_entry_window import seconds, frame

    raw = seconds({0: (100, 100, 100, 100, 1), 5: (target_print,) * 4 + (1,),
                   25: (stop_print,) * 4 + (1,)})
    for bar in raw:
        bar[0] = str(int(bar[0]) + 120_000)
    bars = frame(raw)
    bars['time'] = [120., 180.]
    row = signal(source='stock_xperp_native_shadow', opened_at=71., direction=direction,
                 strategy_entry_bar_ts=60., strategy_bar_seconds=60, strategy_runner_mode='single_target',
                 strategy_tp1_close_frac=1., tp1=target, tp2=target, sl=stop)
    with patch('src.binance_client.get_xperp_entry_seconds', return_value=raw) as load, \
            patch('src.binance_client.get_xperp_entry_second_trades') as trades:
        update, notify, mirror = run_monitor(row, bars)

    load.assert_called_once_with('TESTUSDT', 120)
    trades.assert_not_called()
    assert update.call_args.args[1:3] == ('TP2_HIT', target)
    assert update.call_args.kwargs['realized_r'] == 2.
    assert notify.call_args.args[1:3] == mirror.call_args.args[1:3] == ('TP2_HIT', target)


def test_native_exit_minute_without_ordered_evidence_stays_open():
    row = signal(source='stock_xperp_native_shadow', opened_at=71., strategy_bar_seconds=60,
                 strategy_runner_mode='single_target', strategy_tp1_close_frac=1., tp1=102.)
    bars = dict(time=[120., 180.], open=[100., 103.], high=[103., 103.], low=[98., 103.],
                close=[100., 103.], confirmed=[True, True], volume_contracts=[3., 1.])
    with patch('src.binance_client.get_xperp_entry_seconds', return_value=[]) as load:
        update, notify, mirror = run_monitor(row, bars)

    load.assert_called_once_with('TESTUSDT', 120)
    update.assert_not_called()
    notify.assert_not_called()
    mirror.assert_not_called()


def test_native_exit_both_in_one_second_uses_first_verified_trade_price():
    from test_entry_window import seconds, frame

    raw = seconds({5: (100., 103., 98., 103., 3)})
    row = signal(source='stock_xperp_native_shadow', opened_at=0., strategy_bar_seconds=60,
                 strategy_runner_mode='single_target', strategy_tp1_close_frac=1., tp1=102.)
    ticks = [dict(ts=5300, tradeId=3, px=103., sz=1.), dict(ts=5100, tradeId=1, px=100., sz=1.),
             dict(ts=5200, tradeId=2, px=98., sz=1.)]
    with patch('src.binance_client.get_xperp_entry_seconds', return_value=raw), \
            patch('src.binance_client.get_xperp_entry_second_trades', return_value=ticks) as trades:
        update, notify, mirror = run_monitor(row, frame(raw))

    trades.assert_called_once_with('TESTUSDT', 5)
    assert update.call_args.args[1:3] == ('SL_HIT', 98.)
    assert update.call_args.kwargs['realized_r'] == -2.
    assert notify.call_args.args[1:3] == mirror.call_args.args[1:3] == ('SL_HIT', 98.)


def test_native_publication_minute_pre_entry_wicks_cannot_close_or_notify():
    from test_entry_window import seconds,frame
    raw=seconds({5:(100,104,98,100,1)})
    row=signal(source='stock_xperp_native_shadow',opened_at=10.5,
        strategy_entry_bar_ts=0,strategy_bar_seconds=60,strategy_runner_mode='single_target',
        strategy_tp1_close_frac=1.,tp1=102,tp2=102)
    with patch('src.binance_client.get_xperp_entry_seconds',return_value=raw),\
            patch('src.binance_client.get_xperp_entry_second_trades') as ticks:
        update,notify,mirror=run_monitor(row,frame(raw))
    update.assert_not_called();notify.assert_not_called();mirror.assert_not_called()
    ticks.assert_not_called()


def test_native_post_publication_second_gap_keeps_observed_loss():
    from test_entry_window import seconds,frame
    raw=seconds({0:(100,100,100,100,1),20:(98,98,98,98,1)})
    row=signal(source='stock_xperp_native_shadow',opened_at=10.5,
        strategy_entry_bar_ts=0,strategy_bar_seconds=60,strategy_runner_mode='single_target',
        strategy_tp1_close_frac=1.,tp1=102,tp2=102)
    with patch('src.binance_client.get_xperp_entry_seconds',return_value=raw):
        update,notify,mirror=run_monitor(row,frame(raw))
    assert update.call_args.args[1:3]==('SL_HIT',98)
    assert update.call_args.kwargs['realized_r']==-2
    assert notify.call_args.args[2]==98 and mirror.call_args.args[2]==98


def test_native_fractional_publication_second_stop_precedes_later_target():
    from test_entry_window import seconds, frame

    raw = seconds({10: (104, 104, 98, 98, 2), 30: (103, 103, 103, 103, 1)})
    raw[10][6] = "0"
    raw[30][6] = "0"
    minute = frame(raw)
    minute["volume_contracts"] = [3., 0.]
    minute["volume"] = [2., 0.]  # rounded sum can differ by timeframe
    trades = [dict(ts="10100", tradeId="1", px="104", sz="1"),
              dict(ts="10600", tradeId="2", px="98", sz="1")]
    row = signal(source="stock_xperp_native_shadow", opened_at=10.5,
                 strategy_entry_bar_ts=0, strategy_bar_seconds=60,
                 strategy_runner_mode="single_target", strategy_tp1_close_frac=1.,
                 tp1=102, tp2=102)
    with patch("src.binance_client.get_xperp_entry_seconds", return_value=raw), \
         patch("src.binance_client.get_xperp_entry_second_trades", return_value=trades):
        update, notify, mirror = run_monitor(row, minute)
    assert update.call_args.kwargs["realized_r"] == -2
    for transition in (update, notify, mirror):
        assert transition.call_args.args[1:3] == ("SL_HIT", 98)


def test_stop_notification_shows_gap_adjusted_r():
    sent = []
    row = signal(direction="SHORT", entry_price=100.0, sl=101.0)
    with patch.object(notifier, "_send_message",
                      side_effect=lambda message: sent.append(message) or True):
        assert notifier.send_signal_update(row, "SL_HIT", 102.5)

    assert "-2.50R" in sent[0]


def test_single_target_update_uses_single_target_wording():
    sent = []
    row = signal(tp1=102.0, tp2=102.0,
                 strategy_runner_mode="single_target",
                 strategy_tp1_close_frac=1.0)
    with patch.object(notifier, "_send_message",
                      side_effect=lambda message: sent.append(message) or True):
        assert notifier.send_signal_update(row, "TP2_HIT", 102.0)

    assert "ЦЕЛЬ ДОСТИГНУТА" in sent[0]
    assert "TP2 ДОСТИГНУТ" not in sent[0]


def test_profitable_time_exit_is_not_presented_as_a_failed_signal():
    sent = []
    row = signal(entry_price=100.0, sl=99.0, direction="LONG")
    with patch.object(notifier, "_send_message",
                      side_effect=lambda message: sent.append(message) or True):
        assert notifier.send_signal_update(row, "EXPIRED", 101.26)

    assert "ЗАКРЫТО ПО ВРЕМЕНИ В ПЛЮС" in sent[0]
    assert "+1.26R" in sent[0]
    assert "полная цель не была достигнута" in sent[0]


def test_losing_time_exit_is_labeled_as_a_loss():
    sent = []
    row = signal(entry_price=100.0, sl=99.0, direction="LONG")
    with patch.object(notifier, "_send_message",
                      side_effect=lambda message: sent.append(message) or True):
        assert notifier.send_signal_update(row, "EXPIRED", 99.6)

    assert "ЗАКРЫТО ПО ВРЕМЕНИ В МИНУС" in sent[0]
    assert "-0.40R" in sent[0]


def test_fixed_runner_update_reports_its_actual_strategy_interval():
    sent = []
    row = signal(strategy_bar_seconds=300)
    with patch.object(notifier, "_send_message",
                      side_effect=lambda message: sent.append(message) or True):
        assert notifier.send_signal_update(row, "TP1_PARTIAL", 101.0)

    assert "следующей 5m свечи" in sent[0]


def test_original_stop_after_observed_tp1_wins_over_same_bar_tp2():
    row = signal(
        status="TP1_PARTIAL", tp1=100.5, tp2=102.0, sl=99.0,
        strategy_tp1_close_frac=.05, runner_activation_bar_ts=1000.0,
        tp1_hit_at=1050.0)
    update, notify, mirror = run_monitor(
        row, candle(high=102.4, low=98.8, close=99.2))

    assert [item.args[1] for item in update.call_args_list] == ["TP1_STOP"]
    assert update.call_args.kwargs["realized_r"] == -.925
    assert [item.args[1] for item in notify.call_args_list] == ["TP1_STOP"]
    assert [item.args[1] for item in mirror.call_args_list] == ["TP1_STOP"]
    assert "TP1_STOP" in db.FINAL_STATUSES
    assert "TP1_STOP" in db.TP1_STATUSES
    assert "TP1_STOP" not in db.PROFIT_STATUSES


def test_short_runner_uses_the_same_post_tp1_stop_ordering():
    row = signal(
        direction="SHORT", status="TP1_PARTIAL", tp1=99.5, tp2=98.0,
        sl=101.0, strategy_tp1_close_frac=.05,
        runner_activation_bar_ts=1000.0, tp1_hit_at=1050.0)
    update, notify, mirror = run_monitor(
        row, candle(high=101.2, low=97.6, close=100.8))

    assert update.call_args.args[1] == "TP1_STOP"
    assert update.call_args.kwargs["realized_r"] == -.925
    assert notify.call_args.args[1] == "TP1_STOP"
    assert mirror.call_args.args[1] == "TP1_STOP"


def test_tp1_stop_notification_reports_blended_result():
    sent = []
    row = signal(tp1=100.5, strategy_tp1_close_frac=.05)
    with patch.object(notifier, "_send_message",
                      side_effect=lambda message: sent.append(message) or True):
        assert notifier.send_signal_update(row, "TP1_STOP", 99.0)

    assert "ОСТАТОК ЗАКРЫТ ПО СТОПУ" in sent[0]
    assert "-0.925R" in sent[0]
