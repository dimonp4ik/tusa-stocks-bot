from unittest.mock import Mock, patch

import pytest

import main
from src.execution_guard import execution_quote_with_retry
from src.publication_book import publication_book


def book(spread_bps, stamp=100_000):
    offset = spread_bps / 200
    return dict(ts=stamp, asks=[[100 + offset, 10]], bids=[[100 - offset, 10]])


@pytest.mark.parametrize('second,blocked', [
    (book(80, 100_100), True), (book(3, 100_100), False),
    (book(80), False), (book(80, 10), False), (None, False),
])
def test_only_two_distinct_fresh_wide_books_block_publication(second, blocked):
    fetch = Mock(side_effect=[book(80), second])
    wait = Mock()
    assert publication_book(fetch, clock=lambda: 100.2, sleep=wait)[0] is blocked
    wait.assert_called_once_with(.35)


def test_execution_rechecks_are_staggered_and_cannot_run_past_the_deadline():
    fetch = Mock(side_effect=[book(80), book(80, 100_200), book(3, 100_800)])
    now = 100_000
    elapsed = []

    def sleep(seconds):
        nonlocal now
        elapsed.append(seconds)
        now += seconds * 1000

    with pytest.raises(ValueError, match='entry deadline elapsed'):
        execution_quote_with_retry(fetch, 'LONG', 1, clock_ms=lambda: now, sleep=sleep,
                                   deadline_ms=100_500)
    assert fetch.call_count == 2
    assert elapsed == pytest.approx([.2, .6])


@pytest.mark.parametrize("paper", [False, True])
def test_wide_candidate_does_not_take_the_remaining_signal_slot(paper, caplog):
    stock = hasattr(main, '_publish_stock_venue_candidates')
    publish = main._publish_stock_venue_candidates if stock else main._publish_venue_candidates
    source = 'stock_xperp_native_shadow' if stock else 'venue_shadow_profit_first_2r'
    candidates = [(dict(symbol=f'{s}USDT', direction='LONG', source=source,
                        _shadow_only=paper, strategy_entry_bar_ts=980.), i)
                  for i, s in enumerate(('BILL', 'LINK'), 1)]
    books = [book(80, 999_100), book(79, 999_200), book(2, 999_300)]
    with caplog.at_level('INFO'), patch.object(main.time, 'time', return_value=1000.), \
            patch('src.publication_book.time.sleep'), \
            patch.object(main, 'get_recent_signals', return_value=[]), \
            patch.object(main, 'send_signal', return_value=True) as send, \
            patch.object(main, 'mark_setup_blocked') as blocked, \
            patch.object(main, 'mark_setup_sent') as sent, \
            patch.object(main, '_cache_signal'), \
            patch.object(main._okx_trade, 'get_order_book', side_effect=books) as order_book, \
            patch.object(main.autotrader, 'open_positions_for_signal') as open_positions:
        if stock:
            with patch.object(main, 'is_earnings_blackout', return_value=(False, '')):
                result = publish(candidates, instruments={'BILL': 'BILL-X', 'LINK': 'LINK-X'})
        else:
            result = publish(candidates, instruments={'BILL': 'BILL-X', 'LINK': 'LINK-X'})
    assert result == 1
    assert order_book.call_count == 3
    blocked.assert_called_once_with(1, 'spread_at_publish')
    sent.assert_called_once_with(2)
    assert send.call_args.args[0]['symbol'] == 'LINKUSDT'
    assert candidates[0][0]['_publication_book'][0].spread_bps > 5
    assert candidates[1][0]['_publication_book'][0].spread_bps < 5
    if stock:
        messages = [r.getMessage() for r in caplog.records if r.message.startswith("Stock publication book")]
        assert len(messages) == 2
        assert ("setup=1 symbol=BILLUSDT bar=980.0 direction=LONG receipts_ms=1000000,1000000 "
                "checked_ms=1000000 spread_bps=79.0 wide=True late=False") in messages[0]
        assert ("setup=2 symbol=LINKUSDT bar=980.0 direction=LONG receipts_ms=1000000 "
                "checked_ms=1000000 spread_bps=2.0 wide=False late=False") in messages[1]
    if paper:
        open_positions.assert_not_called()


@pytest.mark.parametrize("paper", [False, True])
@pytest.mark.parametrize("direction,level", [("LONG", 100.02), ("SHORT", 99.98)])
def test_native_book_price_must_respect_backing_level(paper, direction, level):
    analysis = dict(symbol="MSTRUSDT", direction=direction, source="stock_xperp_native_shadow",
                    _shadow_only=paper, strategy_entry_bar_ts=980., current_price=level,
                    _decision_context=dict(direction=direction, backing_level=level))
    with patch.object(main.time, "time", return_value=1000.), \
            patch.object(main, "get_recent_signals", return_value=[]), \
            patch.object(main, "is_earnings_blackout", return_value=(False, "")), \
            patch.object(main, "send_signal") as send, \
            patch.object(main, "mark_setup_blocked") as blocked, \
            patch.object(main._okx_trade, "get_order_book", return_value=book(2, 999_100)), \
            patch.object(main.autotrader, "open_positions_for_signal") as open_positions:
        counts = {}
        assert main._publish_stock_venue_candidates(
            [(analysis, 1)], diagnostics=counts, instruments={"MSTR": "MSTR-X"}) == 0
    assert counts == {"backing_level_at_publish": 1}
    blocked.assert_called_once_with(1, "backing_level_at_publish")
    send.assert_not_called()
    open_positions.assert_not_called()


@pytest.mark.parametrize("paper", [False, True])
@pytest.mark.parametrize("direction,level,side", [("LONG", 99., 1), ("SHORT", 101., -1)])
def test_native_entry_and_bracket_use_the_executable_book_side(paper, direction, level, side):
    from src.telegram_notifier import bracket_for_analysis

    analysis = dict(symbol="MSTRUSDT", direction=direction, source="stock_xperp_native_shadow",
                    _shadow_only=paper, strategy_entry_bar_ts=980., current_price=100.25,
                    zone_entry_price=100., fixed_stop_atr=1., fixed_target_r=2.5,
                    _decision_context=dict(direction=direction, backing_level=level))
    with patch.object(main.time, "time", return_value=1000.), \
            patch.object(main, "get_recent_signals", return_value=[]), \
            patch.object(main, "is_earnings_blackout", return_value=(False, "")), \
            patch.object(main, "mark_setup_sent"), \
            patch.object(main, "_cache_signal"), \
            patch.object(main, "send_signal", return_value=True) as send, \
            patch.object(main._okx_trade, "get_order_book", return_value=book(2, 999_100)):
        assert main._publish_stock_venue_candidates(
            [(analysis, 1)], instruments={"MSTR": "MSTR-X"}) == 1

    msg = send.call_args.args[0]
    entry = 100. + .01 * side
    risk = entry * main.NATIVE_STOCK_STOP_FRACTION
    assert msg["current_price"] == msg["market_price"] == msg["entry_low"] == msg["entry_high"] == entry
    assert msg["zone_entry_price"] == 100.
    assert bracket_for_analysis(msg, entry) == pytest.approx((entry + side * risk * 2.5,
                                                             entry + side * risk * 2.5,
                                                             entry - side * risk))


@pytest.mark.parametrize("paper", [False, True])
@pytest.mark.parametrize("snapshot", [None, book(2, 10), book(80, 999_100)])
def test_native_missing_fresh_executable_quote_cannot_record_a_trade(paper, snapshot):
    analysis = dict(symbol="MSTRUSDT", direction="LONG", source="stock_xperp_native_shadow",
                    _shadow_only=paper, strategy_entry_bar_ts=980., current_price=100.)
    with patch.object(main.time, "time", return_value=1000.), \
            patch.object(main, "get_recent_signals", return_value=[]), \
            patch.object(main, "is_earnings_blackout", return_value=(False, "")), \
            patch.object(main, "send_signal") as send, \
            patch.object(main, "mark_setup_blocked") as blocked, \
            patch.object(main._okx_trade, "get_order_book", return_value=snapshot):
        counts = {}
        assert main._publish_stock_venue_candidates(
            [(analysis, 1)], diagnostics=counts, instruments={"MSTR": "MSTR-X"}) == 0

    assert counts == {"book_unconfirmed_at_publish": 1}
    blocked.assert_called_once_with(1, "book_unconfirmed_at_publish")
    send.assert_not_called()
