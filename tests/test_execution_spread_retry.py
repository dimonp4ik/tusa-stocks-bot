from unittest.mock import Mock
import pytest
from src.execution_guard import DepthSlippageLimitError, SpreadLimitError, execution_quote_with_retry


def book(ask):
    return dict(ts=10000, bids=[[99.99, 100]], asks=[[ask, 100]])


def test_transient_spread_reloads_and_uses_only_passing_book():
    fetch = Mock(side_effect=[book(101), book(100.01)])
    pause = Mock()
    b, quote = execution_quote_with_retry(fetch, 'LONG', 1, clock_ms=lambda: 10001, sleep=pause)
    assert quote.best == 100.01
    assert fetch.call_count == 2
    pause.assert_called_once_with(.2)


def test_persistent_spread_stops_after_three_checks_and_exposes_numbers():
    fetch = Mock(return_value=book(101))
    with pytest.raises(SpreadLimitError) as error:
        execution_quote_with_retry(fetch, 'SHORT', 1, clock_ms=lambda: 10001, sleep=Mock())
    assert fetch.call_count == 3
    assert error.value.measured > error.value.limit


@pytest.mark.parametrize("direction", ["LONG", "SHORT"])
def test_depth_refusal_exposes_average_and_worst_without_retry(direction):
    fetch = Mock(return_value=dict(ts=10000,
        asks=[[100.01, 1], [100.08, 10]], bids=[[99.99, 1], [99.92, 10]]))
    pause = Mock()
    with pytest.raises(DepthSlippageLimitError, match='depth slippage exceeds limit') as failure:
        execution_quote_with_retry(fetch, direction, 2, clock_ms=lambda: 10001, sleep=pause)
    stats = failure.value
    assert stats.limit == .0005
    assert stats.average < stats.limit < stats.worst
    assert stats.worst == pytest.approx(2 * stats.average)
    fetch.assert_called_once()
    pause.assert_not_called()


def test_retry_does_not_bypass_freshness_or_depth():
    stale = book(100.01)
    stale['ts'] = 0
    for second, match in ((stale, 'stale'), (book(100.01), 'insufficient')):
        fetch = Mock(side_effect=[book(101), second])
        with pytest.raises(ValueError, match=match):
            execution_quote_with_retry(fetch, 'LONG', 101, clock_ms=lambda: 10001, sleep=Mock())
        assert fetch.call_count == 2
