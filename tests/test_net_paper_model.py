import pytest
from src.db import _net_model


def test_overlapping_entries_use_settled_balance_and_ignore_unknown_results():
    def row(key, opened, closed, realized):
        return dict(signal_key=key, opened_at=opened, closed_at=closed,
                    realized_r=realized, entry_price=100, sl=99)
    rows = [row(1, 1, 5, 2), row(2, 2, 3, 0), row(3, 3, 4, .05),
            row(4, 6, 7, 1), row(5, 2, 8, None), row(6, 4, 11, 5)]
    result = _net_model(rows, 5, 10, .001, 10)
    assert result['account_model_missing'] == 2
    assert result['wins'] == result['losses'] == result['max_loss_streak'] == 2
    assert result['unit_total_r'] == pytest.approx(2.65)
    assert result['account_return_pct'] == pytest.approx(100*((1+.005*1.75)*(1+.005*.9)-1))
    assert result['account_max_drawdown_pct'] == pytest.approx(.075)
