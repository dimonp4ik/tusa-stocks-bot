import pytest
from src.stop_budget_observer import stop_budget


def sample(**changes):
    args = dict(state=dict(daily_start=130, peak=130), equity=130,
                direction="LONG", fill=100, size=6.5, contract_value=.1, stop=99,
                occupied=2, daily_limit=.01, drawdown_limit=.03)
    return stop_budget(**dict(args, **changes))


def test_confirmed_size_and_stop_costs():
    assert sample()[:3] == pytest.approx((59.925, 100, 300))
    assert sample()[3:] == (False, False, 2)
    assert sample(size=3.25)[0] == pytest.approx(sample()[0]/2)
    assert sample(direction="SHORT", stop=101)[0] == pytest.approx(60.075)


def test_current_headroom_and_new_peak():
    assert sample(equity=129)[3]
    assert sample(equity=126.5)[4]
    assert sample(equity=140)[2] == pytest.approx(300)


@pytest.mark.parametrize("changes", [dict(size=None), dict(fill=float("nan")), dict(stop=101),
    dict(direction="SHORT"), dict(occupied=-1), dict(contract_value=0), dict(state={})])
def test_no_estimate_when_evidence_is_incomplete(changes):
    assert sample(**changes) is None
