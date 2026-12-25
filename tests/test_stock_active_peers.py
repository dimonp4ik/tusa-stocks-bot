from statistics import fmean, stdev

import pytest

from src.stock_active_peers import active_peer_evidence, active_peer_hour_moves, long_breadth_evidence
from src.stock_xperp_native_shadow import AUDITED_SYMBOLS


def test_active_consensus_uses_contract_volume_and_never_uses_a_later_bar():
    symbols = sorted(AUDITED_SYMBOLS)[:12]
    closes = [100. + i/10. for i in range(10)]
    frames = {s: dict(time=[900,1800,2700], close=[100., 100., final],
                      volume_contracts=[0., 1., 1.], volume=[0.,0.,0.])
              for s, final in zip(symbols[:10], closes, strict=True)}
    frames[symbols[10]] = dict(time=[900,1800,2700], close=[100.,100.,99.],
                               volume_contracts=[1.,1.,0.])
    frames[symbols[11]] = dict(time=[1800,2700,3600], close=[100.,100.,500.],
                               volume_contracts=[1.,1.,1.])
    evidence = active_peer_evidence(frames, 2700)
    assert symbols[11] not in evidence
    own = evidence[symbols[10]]
    assert own["active_peer_aligned_count"] == 11
    assert own["active_peer_count"] == 10
    assert own["own_recent_traded_bars"] == 1
    moves = [x/100.-1. for x in closes]
    assert own["active_peer_z"] == pytest.approx((.01+fmean(moves))/stdev(moves))


def test_peer_score_omits_z_when_basket_has_no_dispersion():
    frames = {s:dict(time=[900,1800,2700],close=[100.,101.,102.],volume_contracts=[1.,1.,1.])
              for s in sorted(AUDITED_SYMBOLS)[:10]}
    evidence = active_peer_evidence(frames,2700)
    assert len(evidence) == 10
    assert all("active_peer_z" not in row for row in evidence.values())


def test_hourly_breadth_requires_two_active_aligned_hours_and_excludes_leveraged_peers():
    frame = dict(time=list(range(0, 8100, 900)), close=[100.] * 8 + [99.],
                 volume=[0.] * 9, volume_contracts=[0., 1., 1., 1., 0., 1., 1., 1., 0.],
                 confirmed=[1] * 9)
    frames = {
        "AAPLUSDT": frame,
        "NVDAUSDT": dict(frame, volume_contracts=[0., 1., 1., 0., 0., 1., 1., 1., 1.]),
        "AMDUSDT": dict(frame, confirmed=[1] * 8 + [0]),
        "METAUSDT": dict(frame, time=list(range(900, 9000, 900))),
        "SOXSUSDT": frame,
    }
    assert active_peer_hour_moves(frames, 7200) == {"AAPLUSDT": pytest.approx(-.01)}


def test_long_breadth_excludes_the_signal_and_requires_twelve_other_peers():
    moves = {f"down{i}": -.002 for i in range(8)} | {f"up{i}": .001 for i in range(4)}
    assert long_breadth_evidence(moves, "signal")["long_breadth_blocked"] == 1
    assert long_breadth_evidence(moves, "down0")["long_breadth_blocked"] == 0
    moves["down0"] = .001
    assert long_breadth_evidence(moves, "signal")["long_breadth_blocked"] == 0


def test_exit_range_uses_only_aligned_closed_traded_bars():
    import json
    from src.stock_active_peers import exit_range_evidence
    from src.decision_context import context_json
    f = dict(time=list(range(0, 900*17, 900)), close=[100]*17, low=[99]*17,
             high=[101]*17, volume=[1]*17, confirmed=[1]*17)
    f["close"][0] = 90
    at = f["time"][-1]
    result = exit_range_evidence(f, at)
    assert abs(result["exit_range16_fraction"] - (11/90 + 15*.02)/16) < 1e-12
    assert json.loads(context_json(result))["decision_evidence"] == result
    assert not exit_range_evidence(f, at-900)
    assert not exit_range_evidence(None, at)
    f["volume"][1:5] = [0]*4
    assert exit_range_evidence(f, at)["exit_range16_active"] == 12
    for field, value in (("confirmed", 0), ("volume", 0), ("high", float("nan")), ("low", 111)):
        other = {k:list(v) for k,v in f.items()}
        other[field][-1] = value
        assert not exit_range_evidence(other, at)
