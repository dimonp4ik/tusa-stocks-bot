"""Causal traded-basket evidence for the native stock reversal."""

import math
from statistics import fmean, stdev

from src.stock_xperp_native_shadow import AUDITED_SYMBOLS, MINIMUM_UNIVERSE, active_volume_bars


def active_peer_evidence(candles_by_symbol, signal_bar_ts):
    """Compare moves using peers with trades in both completed signal bars."""
    aligned = {}
    for symbol in sorted(AUDITED_SYMBOLS & candles_by_symbol.keys()):
        frame = candles_by_symbol[symbol]
        times = frame.get("time") or []
        close = frame.get("close") or []
        if (len(times) < 3 or len(close) != len(times)
                or list(times[-3:]) != [signal_bar_ts-1800, signal_bar_ts-900, signal_bar_ts]):
            continue
        try:
            first, final = float(close[-3]), float(close[-1])
        except (ValueError, TypeError, OverflowError):
            continue
        if not (math.isfinite(first) and math.isfinite(final) and first > 0 and final > 0):
            continue
        move = final / first - 1
        count = active_volume_bars(frame, len(close)-1, lookback=2)
        if math.isfinite(move):
            aligned[symbol] = (move, count)
    sample = [move for move, trades in aligned.values() if trades == 2]
    center, spread = (fmean(sample), stdev(sample)) if len(sample) >= MINIMUM_UNIVERSE else (None, None)
    evidence = {}
    for symbol, (move, trades) in aligned.items():
        fields = {"active_peer_count": len(sample), "active_peer_aligned_count": len(aligned)}
        if trades is not None:
            fields["own_recent_traded_bars"] = trades
        if spread and math.isfinite(spread):
            fields["active_peer_z"] = (move - center) / spread * (1 if move > 0 else -1)
        evidence[symbol] = fields
    return evidence
