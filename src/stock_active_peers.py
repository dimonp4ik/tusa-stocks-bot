"""Causal traded-basket evidence for the native stock reversal."""

import math
from statistics import fmean, median, stdev

from src.stock_xperp_native_shadow import AUDITED_SYMBOLS, MINIMUM_UNIVERSE, active_volume_bars


_BREADTH_EXCLUDE = frozenset({"SOXLUSDT", "SOXSUSDT", "EWYUSDT", "DRAMUSDT", "SNXXUSDT", "SKHYUSDT"})


def active_peer_hour_moves(candles_by_symbol, signal_bar_ts):
    """Use aligned closed candles and the same active peers for both hourly periods."""
    expected = [signal_bar_ts - i * 900 for i in range(8, -1, -1)]
    moves = {}
    for symbol in (AUDITED_SYMBOLS - _BREADTH_EXCLUDE) & candles_by_symbol.keys():
        frame = candles_by_symbol[symbol]
        times = frame.get("time") or []
        close = frame.get("close") or []
        volume = frame.get("volume_contracts", frame.get("volume")) or []
        if list(times[-9:]) != expected or len(close) != len(times) or len(volume) != len(times):
            continue
        flags = frame.get("confirmed")
        if flags is not None and (len(flags) != len(times) or any(flag != 1 for flag in flags[-9:])):
            continue
        try:
            traded = [float(v) for v in volume[-8:]]
            first, mid, last = (float(close[i]) for i in (-9, -5, -1))
        except (ValueError, TypeError, OverflowError):
            continue
        if not all(math.isfinite(v) and v >= 0 for v in traded):
            continue
        if min(sum(v > 0 for v in traded[:4]), sum(v > 0 for v in traded[4:])) < 3:
            continue
        if all(math.isfinite(p) and p > 0 for p in (first, mid, last)):
            move = last / mid - 1
            if math.isfinite(move):
                moves[symbol] = move
    return moves


def long_breadth_evidence(peer_moves, own_symbol):
    """Return the frozen LONG veto together with the inputs used for audit."""
    peers = [move for symbol, move in peer_moves.items() if symbol != own_symbol]
    count = len(peers)
    rising = sum(move > 0 for move in peers)
    move = median(peers) if peers else None
    return dict(long_breadth_peer_count=count, long_breadth_rising_count=rising,
                long_breadth_median_move=move,
                long_breadth_blocked=int(count >= 12 and 3 * rising <= count and move <= -.0015))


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


def exit_range_evidence(frame, signal_bar_ts):
    """Observe normalized true range for exit research. No change to trade lifetime."""
    try:
        if not signal_bar_ts or signal_bar_ts % 900:
            return {}
        times = frame["time"]
        if list(times[-17:]) != [signal_bar_ts - i * 900 for i in range(16, -1, -1)]:
            return {}
        flags = frame.get("confirmed")
        if flags is not None and (len(flags) != len(times) or any(x != 1 for x in flags[-17:])):
            return {}
        volume = frame.get("volume_contracts", frame.get("volume"))
        close, low, high = (frame[k] for k in ("close", "low", "high"))
        if any(len(series) != len(times) for series in (volume, close, low, high)):
            return {}
        ranges = []
        for i in range(-16, 0):
            previous, lo, hi, qty = map(float, (close[i-1], low[i], high[i], volume[i]))
            if not all(map(math.isfinite, (previous, lo, hi, qty))) or min(previous, lo) <= 0 or hi < lo or qty < 0:
                return {}
            if qty > 0:
                ranges.append((max(previous, hi) - min(previous, lo)) / previous)
        if len(ranges) < 12:
            return {}
        value = fmean(ranges)
        if not math.isfinite(value):
            return {}
        return dict(exit_range16_fraction=value, exit_range16_active=len(ranges))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return {}
