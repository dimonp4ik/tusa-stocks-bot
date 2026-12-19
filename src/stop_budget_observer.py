"""Single-entry stop telemetry after protection. Never authorizes an order."""
import math


def stop_budget(state, equity, direction, fill, size, contract_value, stop,
                occupied, daily_limit, drawdown_limit):
    """Estimate loss in basis points, excluding other positions' future losses."""
    if direction not in ('LONG', 'SHORT') or type(occupied) is not int or occupied < 0:
        return None
    values = (equity, fill, size, contract_value, stop, state.get('daily_start'),
              state.get('peak'), daily_limit, drawdown_limit)
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in values):
        return None
    distance = fill - stop if direction == 'LONG' else stop - fill
    if distance <= 0 or max(daily_limit, drawdown_limit) >= 1:
        return None
    # Replay assumptions: 5 bps on both legs plus 10 bps slippage at the stop.
    loss = size * contract_value * (distance + .0005 * fill + .0015 * stop)
    day = equity - state['daily_start'] * (1 - daily_limit)
    peak = equity - max(equity, state['peak']) * (1 - drawdown_limit)
    bps = tuple(x / equity * 10000 for x in (loss, day, peak))
    if not all(map(math.isfinite, bps)):
        return None
    return (*bps, loss >= day, loss >= peak, occupied)
