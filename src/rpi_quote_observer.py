"""Compare ordinary and additional liquidity from one public OKX snapshot."""
import math

from src.execution_guard import SpreadLimitError, execution_quote, validate_book_freshness
from src.okx_trader import calc_contracts
from src.stock_xperp_native_shadow import backing_level_allows_entry


REFERENCE_MARGIN = 3.90
REFERENCE_LEVERAGE = 10


def compare_rpi_book(book, now_ms, direction, spec, *, backing_level):
    """Observe whether RPI changes public feasibility for one reference order."""
    validate_book_freshness(book, now_ms)
    combined = {"ts": book["ts"]}
    organic = combined.copy()
    extra_levels = 0
    for side in ("bids", "asks"):
        ordinary, total = [], []
        for price_value, total_value, ordinary_value, *_ in book[side]:
            price, total_qty, ordinary_qty = map(float, (price_value, total_value, ordinary_value))
            if (not all(math.isfinite(x) for x in (price, total_qty, ordinary_qty))
                    or price <= 0 or total_qty <= 0 or not 0 <= ordinary_qty <= total_qty):
                raise ValueError("invalid RPI level")
            total.append([price, total_qty])
            if ordinary_qty:
                ordinary.append([price, ordinary_qty])
            extra_levels += int(total_qty > ordinary_qty)
        if not ordinary or not total:
            raise ValueError("ordinary top of book not visible in combined snapshot")
        organic[side], combined[side] = ordinary, total

    def quote(snapshot):
        bid, ask = snapshot["bids"][0][0], snapshot["asks"][0][0]
        spread_bps = (ask-bid)/((ask+bid)/2)*10_000
        try:
            selected = execution_quote(snapshot, direction, None, now_ms,
                size_for_price=lambda px: calc_contracts(REFERENCE_MARGIN, REFERENCE_LEVERAGE, px, spec))
            if not all(backing_level_allows_entry(backing, px) for px in (selected.best, selected.worst)):
                return dict(status="backing_crossed", spread_bps=spread_bps)
            return dict(status="eligible", spread_bps=spread_bps, best=selected.best, average=selected.average,
                        contracts=selected.contracts)
        except SpreadLimitError:
            return dict(status="wide", spread_bps=spread_bps)
        except ValueError as exc:
            return dict(status=str(exc), spread_bps=spread_bps)

    if not math.isfinite(backing_level) or backing_level <= 0:
        raise ValueError("invalid backing level")
    backing = {"direction": direction, "backing_level": backing_level}
    ordinary = quote(organic)
    with_rpi = quote(combined)
    return dict(status="observed", snapshot_at_ms=int(book["ts"]), extra_levels=extra_levels,
                organic=ordinary, combined=with_rpi,
                rescued_from_wide=ordinary["status"]=="wide" and with_rpi["status"]=="eligible")
