"""
Earnings-date blackout — the one gap SMC can't price.

An earnings report gaps a stock 5-10% overnight; no 15m structure setup
survives that coin flip. Rule: no NEW signals for a ticker that reports
TODAY or TOMORROW (ET). Covers both after-hours reports (gap hits next
open) and pre-market reports (gap already brewing). Open positions are
NOT touched — the 24/7 monitor manages those.

Source: Nasdaq public earnings calendar (no API key). One request per
date, covers every US ticker at once; cached 6h. Fail-open: if the API
is down we trade normally and log a warning — a missing blackout is a
risk, but freezing the whole bot on a calendar outage is worse.

Non-equity pool members (SPY/QQQ/EWY ETFs, XAU/XAG/CL/BZ commodities)
never report earnings → never blacked out. SK hynix reports appear under
its Nasdaq ADR ticker. Samsung Electronics uses its own IR events calendar.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from src import samsung_earnings_calendar

_log = logging.getLogger(__name__)
_ET = ZoneInfo("America/New_York")

# tickers that can never have earnings — skip the lookup entirely
# Funds and commodities only — these have no earnings date, so the calendar
# lookup is skipped for them. A ticker must NOT be listed here unless it is
# genuinely not a company: anything left in by mistake trades straight through
# its own earnings report, which is the exact gap risk this module exists to
# avoid. Verify with Nasdaq's quote API before adding
# (api.nasdaq.com/api/quote/<SYM>/info?assetclass=etf -> "...ETF" name).
# 2026-07-22: CBRS (Cerebras Systems) and SPCX (Space Exploration Technologies)
# were wrongly listed here and have been removed — both are real companies.
_NON_EQUITY_BASES = {
    "SPY",    # SPDR S&P 500 ETF
    "QQQ",    # Invesco QQQ Trust
    "EWY",    # iShares MSCI South Korea ETF
    "SOXL",   # Direxion Daily Semiconductor Bull 3X ETF
    "SOXS",   # Direxion Daily Semiconductor Bear 3X ETF
    "DRAM",   # Roundhill Memory ETF
    "XAU", "XAG", "CL", "BZ",   # gold, silver, WTI, Brent
}

# OKX uses the issuer name; Nasdaq lists reports under the ADR.
_NASDAQ_ALIASES = {"SKHYNIX": "SKHY"}

_CACHE_TTL = 6 * 3600
_FAILURE_TTL = 5 * 60
_REFRESH_TTL = _CACHE_TTL - 10 * 60
# date_str -> (fetched_at, {symbols}, successful_fetch). A short negative
# cache prevents one Nasdaq outage from adding two HTTP timeouts per candidate.
_cache: dict[str, tuple[float, set, bool]] = {}


def _base_of(symbol: str) -> str:
    s = str(symbol or "").upper()
    for q in ("USDT", "USDC"):
        if s.endswith(q):
            return s[: -len(q)]
    return s


def _reporters_on(date_str: str, *, refresh: bool = False) -> set:
    """Set of US tickers reporting on date_str, with stale fallback on errors."""
    now = time.time()
    hit = _cache.get(date_str)
    # Accept the old two-field cache during a hot module reload. A normal
    # Railway deployment starts a fresh process, but this avoids a rare scan
    # failure when a developer reloads only this module locally.
    successful = bool(hit and len(hit) >= 3 and hit[2])
    ttl = (_REFRESH_TTL if refresh else _CACHE_TTL) if successful else _FAILURE_TTL
    if hit and now - hit[0] < ttl:
        return hit[1]
    try:
        resp = requests.get(
            "https://api.nasdaq.com/api/calendar/earnings",
            params={"date": date_str},
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
            timeout=12,
        )
        resp.raise_for_status()
        body = resp.json()
        status = body.get("status")
        if not isinstance(status, dict) or str(status.get("rCode")) != "200":
            raise ValueError("calendar provider did not report success")
        data = body.get("data")
        if not isinstance(data, dict) or "rows" not in data:
            raise ValueError("calendar rows are missing")
        served_day = datetime.strptime(data["asOf"], "%a, %b %d, %Y").date().isoformat()
        if served_day != date_str:
            raise ValueError("calendar response is for a different day")
        rows = data["rows"]
        if rows is None:
            rows = []  # Nasdaq uses a null rows value for a valid empty day.
        if not isinstance(rows, list):
            raise ValueError("calendar rows are malformed")
        symbols = set()
        for row in rows:
            symbol = row.get("symbol") if isinstance(row, dict) else None
            if not isinstance(symbol, str) or not symbol.strip():
                raise ValueError("calendar ticker is missing or malformed")
            symbols.add(symbol.strip().upper())
        _cache[date_str] = (now, symbols, True)
        return symbols
    except Exception as e:
        _log.warning(f"Earnings calendar fetch failed for {date_str}: {e}")
        stale = _cache.get(date_str)
        symbols = stale[1] if stale else set()
        _cache[date_str] = (now, symbols, False)
        return symbols


def prefetch_earnings_calendar() -> None:
    """Fetch before the scan needs a date, including the next ET rollover."""
    today = datetime.now(_ET).date()
    for offset in range(3):
        _reporters_on((today + timedelta(days=offset)).isoformat(), refresh=True)


def earnings_calendar_status() -> str:
    """Expose freshness without performing a network request."""
    today = datetime.now(_ET).date()
    now = time.time()
    fresh = 0
    for day in (today, today + timedelta(days=1)):
        sample = _cache.get(day.isoformat())
        if sample and len(sample) >= 3 and sample[2] and 0 <= now - sample[0] < _CACHE_TTL:
            fresh += 1
    return f"Календарь отчётности США · актуальных дат {fresh}/2"


def is_earnings_blackout(symbol: str) -> tuple[bool, str]:
    """(blackout?, reason). True when the ticker reports today or tomorrow (ET)."""
    base = _base_of(symbol)
    if base == "SAMSUNG":
        return samsung_earnings_calendar.blackout()
    if base in _NON_EQUITY_BASES:
        return False, ""
    today = datetime.now(_ET).date()
    for label, d in (("сегодня", today), ("завтра", today + timedelta(days=1))):
        reporters = _reporters_on(d.isoformat())
        if base in reporters or _NASDAQ_ALIASES.get(base) in reporters:
            return True, f"отчёт {label} ({d.strftime('%d.%m')})"
    return False, ""
