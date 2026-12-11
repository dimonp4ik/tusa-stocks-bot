"""
OKX EU private trade API client (v5) for user autotrading.

Per-user credentials are passed into every call — this module holds no global
API keys. Host defaults to my.okx.com (OKX EU / MiCA entity, where X-Perp
instruments live); override with OKX_TRADE_BASE_URL.

Execution model (mirrors the signal engine):
  - entry: market order, isolated margin, fixed 10x leverage
  - protection: separate reduce-only OCO algo (TP at tp2, SL at sl), market close
  - post-TP1 trailing: the engine amends the algo's SL trigger every monitor
    cycle; engine transitions (TP2_HIT / TP1_TRAIL / EXPIRED...) market-close
    whatever the exchange algo hasn't closed yet.

Every public function returns (ok: bool, payload) and never raises — callers
loop over many users and one user's failure must not break the rest.
"""
import base64
import hashlib
import hmac
import json
import logging
import math
import os
import re
import time
from datetime import datetime, timezone
from decimal import Decimal

import requests

from src.okx_order_rejections import REJECTED_ENTRY_CODES

_log = logging.getLogger(__name__)

_BASE_URL_DEFAULT = "https://my.okx.com"


def _base_url() -> str:
    return os.getenv("OKX_TRADE_BASE_URL", _BASE_URL_DEFAULT).strip().rstrip("/")


def _timestamp() -> str:
    # OKX wants ISO8601 with milliseconds, e.g. 2026-07-05T12:31:04.123Z
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _sign(secret: str, ts: str, method: str, path: str, body: str) -> str:
    msg = f"{ts}{method}{path}{body}"
    mac = hmac.new(secret.encode(), msg.encode(), hashlib.sha256)
    return base64.b64encode(mac.digest()).decode()


def _request(creds: dict, method: str, path: str, params: dict = None,
             body: dict = None, timeout: int = 15, *,
             deadline_ms: int | None = None, base_url: str | None = None) -> tuple:
    """Signed request. creds = {api_key, api_secret, passphrase}.
    Returns (ok, data-list-or-error-string)."""
    try:
        query = ""
        if params:
            query = "?" + "&".join(f"{k}={v}" for k, v in params.items())
        body_str = json.dumps(body) if body else ""
        ts = _timestamp()
        sign_path = path + query
        headers = {
            "OK-ACCESS-KEY":        creds["api_key"],
            "OK-ACCESS-SIGN":       _sign(creds["api_secret"], ts, method, sign_path, body_str),
            "OK-ACCESS-TIMESTAMP":  ts,
            "OK-ACCESS-PASSPHRASE": creds["passphrase"],
            "Content-Type":         "application/json",
        }
        if deadline_ms is not None:
            headers['expTime'] = str(deadline_ms)
        # Explicit override is confined to the official EU read-only
        # configuration diagnostic. Order paths never retry on another host.
        if base_url is not None and (base_url!='https://eea.okx.com'
                or method!='GET' or path!='/api/v5/account/config'):
            return False,'unsupported regional diagnostic'
        url = (base_url or _base_url()) + sign_path
        if method == "GET":
            if base_url is not None:
                resp = requests.get(url, headers=headers, timeout=timeout, allow_redirects=False)
            else:
                resp = requests.get(url, headers=headers, timeout=timeout)
        else:
            resp = requests.post(url, headers=headers, data=body_str, timeout=timeout)
        j = resp.json()
        code = str(j.get("code"))
        rejected = j.get("data")
        if isinstance(rejected, list) and any(
                isinstance(item, dict) and item.get("ordId")
                and (code in REJECTED_ENTRY_CODES or str(item.get("sCode")) in REJECTED_ENTRY_CODES)
                for item in rejected):
            return False, "request failed: conflicting OKX rejection and order identity"
        if str(j.get("code")) == "0":
            data = j.get("data")
            for item in data if isinstance(data, list) else []:
                if isinstance(item, dict) and str(item.get("sCode", "0")) != "0":
                    return False, f"{item.get('sMsg') or 'order rejected'} (sCode {item['sCode']})"
            return True, data
        # Preserve the actual rejection code for a single rejected request;
        # the outer 1/2 only says that the operation failed.
        if code in REJECTED_ENTRY_CODES:
            return False, f"{j.get('msg') or 'order rejected'} (code {j['code']})"
        if (str(j.get("code")) in {"1", "2"} and isinstance(rejected,list)
                and len(rejected)==1 and isinstance(rejected[0],dict)
                and str(rejected[0].get("sCode")) in REJECTED_ENTRY_CODES
                and not rejected[0].get("ordId")):
            item=rejected[0]
            return False,f"{item.get('sMsg') or 'order rejected'} (sCode {item['sCode']})"
        # Per-order errors sit inside data[0].sMsg with outer code 1/2
        detail = ""
        try:
            d0 = (j.get("data") or [{}])[0]
            detail = d0.get("sMsg") or ""
        except Exception:
            pass
        return False, f"{j.get('msg') or detail or 'unknown error'} (code {j.get('code')}{', ' + detail if detail and j.get('msg') else ''})"
    except Exception as e:
        return False, f"request failed: {e}"


# ── Public data (no auth) ─────────────────────────────────────────────────────

_spec_cache = {"at": 0.0, "by_id": {}}
_SPEC_TTL = 24 * 3600


def get_xperp_spec(inst_id: str) -> dict | None:
    """Instrument spec {ctVal, lotSz, minSz, tickSz, lever} for an X-Perp.
    Cached 24h (whole X-Perp list in one call)."""
    now = time.time()
    if now - _spec_cache["at"] > _SPEC_TTL or not _spec_cache["by_id"]:
        try:
            resp = requests.get(
                _base_url() + "/api/v5/public/instruments",
                params={"instType": "FUTURES"}, timeout=15,
            )
            data = resp.json().get("data", [])
            by_id = {}
            for x in data:
                iid = str(x.get("instId", ""))
                if "_UM_XPERP-" in iid and x.get("state") == "live":
                    by_id[iid] = {
                        "ctVal":  float(x["ctVal"]),
                        "lotSz":  float(x["lotSz"]),
                        "minSz":  float(x["minSz"]),
                        "tickSz": float(x["tickSz"]),
                        "lever":  float(x.get("lever") or 10),
                    }
            if by_id:
                _spec_cache["by_id"] = by_id
                _spec_cache["at"] = now
        except Exception as e:
            _log.warning(f"get_xperp_spec fetch failed: {e}")
    return _spec_cache["by_id"].get(inst_id)


def get_last_price(inst_id: str) -> float | None:
    try:
        resp = requests.get(
            _base_url() + "/api/v5/market/ticker",
            params={"instId": inst_id}, timeout=10,
        )
        data = resp.json().get("data", [])
        return float(data[0]["last"]) if data else None
    except Exception as e:
        _log.warning(f"get_last_price {inst_id} failed: {e}")
        return None


def round_to_tick(px: float, tick: float) -> float:
    if tick <= 0:
        return px
    steps = round(px / tick)
    # Format through the tick's own decimals to kill float noise (0.30000000004)
    dec = max(0, f"{tick:.10f}".rstrip("0")[::-1].find("."))
    return round(steps * tick, dec)


# ── Account ───────────────────────────────────────────────────────────────────

def get_account_configuration(creds: dict, *, base_url: str | None = None) -> tuple:
    """Return the position mode and permissions of the requesting API key."""
    kwargs={'base_url':base_url} if base_url is not None else {}
    ok, data = _request(creds, "GET", "/api/v5/account/config", **kwargs)
    if not ok:
        return False, data
    try:
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            raise ValueError("account config response is empty")
        mode = str(data[0].get("posMode") or "").strip()
        if mode not in {"net_mode", "long_short_mode"}:
            raise ValueError(f"unknown position mode: {mode or 'missing'}")
        permissions = tuple(sorted({
            value.strip() for value in str(data[0].get("perm") or "").split(",")
            if value.strip()
        }))
        uid = str(data[0].get("uid") or "").strip()
        return True, {"position_mode": mode, "permissions": permissions,
                      "account_uid": uid if uid.isascii() and uid.isdecimal() else None}
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        return False, f"account configuration parse failed: {exc}"


def account_key(config: dict) -> str | None:
    uid = config.get("account_uid")
    return hashlib.sha256(f"okx:{uid}".encode("ascii")).hexdigest() if uid else None


def get_position_mode(creds: dict) -> tuple:
    """Compatibility wrapper for callers that only need the position mode."""
    ok, config = get_account_configuration(creds)
    if not ok:
        return False, config
    return True, config["position_mode"]


def validate_autotrade_account(creds: dict) -> tuple:
    """Fail closed unless this key and account match the bot's order contract."""
    ok, config = get_account_configuration(creds)
    if not ok:
        return False, {"reason": "config_unavailable", "detail": str(config)}
    permissions = set(config["permissions"])
    if config["position_mode"] != "net_mode":
        return False, {"reason": "long_short_mode", "detail": config}
    if "trade" not in permissions:
        return False, {"reason": "trade_permission_missing", "detail": config}
    if not config.get("account_uid"):
        return False, {"reason": "account_identity_missing", "detail": config}
    return True, config

def get_balance(creds: dict) -> tuple:
    """(ok, total_equity_usd | error). Used for both key validation and sizing."""
    ok, data = _request(creds, "GET", "/api/v5/account/balance")
    if not ok:
        return False, data
    try:
        total = float(data[0]["totalEq"])
        if not math.isfinite(total):
            return False, "balance parse failed: non-finite totalEq"
        return True, total
    except Exception as e:
        return False, f"balance parse failed: {e}"


def set_leverage(creds: dict, inst_id: str, lever: int = 10) -> tuple:
    """Isolated 10x on the instrument. 59107/'leverage not modified' → fine."""
    ok, data = _request(creds, "POST", "/api/v5/account/set-leverage", body={
        "instId": inst_id, "lever": str(lever), "mgnMode": "isolated",
    })
    if not ok and "not modified" in str(data).lower():
        return True, data
    return ok, data


# Per (api_key, inst_id) leverage-already-set cache — skips a redundant
# set-leverage round-trip on every trade once it's confirmed on the exchange.
_leverage_cache: set = set()


def ensure_leverage(creds: dict, inst_id: str, lever: int = 10) -> tuple:
    """Like set_leverage, but skips the API call if we've already set this
    exact (key, instrument, leverage) combo this process lifetime."""
    cache_key = (creds["api_key"], inst_id, lever)
    if cache_key in _leverage_cache:
        return True, "cached"
    ok, data = set_leverage(creds, inst_id, lever)
    if ok:
        _leverage_cache.add(cache_key)
    return ok, data


def _instrument_position_rows(data, inst_id: str) -> list:
    """Parse the instrument-scoped snapshot before drawing any conclusions."""
    if not isinstance(data, list):
        raise ValueError('positions response must be a list')
    positions = []
    for row in data:
        if not isinstance(row, dict) or row.get('instId') != inst_id:
            raise ValueError('position instrument mismatch')
        raw_size = row.get('pos')
        if isinstance(raw_size, bool) or raw_size in ('', None):
            raise ValueError('position size missing or invalid')
        signed_size = float(raw_size)
        if not math.isfinite(signed_size):
            raise ValueError('position size non-finite')
        positions.append((row, signed_size))
    return positions


def get_position_size(creds: dict, inst_id: str) -> tuple:
    ok, data = _request(creds, "GET", "/api/v5/account/positions", params={"instId": inst_id})
    if not ok:
        return False, data
    try:
        return True, math.fsum(abs(size) for _, size in _instrument_position_rows(data, inst_id))
    except (TypeError, ValueError, OverflowError) as exc:
        return False, f'position parse failed: {exc}'


def matching_entry_position(creds: dict, inst_id: str, direction: str, order: dict) -> bool:
    """Match the open isolated position to this terminal order's last trade."""
    trade_id = order.get('tradeId')
    if not isinstance(trade_id, str) or not trade_id.isascii() or not trade_id.isdecimal() or not trade_id.strip('0'):
        return False
    ok, positions = _request(creds, 'GET', '/api/v5/account/positions', params={'instId': inst_id})
    if not ok or not isinstance(positions, list):
        return False
    try:
        filled = float(order['accFillSz'])
        active = []
        for row in positions:
            if row['instId'] != inst_id:
                return False
            size = float(row['pos'])
            if not math.isfinite(size):
                return False
            if size != 0:
                active.append((row, size))
        if len(active) != 1 or not math.isfinite(filled) or filled <= 0:
            return False
        row, size = active[0]
        side = row['posSide']
        if side == 'net':
            side = 'short' if size < 0 else 'long'
        return (side in ('long', 'short') and side.upper() == direction
                and row['mgnMode'] == 'isolated' and row['tradeId'] == trade_id
                and math.isclose(abs(size), filled, rel_tol=1e-9))
    except (TypeError, ValueError, KeyError, OverflowError):
        return False


def pending_entries_clear(creds: dict, *, inst_id: str | None = None) -> tuple:
    """Require a complete pending-order view for the requested scope."""
    params = {"limit": "100"}
    if inst_id is not None:
        params.update(instType="FUTURES", instId=inst_id)
    ok, orders = _request(
        creds, "GET", "/api/v5/trade/orders-pending",
        params=params,
    )
    if not ok:
        return False, orders
    if not isinstance(orders, list) or len(orders) >= 100:
        return False, "pending account orders response invalid or incomplete"
    for order in orders:
        if not isinstance(order, dict):
            return False, "pending account order response invalid"
        if inst_id is not None and (order.get("instId") != inst_id or order.get("instType") != "FUTURES"):
            return False, "pending instrument order response does not match the request"
        if inst_id is None and order.get("instType") == "SPOT":
            continue
        if str(order.get("reduceOnly")).lower() != "true":
            return False, "pending leveraged entry occupies unconfirmed account capacity"
    return True, None


def _account_currency_usd_prices(creds: dict) -> dict[str, float]:
    ok, data = _request(creds, "GET", "/api/v5/account/balance")
    if not ok or not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        return {}
    details = data[0].get("details")
    if not isinstance(details, list):
        return {}
    prices = {}
    for row in details:
        try:
            currency = row["ccy"]
            equity = float(row["eq"])
            equity_usd = float(row["eqUsd"])
            price = equity_usd / equity
            if (isinstance(currency, str) and currency and math.isfinite(equity)
                    and math.isfinite(price) and price > 0):
                prices[currency] = max(price, prices.get(currency, 0.0))
        except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError):
            continue
    return prices


def get_open_position_margin(creds: dict) -> tuple:
    """Return exchange-wide occupied derivative margin for this account.

    For every non-flat position use the largest available conservative margin
    estimate. A non-flat row without a usable estimate fails closed.
    """
    # An entry filling between these reads appears in at least one of them.
    clear, issue = pending_entries_clear(creds)
    if not clear:
        return False, issue
    ok, data = _request(creds, "GET", "/api/v5/account/positions")
    if not ok:
        return False, data
    try:
        if not isinstance(data, list):
            raise ValueError('positions response must be a list')
        total = 0.0
        instruments = []
        margin_by_inst = {}
        side_by_inst = {}
        account_fx = None
        short_count = unknown_side_count = 0
        for row in data:
            raw_pos = row.get('pos')
            if raw_pos in ('', None):
                raise ValueError('position size missing')
            position = float(raw_pos)
            if not math.isfinite(position):
                raise ValueError('position size non-finite')
            if position == 0:
                continue
            inst_id = str(row.get('instId') or '').strip()
            if not inst_id:
                raise ValueError('position instrument missing')
            side = row.get("posSide")
            if side == "net" and row.get("instType") in {"FUTURES", "SWAP", "OPTION"}:
                side = "short" if position < 0 else "long"
            short_count += side == "short"
            unknown_side_count += side not in {"short", "long"}
            side_by_inst[inst_id] = side if inst_id not in side_by_inst and side in {"long", "short"} else None
            estimates = []
            # OKX isolated margin is in ccy. Cross IMR and notionalUsd
            # already use USD. Use the same unit as totalEq for the cap.
            raw_margin = row.get('margin')
            if raw_margin not in ('', None):
                margin = abs(float(raw_margin))
                if not math.isfinite(margin):
                    raise ValueError(f'position margin invalid for {inst_id}')
                if margin > 0:
                    currency = row.get('ccy')
                    if not isinstance(currency, str) or not currency:
                        raise ValueError(f'position margin currency unavailable for {inst_id}')
                    price = 1.0 if currency == 'USD' else float(row.get('usdPx') or 0)
                    if not math.isfinite(price) or price <= 0:
                        if account_fx is None:
                            account_fx = _account_currency_usd_prices(creds)
                        price = account_fx.get(currency, 0.0)
                    margin_usd = margin * price
                    if not math.isfinite(margin_usd) or margin_usd <= 0:
                        raise ValueError(f'position margin USD conversion unavailable for {inst_id}')
                    estimates.append(margin_usd)
            raw_imr = row.get('imr')
            if raw_imr not in ('', None):
                imr = abs(float(raw_imr))
                if math.isfinite(imr) and imr > 0:
                    estimates.append(imr)
            raw_notional, raw_leverage = row.get('notionalUsd'), row.get('lever')
            if raw_notional not in ('', None) and raw_leverage not in ('', None):
                notional, leverage = abs(float(raw_notional)), abs(float(raw_leverage))
                if (math.isfinite(notional) and math.isfinite(leverage)
                        and notional > 0 and leverage > 0):
                    estimates.append(notional/leverage)
            if not estimates:
                raise ValueError(f'position margin unavailable for {inst_id}')
            estimate = max(estimates)
            total += estimate
            margin_by_inst[inst_id] = margin_by_inst.get(inst_id, 0.0) + estimate
            instruments.append(inst_id)
        if not math.isfinite(total):
            raise ValueError('total occupied margin non-finite')
        return True, {
            'margin_usd': total,
            'count': len(instruments),
            'short_count': short_count,
            'unknown_side_count': unknown_side_count,
            'inst_ids': tuple(sorted(set(instruments))),
            'margin_by_inst': margin_by_inst,
            'side_by_inst': side_by_inst,
        }
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        return False, f'position margin parse failed: {exc}'


def get_position_avg_px(creds: dict, inst_id: str) -> float | None:
    """Average entry price of one open position, or None if unverified."""
    ok, data = _request(creds, "GET", "/api/v5/account/positions", params={"instId": inst_id})
    if not ok:
        return None
    try:
        active = [row for row, size in _instrument_position_rows(data, inst_id) if size != 0]
        if len(active) != 1:
            return None
        raw_price = active[0].get('avgPx')
        if raw_price is None or isinstance(raw_price, bool):
            return None
        price = float(raw_price)
        return price if math.isfinite(price) and price > 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


# ── Orders ────────────────────────────────────────────────────────────────────

def place_market_entry(creds: dict, inst_id: str, direction: str, sz: float,
                       client_order_id: str = "", *,
                       deadline_ms: int | None = None) -> tuple:
    """Market entry, isolated margin, net (one-way) position mode.
    direction LONG→buy, SHORT→sell. Returns (ok, ordId | error)."""
    side = "buy" if str(direction).upper() == "LONG" else "sell"
    body = {
        "instId":  inst_id,
        "tdMode":  "isolated",
        "side":    side,
        "ordType": "market",
        "sz":      _fmt_sz(sz),
    }
    if client_order_id:
        body["clOrdId"] = str(client_order_id)
    ok, data = _request(creds, "POST", "/api/v5/trade/order",
                        body=body, deadline_ms=deadline_ms)
    if not ok:
        return False, data
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        order = data[0]
        order_id = order.get("ordId")
        if (isinstance(order_id, str) and order_id.strip()
                and (not client_order_id or order.get("clOrdId") == str(client_order_id))):
            return True, order_id
    # OKX may have accepted the order. Reconcile by the durable client ID and
    # exchange position before treating this as a fill or a rejection.
    return False, "request failed: unverified OKX market entry acknowledgement"


def get_order_by_client_id(creds: dict, inst_id: str,
                           client_order_id: str, *, timeout: int | None = None) -> tuple:
    """Retrieve a recent order by its client ID."""
    request_options = {} if timeout is None else {"timeout": timeout}
    ok, data = _request(
        creds, "GET", "/api/v5/trade/order",
        params={"instId": inst_id, "clOrdId": client_order_id},
        **request_options,
    )
    if not ok:
        return False, data
    try:
        if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
            raise ValueError("expected one order")
        row = data[0]
        if not row.get("ordId"):
            raise ValueError("missing ordId")
        if str(row.get("clOrdId") or "") != str(client_order_id):
            raise ValueError("client order id mismatch")
        return True, row
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        return False, f"order lookup parse failed: {exc}"



def get_order_by_exchange_id(creds: dict, inst_id: str, order_id: str, *, timeout: int = 2) -> tuple:
    ok, data = _request(creds, "GET", "/api/v5/trade/order",
                        params={"instId": inst_id, "ordId": order_id}, timeout=timeout)
    if not ok:
        return False, data
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        return False, "expected one exchange order"
    if data[0].get("instId") != inst_id or data[0].get("ordId") != order_id:
        return False, "exchange order identity mismatch"
    return True, data[0]


def get_entry_order_for_release(creds: dict, inst_id: str, client_order_id: str,
                                submitted_at: float | None, *, now: float) -> tuple:
    """Look up a submitted entry, including recent OKX history after a 51603."""
    ok, order = get_order_by_client_id(creds, inst_id, client_order_id)
    if ok:
        if order.get("instId") != inst_id:
            return False, "entry order instrument does not match the request"
        return True, order
    if not re.search(r"\((?:sCode|code) 51603(?:,|\))", str(order)):
        return False, order
    age = now - submitted_at if submitted_at else math.inf
    if not 0 <= age < 89 * 86400:
        return False, order
    # Bound cTime to the submission and allow for clock skew and lookup delay.
    begin = int((submitted_at - 60) * 1000)
    end = int(min(now, submitted_at + 180) * 1000)
    path = "/api/v5/trade/orders-history"
    if age + 60 >= 7 * 86400:
        path += "-archive"
    ok, orders = _request(creds, "GET", path, params={
        "instType": "FUTURES", "instId": inst_id, "ordType": "market",
        "begin": str(begin), "end": str(end), "limit": "100",
    })
    if not ok:
        return False, orders
    if (not isinstance(orders, list) or len(orders) >= 100
            or any(not isinstance(row, dict) for row in orders)):
        return False, "entry order history response invalid or incomplete"
    matches = [row for row in orders if row.get("clOrdId") == client_order_id]
    if len(matches) != 1:
        return False, "entry order history has no unique match"
    row = matches[0]
    timestamp = str(row.get("cTime") or "")
    if (row.get("instId") != inst_id or row.get("instType") != "FUTURES"
            or row.get("ordType") != "market" or row.get("tdMode") != "isolated"
            or not row.get("ordId") or not timestamp.isascii() or not timestamp.isdecimal()
            or len(timestamp) > 16 or not begin <= int(timestamp) <= end):
        return False, "entry order history does not match the submitted entry"
    return True, row


def is_ambiguous_request_error(error) -> bool:
    """Whether an order can have reached OKX despite the error."""
    message = str(error or "").lower()
    return (message.startswith("request failed:")
            or "(code 50004)" in message or "(code 50004," in message
            or "(scode 50004)" in message)


def place_protection_oco(creds: dict, inst_id: str, direction: str,
                         sl_px: float, tp_px: float) -> tuple:
    """Reduce-only OCO covering the WHOLE position (closeFraction=1):
    SL at engine's stop, TP at tp2 — both market on trigger. The engine
    amends the SL trigger as the post-TP1 trail moves. Returns (ok, algoId|err)."""
    close_side = "sell" if str(direction).upper() == "LONG" else "buy"
    ok, data = _request(creds, "POST", "/api/v5/trade/order-algo", body={
        "instId":        inst_id,
        "tdMode":        "isolated",
        "side":          close_side,
        "ordType":       "oco",
        "reduceOnly":    "true",
        "closeFraction": "1",
        "slTriggerPx":     _fmt_px(sl_px),
        # Pin WHICH price triggers the stop. Left unset until 2026-08-29, so it
        # was whatever OKX happened to default to — an unchosen parameter on a
        # real-money path. "last" is the instrument's own traded price, which is
        # exactly what the candles the backtest runs on are built from, so live
        # and model now agree by construction.
        #
        # This may also be part of an open puzzle: the live stop rate runs far
        # above the modelled one even after modelling touch-triggered stops. A
        # mark-price trigger would explain the excess — mark is derived from the
        # index, so it can reach a level the perp itself never traded, firing a
        # stop that leaves no trace in the candles. Pinning "last" removes that
        # possibility. If the rate stays high, the cause is elsewhere.
        "slTriggerPxType": "last",
        "slOrdPx":         "-1",     # market on trigger
        "tpTriggerPx":     _fmt_px(tp_px),
        "tpTriggerPxType": "last",
        "tpOrdPx":         "-1",
    })
    return _algo_placement_result(ok, data)


def _algo_placement_result(ok: bool, data) -> tuple:
    if not ok:
        return False, data
    if (not isinstance(data, list) or len(data) != 1
            or not isinstance(data[0], dict)
            or str(data[0].get("sCode")) != "0"):
        return False, "unconfirmed algo order acknowledgement"
    algo_id = data[0].get("algoId")
    if not isinstance(algo_id, str) or not algo_id.strip():
        return False, "algo order acknowledgement missing algoId"
    return True, algo_id


def place_tp1_partial(creds: dict, inst_id: str, direction: str,
                      tp1_px: float, sz: float) -> tuple:
    """Standalone reduce-only conditional TP order for a FIXED size (the
    user's chosen % of the position) — placed at trade-open alongside the
    main OCO, so the exchange itself fires the partial close the instant
    TP1 triggers (no bot round-trip latency for this piece). Independent of
    the OCO's SL/TP2 legs. Returns (ok, algoId|err)."""
    close_side = "sell" if str(direction).upper() == "LONG" else "buy"
    ok, data = _request(creds, "POST", "/api/v5/trade/order-algo", body={
        "instId":      inst_id,
        "tdMode":      "isolated",
        "side":        close_side,
        "ordType":     "conditional",
        "reduceOnly":  "true",
        "sz":          _fmt_sz(sz),
        "tpTriggerPx": _fmt_px(tp1_px),
        "tpTriggerPxType": "last",
        "tpOrdPx":     "-1",
    })
    return _algo_placement_result(ok, data)


def get_live_protection_sl(creds: dict, inst_id: str, algo_id: str) -> tuple:
    """Read the active stop trigger for the exact protective algo."""
    ok, data = _request(creds, "GET", "/api/v5/trade/order-algo",
                        params={"algoId": algo_id})
    if not ok:
        return False, data
    try:
        row, = data
        if (row["algoId"] != algo_id or row["instId"] != inst_id
                or row["state"] != "live"):
            raise ValueError("protection identity or state mismatch")
        price = float(row["slTriggerPx"])
        if not math.isfinite(price) or price <= 0:
            raise ValueError("invalid SL trigger price")
        return True, price
    except (TypeError, ValueError, KeyError):
        return False, "unconfirmed protective algo stop"


def amend_protection_sl(creds: dict, inst_id: str, algo_id: str, new_sl_px: float) -> tuple:
    """Move the OCO's SL trigger (trailing after TP1)."""
    ok, data = _request(creds, "POST", "/api/v5/trade/amend-algos", body={
        "instId":         inst_id,
        "algoId":         algo_id,
        "newSlTriggerPx": _fmt_px(new_sl_px),
        "newSlOrdPx":     "-1",
    })
    if not ok:
        return False, data
    if (not isinstance(data, list) or len(data) != 1
            or not isinstance(data[0], dict)
            or data[0].get("algoId") != algo_id
            or str(data[0].get("sCode")) != "0"):
        return False, "unconfirmed stop amendment"
    return True, data


def cancel_protection(creds: dict, inst_id: str, algo_id: str) -> tuple:
    ok, data = _request(creds, "POST", "/api/v5/trade/cancel-algos",
                        body=[{"instId": inst_id, "algoId": algo_id}])
    accepted, order = _algo_placement_result(ok, data)
    if accepted and order == algo_id:
        return True, data

    # A triggered or already cancelled algo may reject the cancel request.
    # Confirm its exact state rather than matching error-message substrings.
    found, details = _request(creds, "GET", "/api/v5/trade/order-algo",
                              params={"algoId": algo_id})
    if (found and isinstance(details, list) and len(details) == 1
            and isinstance(details[0], dict)):
        row = details[0]
        if (row.get("algoId") == algo_id and row.get("instId") == inst_id
                and row.get("state") in {"effective", "canceled", "order_failed"}):
            return True, row["state"]
    return False, "algo cancellation unconfirmed" if ok else data


def get_protection_order_ids(creds: dict, inst_id: str, algo_id: str, *,
                             ord_type: str = 'oco', timeout: int | None = None) -> tuple[str, ...] | None:
    """Look up regular orders created by a specific TP/SL or OCO."""
    if ord_type not in ('oco','conditional'):
        return None
    opts = {} if timeout is None else {"timeout": timeout}
    ok, rows = _request(creds, "GET", "/api/v5/trade/orders-algo-history",
                        params={"instId": inst_id, "algoId": algo_id,
                                "ordType": ord_type}, **opts)
    if not ok or not isinstance(rows, list) or len(rows) != 1:
        return None
    row = rows[0]
    if (not isinstance(row, dict) or row.get("instId") != inst_id
            or row.get("algoId") != algo_id):
        return None
    order_ids = row.get("ordIdList")
    if not isinstance(order_ids, list) or any(
            not isinstance(order_id, str) or not order_id.isdecimal()
            for order_id in order_ids):
        return None
    return tuple(dict.fromkeys(order_ids))


def get_last_fill_px(creds: dict, inst_id: str, *, since_ts=None,
                     side: str = None, order_ids: tuple[str, ...] | None = None,
                     expected_size: float | None = None) -> float | None:
    """VWAP for the latest matching order or all explicitly selected orders."""
    breakdown = get_fill_breakdown(
        creds, inst_id, since_ts=since_ts, side=side, order_ids=order_ids,
        expected_size=expected_size)
    return breakdown["average_price"] if breakdown else None


def get_fill_breakdown(creds: dict, inst_id: str, *, since_ts=None,
                       side: str | None = None, order_ids: tuple[str, ...] | None = None,
                       expected_size: float | None = None,
                       require_every_order: bool = True) -> dict | None:
    """Return one verified fill page's VWAP and executed volume by order."""
    requested = set(order_ids) if order_ids is not None else None
    if requested is not None and (not requested or expected_size is None):
        return None
    ok, data = _request(creds, "GET", "/api/v5/trade/fills",
                        params={"instId": inst_id, "limit": "100"})
    if not ok or not isinstance(data, list) or not 0 < len(data) < 100:
        return None
    try:
        rows = []
        seen_trades = set()
        for fill in data:
            if not isinstance(fill, dict):
                return None
            if fill.get("instId") != inst_id or (side and fill.get("side") != side):
                continue
            order_id = fill.get("ordId")
            if requested is not None and order_id not in requested:
                continue
            stamp = int(fill.get("ts") or 0)
            if since_ts is not None and stamp < float(since_ts) * 1000:
                continue
            price, size = float(fill.get("fillPx") or 0), float(fill.get("fillSz") or 0)
            if not order_id or not all(math.isfinite(x) and x > 0 for x in (price, size)):
                return None
            trade_id = fill.get("tradeId")
            if trade_id:
                identity = str(order_id), str(trade_id)
                if identity in seen_trades:
                    return None
                seen_trades.add(identity)
            rows.append((stamp, str(order_id), price, size))
        if not rows:
            return None
        if requested is None:
            order = max(rows, key=lambda row: row[0])[1]
            rows = [row for row in rows if row[1] == order]
        elif require_every_order and {row[1] for row in rows} != requested:
            return None
        size = math.fsum(row[3] for row in rows)
        if expected_size is not None and not math.isclose(size, expected_size, rel_tol=1e-9):
            return None
        sizes_by_order = {}
        for _, order_id, _, filled_size in rows:
            sizes_by_order.setdefault(order_id, []).append(filled_size)
        return {
            "average_price": math.fsum(row[2] * row[3] for row in rows) / size,
            "size_by_order": {order_id: math.fsum(fills) for order_id, fills in sizes_by_order.items()},
        }
    except (TypeError, ValueError, OverflowError):
        return None


def close_position_market(creds: dict, inst_id: str, *, client_order_id: str | None = None) -> tuple:
    """Keep protection until the exchange confirms the position is flat.

    An accepted close request is not a fill. Errors containing 'position' must
    never be interpreted as success without reading the actual position.
    """
    body = {"instId": inst_id, "mgnMode": "isolated"}
    if client_order_id:
        body["clOrdId"] = client_order_id
    ok, data = _request(creds, "POST", "/api/v5/trade/close-position", body=body)
    read_ok, size = get_position_size(creds, inst_id)
    if read_ok and size == 0:
        # A transient empty positions response must not retire local tracking
        # and cancel the protective orders of a position that is still open.
        # Match the ordinary exchange-close reconciler's two-read contract.
        read_ok, size = get_position_size(creds, inst_id)
        if read_ok and size == 0:
            return True, data if ok else "confirmed flat"
    return False, data if not ok else f"close pending: position confirmation {size}"


def _fmt_sz(sz: float) -> str:
    """Contracts as clean string: 3.0 → '3', 0.5 → '0.5'."""
    s = f"{sz:.8f}".rstrip("0").rstrip(".")
    return s or "0"
def fmt_px_display(px: float, tick: float = 0) -> str:
    """Price for a human to read, not for the API.

    _fmt_px is exact by design — it must not drop a digit the exchange needs.
    That makes it wrong for a message: an averaged fill on PEPE renders as
    0.0000026552307693, while the tick-rounded stop next to it renders as
    2.775e-06 (plain str), so the same DM showed one price in 17 digits and
    another in scientific notation. Round to the instrument's own tick — the
    finest distinction the market actually makes — then force fixed point.
    """
    try:
        v = round_to_tick(float(px), tick) if tick else float(px)
        return format(Decimal(repr(float(v))).normalize(), "f")
    except Exception:
        return _fmt_px(px)


def _fmt_px(px: float) -> str:
    """Price as a plain decimal string OKX will accept.

    Python renders any float below 1e-4 in scientific notation, and `str()` was
    being sent straight to the API — a stop at 2.82e-06 went out as "2.82e-06"
    and OKX answered 51000 (parameter slTriggerPx error). Hit live on the
    crypto bot 2026-08-01 (PEPE); ported here because the module is shared and
    a cheap enough instrument would trip it the same way.

    repr() keeps full float precision, Decimal parses its exponent form, and
    format(..., 'f') forces fixed point at any magnitude. Callers tick-round
    first (round_to_tick), so no precision is invented here.
    """
    try:
        return format(Decimal(repr(float(px))).normalize(), "f")
    except Exception:
        return str(px)


def calc_contracts(margin_usd: float, leverage: float, price: float, spec: dict) -> float:
    """margin*leverage → notional → contracts, floored to lotSz. 0 if below minSz."""
    if price <= 0 or not spec:
        return 0.0
    notional = Decimal(str(margin_usd)) * Decimal(str(leverage))
    lot = Decimal(str(spec["lotSz"] or 1.0))
    lot_value = Decimal(str(spec["ctVal"])) * Decimal(str(price)) * lot
    size = (notional // lot_value) * lot
    if size < Decimal(str(spec["minSz"])):
        return 0.0
    return float(size)


def get_order_book(inst_id: str, *, timeout: float = 5) -> dict | None:
    """Uncached executable depth; sizes for X-Perp are in contracts."""
    try:
        response = requests.get(_base_url() + "/api/v5/market/books",
                                params={"instId": inst_id, "sz": "50"}, timeout=timeout)
        response.raise_for_status()
        body = response.json()
        if body.get("code") != "0" or not body.get("data"):
            return None
        return body["data"][0]
    except Exception as exc:
        _log.warning("order book unavailable %s: %s", inst_id, exc)
        return None


def calc_partial_close(position_sz: float, close_pct: float, spec: dict) -> dict:
    """Plan a fixed-size partial close without overstating what OKX can place.

    X-Perp partial TP orders use a concrete contract quantity.  Percentages
    smaller than one contract lot are therefore not valid orders.  Decimal is
    used here because binary float flooring can turn an exact lot (for example
    0.1) into zero or one lot too few.

    The returned ``size`` is zero when the requested percentage is below the
    instrument minimum.  Callers must keep the full position under the normal
    runner protection in that case rather than silently rounding the client's
    percentage upward.
    """
    empty = {
        "size": 0.0,
        "actual_pct": 0.0,
        "minimum_size": 0.0,
        "minimum_pct": 0.0,
    }
    try:
        position = Decimal(str(position_sz))
        requested_pct = Decimal(str(close_pct))
        lot = Decimal(str((spec or {}).get("lotSz") or 1))
        minimum = Decimal(str((spec or {}).get("minSz") or lot))
    except (ValueError, TypeError, ArithmeticError):
        return empty
    if any(not value.is_finite() or value <= 0
           for value in (position, requested_pct, lot, minimum)):
        return empty

    minimum = max(lot, minimum)
    minimum_pct = minimum / position * Decimal("100")
    if requested_pct >= 100:
        size = position
    else:
        requested_size = position * requested_pct / Decimal("100")
        size = (requested_size // lot) * lot
    if size < minimum:
        size = Decimal("0")
    actual_pct = size / position * Decimal("100") if size > 0 else Decimal("0")
    return {
        "size": float(size),
        "actual_pct": float(actual_pct),
        "minimum_size": float(minimum),
        "minimum_pct": float(minimum_pct),
    }
