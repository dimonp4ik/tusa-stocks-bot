"""Stocks signal bot driven by frozen X-Perp routes.

The default shadow deployment scans the audited 44-instrument native X-Perp
universe around the clock and publishes deterministic market-entry paper
signals. No model decides whether a setup is accepted.  A live deployment can
mirror an eligible signal for an opted-in user after the forward-health gate.
"""

import json
import hashlib
import hmac
import logging
import math
import os
import time
import threading
from datetime import datetime, timezone

from flask import Flask, request as flask_request
from src import telegram_webhook_reply
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.events import (EVENT_JOB_MISSED, EVENT_JOB_MAX_INSTANCES,
                                EVENT_JOB_ERROR)

import requests as _requests

from config import (
    SCAN_INTERVAL_MINUTES, VENUE_MAX_SIGNALS_PER_SCAN, VENUE_LOSS_PAUSE_STREAK,
    TELEGRAM_TOKEN, SIGNAL_COOLDOWN_HOURS,
    SIGNAL_EXPIRY_HOURS, SIGNAL_EXPIRY_MAX_DAYS,
    TRAIL_RUNNER_ENABLED, TRAIL_ATR_MULT, STOP_CLOSE_CONFIRM, MAX_SAME_DIRECTION_POSITIONS,
    STOP_EXCHANGE_BACKSTOP_R, MTF_MIN_SCORE, TP1_R_MULT, TP1_CLOSE_FRAC, EXIT_PROFILE,
    POST_TP1_STRONG_TRAIL_ATR_MULT, POST_TP1_WEAK_TRAIL_ATR_MULT,
    POST_TP1_STRONG_CLOSE_PROGRESS, POST_TP1_STRONG_WICK_PROGRESS,
    POST_TP1_WEAK_CLOSE_PROGRESS, STOCK_VENUE_FILTER_MODE, STOCK_VENUE_FILTER_PROFILE,
    DEPLOYMENT_MODE, NATIVE_XPERP_SHADOW_ENABLED,
    NATIVE_XPERP_LOSS_PAUSE_STREAK, NATIVE_XPERP_DAILY_LOSS_R_CAP,
    NATIVE_XPERP_ROLLING_HOUR_CAP,
    NATIVE_XPERP_ROLLING_DIRECTION_HOUR_CAP,
    AUTOTRADE_ENABLED, AUTOTRADE_LEVERAGE,
    AUTOTRADE_MAX_ACCOUNT_MARGIN_FRACTION,
    AUTOTRADE_ACCOUNT_WRITER_COUNT,
    AUTOTRADE_MAX_ACCOUNT_POSITIONS,
    STOCK_LIVE_FORWARD_WINDOW, STOCK_LIVE_FORWARD_MIN_TOTAL_R,
)
from src.binance_client import (
    get_klines, get_current_price, get_xperp_instruments, get_xperp_price, get_klines_xperp,
)
from src.stock_venue_router import AUDITED_SYMBOLS, stock_venue_setups
from src.stock_5m_shadow_router import (
    AUDITED_SYMBOLS as STOCK_5M_SHADOW_SYMBOLS,
    shadow_setup as stock_five_minute_shadow_setup,
)
from src.stock_xperp_native_shadow import (
    AUDITED_SYMBOLS as NATIVE_XPERP_SYMBOLS,
    HOLD_BARS as NATIVE_XPERP_HOLD_BARS,
    MAX_SIGNAL_AGE_SECONDS as NATIVE_XPERP_MAX_SIGNAL_AGE_SECONDS,
    REQUIRED_HISTORY_BARS as NATIVE_XPERP_REQUIRED_HISTORY_BARS,
    SHORT_MIN_BASKET_TREND as NATIVE_XPERP_SHORT_MIN_BASKET_TREND,
    PREMARKET_REGIME_MAX_BASKET_TREND_64,
    PREMARKET_REGIME_MAX_LIQUID_UNIVERSE_RATIO,
    STOP_FRACTION as NATIVE_STOCK_STOP_FRACTION,
    backing_level_allows_entry, native_shadow_setups,
    new_york_calendar_day,
)
from src.earnings_calendar import earnings_calendar_status, is_earnings_blackout, prefetch_earnings_calendar
from src import samsung_earnings_calendar
from src.stock_active_peers import exit_range_evidence, active_peer_evidence, active_peer_hour_moves, long_breadth_evidence
from src.telegram_notifier import (
    send_signal, send_status, send_signal_update, send_morning_digest, send_weekly_digest,
    send_daily_prayer, send_commandments, send_evening_prayer, send_evening_ritual,
    _disp_sym, _format_price,
)
from src.news_agent import get_daily_digest, get_day_events, generate_weekly_commentary
from config import EXTENDED_SESSION_WINDOWS
from src.market_hours import session_hours_between
from src.r_model import blended_r
from src.result_summary import format_filter_result, format_results_message
from src.backtest_integrity import simulate_exit
from src.db import (
    init_db, get_open_signals, update_signal_status, get_stats, set_sl_xperp_only,
    get_sl_wick_stats, get_active_symbol_blocks, unblock_symbol, set_symbol_block,
    get_symbols_performance, upsert_user, get_user_by_id, get_all_users, get_users_count,
    add_dynamic_admin, remove_dynamic_admin, get_dynamic_admins, is_dynamic_admin,
    get_dynamic_role, delete_signal, get_signals_count, get_signals_page,
    get_distinct_signal_symbols, get_bot_state, set_bot_state,
    log_setup_candidate_once, mark_setup_sent, get_setups_by_date, mark_setup_blocked,
    get_cap_impact_stats, get_skew_response_stats, get_all_setups_since,
    get_all_signals_since, get_setup_accuracy, link_setup_to_signal,
    resolve_sent_setups_from_signals, backfill_setup_signal_links, get_weekly_stats,
    get_unresolved_venue_setups, mark_setup_resolved,
    get_unresolved_shadow_exit_variants, mark_shadow_exit_variant_resolved,
    at_add_allowed, at_remove, at_get, at_all_allowed, at_set_keys, at_set_mode,
    at_set_active, at_set_balance, at_set_tp1_close_pct,
    get_today_sl_streak, get_today_loss_streak,
    get_recent_signals,
    get_route_daily_risk, get_signal_by_id,
    get_route_live_readiness,
    record_setup_decision_book, get_book_factor_stats,
)
from src import autotrader
from src.keystore import keystore_ready, encrypt_secret
from src import okx_trader as _okx_trade
from src.execution_guard import MAX_ENTRY_SPREAD, order_book_snapshot
from config import ADMIN_IDS, AUTOTRADE_CONTACT

# ── Admin helpers ─────────────────────────────────────────────────────────────

def _is_admin(user_id: int) -> bool:
    """True for config super-admins OR dynamically added DB admins."""
    return user_id in ADMIN_IDS or is_dynamic_admin(user_id)


def _is_super_admin(user_id: int) -> bool:
    """True only for hardcoded config admins (can manage other admins)."""
    return user_id in ADMIN_IDS


def _admin_role(user_id: int) -> str:
    """'super' | 'admin' | 'moderator' | 'none' — used to gate admin-panel actions."""
    if user_id in ADMIN_IDS:
        return "super"
    return get_dynamic_role(user_id) or "none"


# Moderators get monitoring + reversible actions + the autotrade allow-list —
# NOT strategy/filter params, Claude budget, signal deletion, or admin management.
_MODERATOR_ALLOWED_EXACT = {
    "adm_sec_trading", "adm_sec_settings", "adm_sec_analytics", "adm_sec_people",
    "adm_stats", "adm_open", "adm_setups", "adm_setups_today", "adm_setups_date",
    "adm_manblock", "adm_mb_input",
    "adm_top", "adm_worst", "adm_ai_acc",
    "adm_users", "adm_users_p0", "adm_users_search",
    "adm_autotrade", "adm_at_add",
    "adm_back", "adm_open_new",
}
_MODERATOR_ALLOWED_PREFIX = (
    "adm_setups_pg_", "adm_mb_block_", "adm_mb_unblock_",
    "adm_top_d", "adm_worst_d",
    "adm_users_p", "adm_users_q_",
    "adm_at_rm_",
)


def _stock_forward_health() -> dict:
    """Fresh production-route evidence used by both UI and order creation."""
    try:
        return get_route_live_readiness(
            "stock_xperp_native_shadow",
            STOCK_LIVE_FORWARD_WINDOW,
            STOCK_LIVE_FORWARD_MIN_TOTAL_R,
        )
    except Exception as exc:
        log.warning("Stock forward-health read failed: %s", exc)
        return {
            "ready": False, "resolved": 0,
            "window": STOCK_LIVE_FORWARD_WINDOW,
            "total_r": 0.0, "win_rate": 0.0,
        }


def _execution_state_text() -> str:
    if DEPLOYMENT_MODE != "live" or not AUTOTRADE_ENABLED:
        return "PAPER: биржевые ордера выключены"
    health = _stock_forward_health()
    breakdown = (
        f" · W/L/BE до затрат {health['wins']}/{health['losses']}/{health['flat']}"
        if "wins" in health else ""
    )
    net_r = health.get("total_net_r")
    summary = (f"{net_r:+.2f}R после расчётных затрат" if net_r is not None
               else f"{health['total_r']:+.2f}R до затрат")
    if health["ready"]:
        forward = f"PAPER {summary} · {health['resolved']} исходов{breakdown}"
        if NATIVE_XPERP_SHADOW_ENABLED:
            now = time.time()
            try:
                pauses = []
                if _native_xperp_daily_loss_pause():
                    next_day = (int(now // 86400) + 1) * 86400
                    reset = datetime.fromtimestamp(next_day, timezone.utc).strftime("%d.%m %H:%M UTC")
                    pauses.append(f"дневной лимит убытков стратегии до пересчёта {reset}")
                if _native_xperp_premarket_regime_pause(now):
                    pauses.append("тонкий рынок до 00:00 по Нью-Йорку")
            except Exception as exc:
                log.warning("Stock entry-pause status unavailable: %s", type(exc).__name__)
                return f"Статус новых входов временно неизвестен · {forward}"
            if pauses:
                return f"ПАУЗА НОВЫХ ВХОДОВ: {' · '.join(pauses)} · {forward}"
        return f"LIVE: реальные ордера доступны подключённым пользователям · {forward}"
    evidence = ""
    missing_outcomes = health.get('missing_outcomes', 0)
    missing_geometry = health.get('missing_geometry', 0)
    if missing_outcomes or missing_geometry:
        confirmed = health['resolved'] - missing_geometry
        priced = [net for trades in health.get('by_direction', {}).values() for _, net in trades]
        measured_result = (
            f" · {math.fsum(priced):+.2f}R после затрат по {len(priced)} оценённым сделкам"
            if priced else ""
        )
        return ("ЗАЩИТНАЯ ПАУЗА: сигналы считаются в PAPER, реальные входы "
                f"не открываются · корректные данные у {confirmed} из {health['window']} исходов"
                f" · неподтверждённых исходов {missing_outcomes}, "
                f"некорректных уровней входа/стопа {missing_geometry}{measured_result}")
    if health['total_r'] > STOCK_LIVE_FORWARD_MIN_TOTAL_R and health.get('total_price_return', 1.) <= 1e-12:
        evidence = " · положительные R не подтверждены ценовым результатом модели"
    elif net_r is not None and health["resolved"] >= health["window"] and (
        net_r <= STOCK_LIVE_FORWARD_MIN_TOTAL_R + 1e-10
        or health.get("total_net_price_return", 1.) <= 1e-12
    ):
        evidence = " · результат после затрат ниже порога допуска"
    return ("ЗАЩИТНАЯ ПАУЗА: сигналы считаются в PAPER, реальные входы "
            f"не открываются · PAPER {summary} · "
            f"{health['resolved']} из {health['window']} требуемых исходов{breakdown}{evidence}")


def _stock_filter_results() -> str:
    health = _stock_forward_health()
    groups = health.get("by_direction")
    if groups is None:
        return "Статистика по фильтрам временно недоступна."
    live = DEPLOYMENT_MODE == "live" and AUTOTRADE_ENABLED and health["ready"]
    mode = "допущен в LIVE" if live else "PAPER"
    priced = sum(len(trades) for trades in groups.values())
    return "\n".join([
        f"Разворот X-Perp · оценено {priced}/{health['observed']} последних закрытий"
        " · модель после затрат",
        format_filter_result("Разворот вверх", mode, groups["LONG"]),
        format_filter_result("Разворот вниз", mode, groups["SHORT"]),
    ])


def _moderator_may(data: str) -> bool:
    return data in _MODERATOR_ALLOWED_EXACT or data.startswith(_MODERATOR_ALLOWED_PREFIX)


# State: super-admin is typing a new admin's Telegram ID.
_pending_add_admin: dict = {}
# State: admin is typing a symbol name to manually block.
_pending_block_chat: dict = {}
# State: admin is typing a user search query.
_pending_users_search: dict = {}
# State: admin is typing a date to view setup history.
_pending_setups_date: dict = {}
_pending_report_date: dict = {}
# State: admin is typing a user ID to allow autotrading.
_pending_add_autotrade: dict = {}
# State: user is inside the autotrade onboarding dialog.
# chat_id → {"step": str, "data": {...}}  (steps: api_key → api_secret →
# passphrase → size_percent; resize_percent reuses the size step)
_at_onboarding: dict = {}
# State: which admin sub-section each chat is currently in, so detail-view
# "« Назад" returns to that section menu instead of the top-level panel.
_admin_section: dict = {}
_photo_panel_messages: set = set()


def _sec_back_cb(chat_id) -> str:
    """Callback for a detail-view back button: the chat's current section,
    or the top-level panel if no section is tracked."""
    return _admin_section.get(chat_id, "adm_back")


def _parse_date_to_ts(date_str: str):
    """DD.MM / DD.MM.YYYY / YYYY-MM-DD -> epoch at Riga midnight. None if unparseable."""
    from datetime import datetime as _dt
    s = (date_str or "").strip()
    for fmt in ("%d.%m.%Y", "%d.%m", "%Y-%m-%d"):
        try:
            p = _dt.strptime(s, fmt)
            if fmt == "%d.%m":
                p = p.replace(year=_dt.now().year)
            return p.replace(tzinfo=_riga_tz()).timestamp()
        except ValueError:
            continue
    return None


def _build_and_send_report(chat_id: int, message_id, since_ts: float,
                           window_label: str) -> None:
    """Full report over an explicit window, as a text file + raw CSV dumps.

    The window is caller-chosen on purpose: filter settings change, and a fixed
    look-back silently mixes results produced by different configs, which makes
    every rate in here meaningless.
    """
    try:
        rz = _riga_tz()
        now = time.time()
        since7 = now - 7 * 86400
        L = []
        A = L.append
        A("# ПОЛНЫЙ ОТЧЁТ БОТА (АКЦИИ)")
        A(f"Сформирован: {datetime.now(rz).strftime('%Y-%m-%d %H:%M')} Riga")
        A(f"ОКНО ДАННЫХ: {window_label}")
        if since_ts > 0:
            A(f"  с {datetime.fromtimestamp(since_ts, rz).strftime('%Y-%m-%d %H:%M')} по сейчас")
            A(f"  длительность: {(now - since_ts) / 86400:.1f} дней")
        else:
            A("  всё, что есть в базе")
        A("")
        from src.db import at_short_exposure_audit
        exposure = at_short_exposure_audit(since_ts)
        A("## ШОРТЫ НА ОБЩЕМ СЧЁТЕ OKX")
        A(f"  Попыток отправки: {exposure['attempts']}, "
          f"со снимком позиций: {exposure['observed']}")
        A(f"  Уже открыто два шорта или больше: {exposure['at_or_above_two']}")
        A(f"  Есть позиции с неизвестным направлением: {exposure['with_unknown_side']}")
        A("")
        A("## ЗАЯВКИ БЕЗ ПОДТВЕРЖДЁННОГО ИСХОДА")
        A(f"  Ожидают сверки сейчас, за всё время: {exposure['unresolved_attempts']}")
        if exposure["oldest_unresolved_at"] is not None:
            age_minutes = max(0, (now - exposure["oldest_unresolved_at"]) / 60)
            A(f"  Возраст самой старой попытки: {age_minutes:.0f} мин")
        A("")
        A("## МЕТОДИКА РАСЧЁТА")
        A("  доля прибыльных = закрытые сделки с realized_r > 0 / все закрытые")
        A("  открытые сделки не входят ни в результат, ни в долю прибыльных")
        A("  unit R не использует старые внутренние size_mult: размер задаёт клиент")
        A("  доходность сделки = маржа% × плечо × unit_R × |вход-стоп| / вход")
        A("  доходность окна и max DD считаются последовательным реинвестированием")
        A("")

        A(f"## СТАКАН В МОМЕНТ РЕШЕНИЯ ({window_label})")
        try:
            _books = get_book_factor_stats(since_ts)
            _total = int(_books.get("total") or 0)
            _sampled = int(_books.get("sampled") or 0)
            _coverage = 100 * _sampled / _total if _total else 0.0
            A(f"  покрытие: {_sampled}/{_total} ({_coverage:.1f}%); "
              f"типы {json.dumps(_books.get('kinds') or {}, ensure_ascii=False, sort_keys=True)}")
            for _key, _title in (("positive", "прибыльные"),
                                 ("negative", "убыточные"),
                                 ("flat", "нулевые")):
                _b = _books.get(_key) or {}
                if not _b.get("n"):
                    A(f"  {_title}: данных пока нет")
                    continue
                A(f"  {_title}: n={_b['n']} · медиана спреда "
                  f"{_b['median_spread_bps']:.2f} бп · глубина "
                  f"${_b['median_depth_usd']:,.0f} · дисбаланс по направлению "
                  f"{_b['median_directional_imbalance']:+.3f} · "
                  f"средний итог {_b['mean_net_r']:+.3f}R")
            if int((_books.get("resolved") or {}).get("n") or 0) < 30:
                A("  выборка меньше 30 исходов: это диагностика, торговый фильтр ещё не разрешён")
        except Exception as _book_exc:
            A(f"  ошибка расчёта: {_book_exc}")
        A("")

        # Same-named windows print the same block twice: when the report's own
        # window IS the 7-day one, since_ts and since7 differ by a hair and the
        # condition below still adds it. Dedupe on the label the reader sees.
        _wins = [(window_label, since_ts)]
        if since_ts < since7:
            _wins.append(("последние 7 дней", since7))
        _seen = set()
        _wins = [w for w in _wins if not (w[0] in _seen or _seen.add(w[0]))]
        for label, cut in _wins:
            s = get_stats(since_ts=cut) if cut > 0 else get_stats(since_ts=0.0)
            A(f"## ЖИВЫЕ РЕЗУЛЬТАТЫ — {label}")
            A(f"  сигналов: {s['total']}  закрыто: {s['closed']}  "
              f"открыто: {s['open']}+{s['tp1_partial_open']}")
            A(f"  исходы закрытых: прибыль {s.get('wins', 0)}  "
              f"убыток {s.get('losses', 0)}  ноль {s.get('flat', 0)}")
            A(f"  доля прибыльных: {s['win_rate']}% от {s['closed']} закрытых")
            A(f"  TP1: {s['tp1_hit']} ({s['tp1_rate']}%)  TP2: {s['tp2_hit']}  "
              f"SL: {s['sl_hit']}  истекло: {s['expired']}")
            A(f"  единый размер клиента: {s.get('unit_total_r', 0):+.3f}R  "
              f"({s.get('unit_r_per_trade', 0):+.3f}R/закрытую)")
            A(f"  модель депозита: {s.get('account_return_pct', 0):+.3f}%  "
              f"max DD {s.get('account_max_drawdown_pct', 0):.3f}%  "
              f"при {s.get('account_margin_pct', 3):g}% маржи ×{s.get('account_leverage', 10):g}")
            A(f"  полнота модели: {s.get('account_model_n', 0)}/{s['closed']} сделок; "
              f"без геометрии {s.get('account_model_missing', 0)}; "
              f"макс. серия убытков {s.get('max_loss_streak', 0)}")
            A(f"  контроль legacy-size: {s['total_r']:+.2f}R "
              f"(не показывается клиенту)")
            _l, _sh = s.get("long") or {}, s.get("short") or {}
            A(f"  LONG  n={_l.get('total', 0)} WR={_l.get('win_rate', 0)}% R={_l.get('total_r', 0)}")
            A(f"  SHORT n={_sh.get('total', 0)} WR={_sh.get('win_rate', 0)}% R={_sh.get('total_r', 0)}")
            A("")

        A("## ПАРИТЕТ ВХОДА NATIVE X-PERP")
        try:
            _signal_rows = get_all_signals_since(since_ts)
            _native_rows = [row for row in _signal_rows
                            if _is_native_xperp_signal(row)]
            _timed = [row for row in _native_rows
                      if row.get("strategy_entry_bar_ts") is not None
                      and row.get("opened_at") is not None]
            _delays = [float(row["opened_at"])
                       - float(row["strategy_entry_bar_ts"])
                       for row in _timed]
            _priced = [row for row in _native_rows
                       if float(row.get("zone_entry_price") or 0) > 0
                       and float(row.get("entry_price") or 0) > 0]
            _drifts = []
            for row in _priced:
                _reference = float(row["zone_entry_price"])
                _actual = float(row["entry_price"])
                _sign = 1.0 if row.get("direction") == "LONG" else -1.0
                _drifts.append(_sign * (_actual / _reference - 1) * 100)
            if _native_rows:
                A(f"  сигналов: {len(_native_rows)}; с эталонной ценой: {len(_priced)}")
                if _delays:
                    _sorted_delay = sorted(_delays)
                    A(f"  задержка публикации: медиана "
                      f"{_sorted_delay[len(_sorted_delay)//2]:.1f}с; "
                      f"min {min(_delays):.1f}с; max {max(_delays):.1f}с")
                if _drifts:
                    _adverse = sum(value > 0 for value in _drifts)
                    A(f"  сдвиг против разворотного входа: средний "
                      f"{sum(_drifts)/len(_drifts):+.3f}%; "
                      f"ухудшился {_adverse}/{len(_drifts)}; "
                      f"хуже 0.15% — {sum(value > .15 for value in _drifts)}")
            else:
                A("  данных нет")
        except Exception as _entry_exc:
            A(f"  ошибка расчёта: {_entry_exc}")
        A("")

        A("## ПОСЛЕДНИЙ СКАН NATIVE X-PERP")
        try:
            _scan = json.loads(get_bot_state("native_scan_audit") or "{}")
            if _scan:
                A(f"  время UTC: {datetime.fromtimestamp(float(_scan.get('ts') or 0), timezone.utc):%Y-%m-%d %H:%M:%S}")
                A(f"  итог: {_scan.get('result', 'unknown')}")
                A(f"  инструменты: доступно {_scan.get('available_instruments', 0)}, "
                  f"целей {_scan.get('targets', 0)}, загружено {_scan.get('fetched', 0)}")
                A(f"  история: минимум {_scan.get('minimum_fetched_bars', 0)}, "
                  f"нужно {_scan.get('required_history_bars', 0)} свечей")
                _sa = _scan.get("strategy") or {}
                A(f"  aligned universe: {_sa.get('aligned_symbols', 0)}; "
                  f"сырых сетапов {_scan.get('raw_setups', 0)}; "
                  f"к публикации {_scan.get('publish_candidates', 0)}; "
                  f"отправлено {_scan.get('published', 0)}")
                A(f"  причины фильтра: {json.dumps(_sa.get('rejected') or {}, ensure_ascii=False, sort_keys=True)}")
                A(f"  причины портфеля: {json.dumps(_scan.get('portfolio_rejects') or {}, ensure_ascii=False, sort_keys=True)}")
            else:
                A("  данных ещё нет после запуска этой версии")
        except Exception as _scan_exc:
            A(f"  ошибка чтения аудита: {_scan_exc}")
        A("")

        A(f"## КЛОД: ТОЧНОСТЬ И ДОЛЯ ОДОБРЕНИЙ ({window_label})")
        acc = get_setup_accuracy(since_ts)
        _s, _r = acc.get("sent") or {}, acc.get("rejected") or {}
        _tot = (_s.get("n") or 0) + (_r.get("n") or 0)
        if _tot:
            A(f"  одобрил и отправлено: {_s.get('n', 0)}  отклонил: {_r.get('n', 0)}  "
              f"доля одобрений: {(_s.get('n', 0) / _tot * 100):.0f}%")
            # get_setup_accuracy returns tp1_pct, not tp1_rate. The mismatched
            # key meant this block printed 0%/0%/+0пп for every window since it
            # was written — the one number that says whether Claude's filtering
            # helps at all was silently blank.
            A(f"  TP1 у отправленных: {_s.get('tp1_pct', 0):.1f}%")
            A(f"  TP1 у отклонённых:  {_r.get('tp1_pct', 0):.1f}%")
            A(f"  разрыв (больше = лучше отбирает): "
              f"{(_s.get('tp1_pct', 0) - _r.get('tp1_pct', 0)):+.1f}пп")
            A(f"  зеркало отклонённых: {_r.get('mirror_r', 0):+.1f}R (n={_r.get('n', 0)})")
        else:
            A("  данных нет")
        A("")

        A("## ПРИРОДА СТОПОВ (X-Perp фитиль vs реальный разворот)")
        _sl_wins = [("последние 7 дней", since7), (window_label, since_ts)]
        _seen2 = set()
        _sl_wins = [w for w in _sl_wins if not (w[0] in _seen2 or _seen2.add(w[0]))]
        for label, cut in _sl_wins:
            w = get_sl_wick_stats(cut)
            if w["n"]:
                A(f"  {label}: стопов {w['n']}  "
                  f"X-Perp шум {w['xperp_only']} ({w['xperp_only_pct']:.0f}%)  "
                  f"реальный разворот {w['confirmed']}")
            else:
                A(f"  {label}: данных нет")
        A("")

        A(f"## ВЛИЯНИЕ ЛИМИТОВ ({window_label})")
        _caps = get_cap_impact_stats(since_ts) or {}
        for code, title in (("dir_cap", f"лимит одной стороны ({MAX_SAME_DIRECTION_POSITIONS})"),
                            ("scan_cap", f"лимит {VENUE_MAX_SIGNALS_PER_SCAN} за 15 мин"),
                            ("rolling_hour_cap", f"лимит {NATIVE_XPERP_ROLLING_HOUR_CAP} за скользящий час"),
                            ("rolling_direction_hour_cap",
                             f"лимит {NATIVE_XPERP_ROLLING_DIRECTION_HOUR_CAP} одного направления за час"),
                            ("cooldown", f"повтор того же направления (<{SIGNAL_COOLDOWN_HOURS:g}ч)"),
                            ("earnings_blackout", "отчёт компании сегодня или завтра"),
                            ("send_failed", "⚠️ СБОЙ ОТПРАВКИ (баг, не лимит — должно быть 0)")):
            st = _caps.get(code) or {}
            if st.get("n"):
                A(f"  {title}: срезано {st['n']}  "
                  f"дошли бы до TP1 {st['reached_tp1']} ({st['tp1_pct']:.0f}%)  "
                  f"в стоп {st['sl']} ({st['sl_pct']:.0f}%)  итог {st['saved_r']:+.1f}R")
            else:
                A(f"  {title}: не срабатывал")
        A("")
        A(f"## РЕАКЦИЯ КЛОДА НА ПЕРЕКОС КНИГИ ({window_label})")
        sk = get_skew_response_stats(since_ts)
        if sk:
            for b in sk:
                A(f"  открыто {b['bucket']}: одобрил {b['approve_pct']:.0f}% из {b['n']}  "
                  f"(TP1 {b['tp1_pct']:.0f}%, закрыто {b['resolved']})")
        else:
            A("  данных нет")
        A("")
        A("## КОНФИГ НА МОМЕНТ ОТЧЁТА")
        A(f"  MTF_MIN_SCORE={MTF_MIN_SCORE}  TP1_R_MULT={TP1_R_MULT}")
        A(f"  STOP_CLOSE_CONFIRM={STOP_CLOSE_CONFIRM}  BACKSTOP_R={STOP_EXCHANGE_BACKSTOP_R}")
        A(f"  СТРАТЕГИЯ: {_active_strategy_label()} ({STOCK_VENUE_FILTER_MODE})")
        A("  КЛОД: отключён от решений (2026-09-16)")
        A(f"  MAX_SAME_DIRECTION_POSITIONS={MAX_SAME_DIRECTION_POSITIONS}")

        # Publish latency is what drags the fill away from the entry zone, and
        # entry drift is the largest single cost in this book. The per-scan
        # breakdown is logged, but the log is not reachable from where this is
        # analysed, so it is surfaced here as well.
        # The model keeps the FULL position past TP1 (TP1_CLOSE_FRAC=0). A trader
        # whose own tp1_close_pct is non-zero banks part of it instead, so their
        # live results are not the ones any backtest figure describes. Surface it
        # rather than let the two quietly disagree.
        A("## TP1")
        try:
            from src.db import at_get_active_traders
            traders = at_get_active_traders() or []
            configured = sorted({float(t.get("tp1_close_pct") or 0) for t in traders})
            A(f"  Активных автотрейдеров: {len(traders)}")
            if configured:
                A("  Пользовательские настройки фиксации: "
                  + ", ".join(f"{value:g}%" for value in configured))
            A("  Доля фиксации модели по каждому сигналу указана в CSV "
              "(strategy_tp1_close_frac).")
        except Exception as exc:
            A(f"  Не удалось прочитать настройки: {exc}")
        A("")

        A("## ЗАДЕРЖКА ПУБЛИКАЦИИ (последние сканы)")
        try:
            _phs = json.loads(get_bot_state("scan_phase_ms") or "[]")
            # Every scan is timed, whether or not it published: the phases are
            # the same either way, and dropping the quiet ones threw away all
            # the data on the bot that signals least often.
            if _phs:
                def _med(k):
                    # Only rows that CARRY the key. Records written before a
                    # phase existed read as 0.0 through `or 0` and drag the
                    # median toward zero -- which is how 'свечи 0.0с' appeared
                    # next to an unchanged 45.6s parse and looked like the
                    # fetch was free.
                    v = sorted(float(r[k]) for r in _phs
                               if r.get(k) is not None)
                    return v[len(v) // 2] if v else 0.0
                _sent = sum(1 for r in _phs if r.get("sent"))
                A(f"  сканов записано: {len(_phs)} (с сигналами {_sent})")
                _fs = sum(int(r.get('fund_skip') or 0) for r in _phs)
                if _fs:
                    A(f"  гейт фандинга отказал: {_fs} сетапов за {len(_phs)} сканов")
                A(f"  медиана: свечи {_med('fetch'):.1f}с, разбор {_med('smc'):.1f}с, "
          f"Клод {_med('light'):.1f}с, "
                  f"отправка {_med('send'):.1f}с, ВСЕГО {_med('total'):.1f}с")
                _w = max(_phs, key=lambda r: float(r.get("total") or 0))
                A(f"  худший скан: {_w.get('total')}с "
                  f"(разбор {_w.get('smc')}с, Клод {_w.get('light')}с, отправка {_w.get('send')}с)")
            else:
                A("  данных нет (нужен хотя бы один скан с сигналом)")
        except Exception as _phe:
            A(f"  ошибка чтения: {_phe}")
        A("")

        report = "\n".join(L)
        if message_id:
            _edit_admin_text(chat_id, message_id,
                             f"📦 *Полный отчёт* — {window_label}\n"
                             "Отправляю отчёт и таблицы для анализа.", _KB_ANALYTICS)

        import csv as _csv, io as _io
        stamp = datetime.now(rz).strftime("%Y%m%d")
        files = [("отчёт", f"stocks_report_{stamp}.txt", report.encode("utf-8"))]
        for name, rows in (("setups", get_all_setups_since(since_ts)),
                           ("signals", get_all_signals_since(since_ts))):
            if not rows:
                continue
            buf = _io.StringIO()
            w = _csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
            files.append((name, f"stocks_{name}_{stamp}.csv", buf.getvalue().encode("utf-8")))
        for lbl, fn, blob in files:
            try:
                _requests.post(
                    f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendDocument",
                    data={"chat_id": chat_id, "caption": f"📦 {lbl} — {window_label}"},
                    files={"document": (fn, blob)}, timeout=45,
                )
            except Exception as e:
                log.warning(f"full report send failed ({lbl}): {e}")
    except Exception as e:
        log.warning(f"full report failed: {e}")
        _send_admin_text(chat_id, f"❌ Ошибка отчёта: {e}", _KB_ANALYTICS)


def _send_setups_for_date(chat_id, date_input: str):
    """Look up setup history for date_input and send it (with a plain-text
    Markdown fallback inside _send_admin_text). Always replies."""
    back_kb = {"inline_keyboard": [[
        {"text": "📅 Другая дата", "callback_data": "adm_setups_date"},
        {"text": "« Назад",        "callback_data": _sec_back_cb(chat_id)},
    ]]}
    try:
        rows = get_setups_by_date(date_input)
        if rows is None or (not rows and date_input):
            _send_admin_text(
                chat_id,
                f"📅 Нет сетапов за *{date_input}* или неверный формат.\nФормат: `10.06` или `10.06.2026`",
                back_kb,
            )
        else:
            text, total_pages = _format_setups_page(rows, date_input, 0)
            kb = {"inline_keyboard": _setups_kb(chat_id, date_input, 0, total_pages)}
            _send_admin_text(chat_id, text, kb)
    except Exception as e:
        log.warning(f"setups date '{date_input}' failed: {e}")
        _send_admin_text(chat_id, f"Ошибка при загрузке сетапов за {date_input}.", back_kb)

# Last scan summary — populated by run_scan(), shown in 📊 Фильтры panel.
_last_scan_stats: dict = {
    "coins": 0, "setups": 0, "fresh": 0, "enriched": 0, "sent": 0, "ts": 0.0
}

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Flask (keeps Render dyno alive) ──────────────────────────────────────────
app = Flask(__name__)
autotrader._shared_capacity.initialize(app)
from src.trade_audit_api import register_trade_audit_api
register_trade_audit_api(app,os.getenv('SHARED_CAPACITY_TOKEN'))
ADMIN_PANEL_IMAGE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "assets",
    "tusa_crypto_banner.png",
)


@app.route("/")
def health():
    return f"TUSA Stocks Bot is running ({DEPLOYMENT_MODE}).", 200


def _active_strategy_label() -> str:
    return ("native_xperp_quality_reversal"
            if NATIVE_XPERP_SHADOW_ENABLED
            else STOCK_VENUE_FILTER_PROFILE)


def _scan_cadence_label() -> str:
    return ("at each 15m close (+10s) with a one-minute retry"
            if NATIVE_XPERP_SHADOW_ENABLED
            else f"every {SCAN_INTERVAL_MINUTES} min")


def _scan_cadence_ru() -> str:
    return ("закрытие 15m: +10с, резервный повтор +70с"
            if NATIVE_XPERP_SHADOW_ENABLED
            else f"каждые {SCAN_INTERVAL_MINUTES} мин")


def _is_native_xperp_signal(row: dict) -> bool:
    """Recognize current one-minute monitors and legacy 15-minute rows."""
    if row.get("source") == "stock_xperp_native_shadow":
        return True
    if str(row.get("reason") or "").startswith("Native stock X-Perp shadow"):
        return True
    return (row.get("strategy_runner_mode") == "single_target"
            and int(row.get("strategy_bar_seconds") or 0) == 900)


def _native_scan_status_text() -> str:
    try:
        now = time.time()
        row = json.loads(get_bot_state("native_scan_audit") or "{}")
        if not row:
            return "Последний скан: данных ещё нет"
        scanned_at = float(row.get("ts") or 0)
        age_minutes = max(0, int((now - scanned_at) / 60))
        result_names = {
            "published": "сигнал опубликован",
            "candidates": "сетапы проверены",
            "no_candidate_passed": "рынок проверен, сетапов нет",
            "qualified_but_not_published": "сетап отфильтрован портфелем",
            "daily_loss_pause": "дневная пауза по убыткам",
            "premarket_liquidity_regime_trigger": "защита от тонкого падающего рынка",
            "premarket_liquidity_regime_pause": "дневная пауза тонкого падающего рынка",
            "insufficient_instruments": "не хватает инструментов",
            "insufficient_regime_history": "не хватает истории",
            "no_aligned_universe": "свечи инструментов не синхронизированы",
            "stale_or_unclosed_bar": "нет новой закрытой свечи",
        }
        result = result_names.get(
            str(row.get("result")), str(row.get("result") or "неизвестно"))
        reject_names = {
            "already_open": "уже открыт",
            "symbol_blocked": "блокировка символа",
            "duplicate_bar": "повтор свечи",
            "backing_level_crossed": "уровень пробит",
            "broad_stock_selloff": "покупка против общего падения",
            "quiet_signal_candle": "мало свежих сделок в закрытой свече",
            "backing_level_at_publish": "цена входа в стакане пробила опорный уровень",
            "book_unconfirmed_at_publish": "нет свежей котировки для входа",
            "spread_at_publish": "спред в стакане выше допуска",
            "stale_at_publish": "истекло время входа",
            "cooldown": "кулдаун",
            "earnings_blackout": "отчётность",
            "rolling_hour_cap": "лимит за час",
            "rolling_direction_hour_cap": "лимит направления за час",
            "scan_cap": "лимит на свечу",
            "dir_cap": "лимит направления",
            "send_failed": "ошибка отправки",
        }
        reject_parts = []
        for group in (row.get("portfolio_rejects") or {},
                      row.get("publish_rejects") or {}):
            for reason, count in group.items():
                if int(count or 0):
                    reject_parts.append(
                        f"{reject_names.get(reason, reason)} {int(count)}")
        reject_text = ("\nОтсев: " + ", ".join(reject_parts)
                       if reject_parts else "")
        recent_rows = [
            item for item in get_all_setups_since(time.time() - 6 * 3600)
            if item.get("source") == "stock_xperp_native_shadow"
        ][-4:]
        recent_parts = []
        signal_bar = (row.get("strategy") or {}).get("signal_time")
        repeated_bar = bool((row.get("portfolio_rejects") or {}).get("duplicate_bar"))
        for item in recent_rows:
            block = str(item.get("block_reason") or "")
            sent = bool(int(item.get("sent") or 0))
            if sent:
                state = "сигнал опубликован"
            elif block:
                state = f"вход пропущен · {reject_names.get(block, block)}"
            else:
                state = "ожидает решения"
            if (repeated_bar and signal_bar is not None and item.get("signal_bar_ts") == signal_bar
                    and block and not sent and 0 < float(item.get("ts") or 0) < scanned_at):
                state = f"предыдущая проверка · {state}"
            if int(item.get("resolved") or 0):
                outcome = item.get("outcome") or "закрыт"
                if sent:
                    state += f" · модель сигнала {outcome}"
                else:
                    state += f" · движение от цены сигнала {outcome} · без сделки"
            recent_parts.append(
                f"{item.get('symbol', '?')} {item.get('direction', '?')} {state}")
        recent_text = ("\nПоследние решения: " + "; ".join(recent_parts)
                       if recent_parts else "")
        open_rows = get_open_signals()
        open_parts = []
        for item in open_rows[:6]:
            age_hours = max(0.0, (time.time() - float(
                item.get("opened_at") or now)) / 3600)
            source = str(item.get("source") or (
                "stock_xperp_native_shadow"
                if (item.get("strategy_runner_mode") == "single_target"
                    and int(item.get("strategy_bar_seconds") or 0) == 900)
                else "unknown"))
            open_parts.append(
                f"{item.get('symbol', '?')} {item.get('direction', '?')} "
                f"{item.get('status', '?')} {age_hours:.1f}ч {source}")
        open_text = ("\nОткрытые: " + "; ".join(open_parts)
                     if open_parts else "\nОткрытые: нет")
        closed_parts = []
        closed_counts = {}
        recent_signals = get_recent_signals(40)
        native_recent = [item for item in recent_signals
                         if (_is_native_xperp_signal(item)
                             and item.get("closed_at")
                             and now - float(item["closed_at"]) <= 24 * 3600)]
        realized_rows = [
            float(item["realized_r"])
            for item in native_recent
            if item.get("realized_r") is not None
        ]
        closed_r = sum(realized_rows)
        profitable = sum(value > 0 for value in realized_rows)
        closed_wr = ((profitable / len(realized_rows) * 100)
                     if realized_rows else 0.0)
        for item in native_recent:
            status = str(item.get("status") or "UNKNOWN")
            closed_counts[status] = closed_counts.get(status, 0) + 1
        for item in native_recent[:8]:
            duration = max(0.0, (float(item.get("closed_at") or now)
                                 - float(item.get("opened_at") or now)) / 3600)
            realized = item.get("realized_r")
            r_text = f"{float(realized):+.2f}R" if realized is not None else "R?"
            closed_parts.append(
                f"{item.get('symbol', '?')} {item.get('direction', '?')} "
                f"{item.get('status', '?')} {r_text} {duration:.1f}ч")
        closed_text = ("\nЗакрыто 24ч: "
                       + (", ".join(f"{key} {value}" for key, value
                                    in sorted(closed_counts.items()))
                          if closed_counts else "нет")
                       + (f" · итог {closed_r:+.2f}R · прибыльных "
                          f"{profitable}/{len(realized_rows)} "
                          f"(WR {closed_wr:.1f}%)"
                          if realized_rows else "")
                       + ("\nПоследние исходы: " + "; ".join(closed_parts)
                          if closed_parts else ""))
        timing = (row.get("strategy") or {}).get("timing") or {}
        timing_from_previous = not bool(timing)
        if not timing:
            timing = json.loads(get_bot_state("native_scan_last_timing") or "{}")
        timing_text = ""
        if {"load_seconds", "setup_seconds", "setup_ready_at"} <= timing.keys():
            load = float(timing["load_seconds"])
            setup = float(timing["setup_seconds"])
            ready = float(timing["setup_ready_at"])
            offset = ready - int(ready // 900) * 900
            label = (f"Последний полный скан: {max(0, int((now-ready)/60))} мин назад"
                     if timing_from_previous else "Время скана")
            timing_text = (f"\n{label} · загрузка {load:.2f}с, подготовка {setup:.2f}с, "
                           f"готовность +{offset:.2f}с после закрытия 15m")
        skipped_data = (row.get("result") in {"daily_loss_pause", "premarket_liquidity_regime_pause"}
                        and not row.get("targets"))
        data_text = ("Данные не запрашивались: действует защитная пауза."
                     if skipped_data else
                     f"Данные: {int(row.get('fetched') or 0)}/{int(row.get('targets') or 0)} "
                     f"инструментов · сетапов {int(row.get('raw_setups') or 0)} · "
                     f"к отправке {int(row.get('publish_candidates') or 0)} · "
                     f"отправлено {int(row.get('published') or 0)}")
        return (
            f"{'Проверка запуска' if skipped_data else 'Последний скан'}: "
            f"{age_minutes} мин назад · {result}\n{data_text}"
            f"{timing_text}"
            f"{reject_text}"
            f"{open_text}"
            f"{closed_text}"
            f"{recent_text}"
        )
    except Exception:
        return "Последний скан: аудит недоступен"


_structure_quote_observer = None
_liquid_mark_observer = None


def _run_structure_quote_observer():
    """Independent archive job: no publishing, client keys or order creation."""
    global _structure_quote_observer
    if os.getenv('STOCK_STRUCTURE_OBSERVER_ENABLED','1')!='1':
        return
    if _structure_quote_observer is None:
        if not autotrader._shared_capacity.persistent_storage_ready():
            log.warning('Structure observer requires existing persistent storage')
            return
        from src.stock_structure_observer import StockStructureObserver,observer_path
        _structure_quote_observer=StockStructureObserver(observer_path(os.environ['DB_PATH']),
            revision=os.getenv('RAILWAY_GIT_COMMIT_SHA') or os.getenv('GIT_COMMIT_SHA') or 'unknown')
    return _structure_quote_observer.run()


def _structure_observer_status_text():
    if os.getenv('STOCK_STRUCTURE_OBSERVER_ENABLED','1')!='1':
        return 'Structure quote observer: disabled. '
    if _structure_quote_observer is None:
        return 'Structure quote observer: awaiting first collection. '
    try:
        from src.stock_structure_observer import PROFILE
        state=_structure_quote_observer.store.summary(PROFILE)
        last=state.get('last') or {}
        age=max(0,int((time.time()-float(last.get('completed_at') or last.get('started_at') or time.time()))/60))
        latest=json.loads(last.get('summary') or '{}')
        spread_status = ''
        if 'books_within_spread' in latest:
            spread_status = (
                f"spread within {latest['spread_limit_bps']:g} bp: "
                f"{latest['books_within_spread']}/{latest.get('quotes',0)} books, "
                f"{latest['native_candidates_within_spread']}/{latest.get('raw_setups',0)} native setups; ")
        activity_status = ''
        if 'minute_activity' in latest:
            activity = latest['minute_activity']
            observed = [row for row in activity.values() if row['status'] == 'observed']
            active = sum(row['active_minutes'] >= 3 for row in observed)
            activity_status = (f"minute activity verified {len(observed)}/{len(activity)} native setups, "
                               f"{active} with at least 3 traded minutes; ")
        recheck_status = ''
        if 'spread_rechecks' in latest:
            rechecks = latest['spread_rechecks']
            spreads = [row['max_spread_bps'] for row in rechecks.values() if row['distinct_pair']]
            recheck_status = (f"spread rechecks {len(spreads)}/{len(rechecks)} native setups, "
                              f"{sum(bp <= 10 for bp in spreads)} within 10 bp, "
                              f"{sum(bp <= 15 for bp in spreads)} within 15 bp; ")
        rpi_status = ''
        if 'rpi_books' in latest:
            rpi = [row for row in latest['rpi_books'].values() if row['status']=='observed']
            rpi_status = (f"RPI quotes {len(rpi)}/{len(latest['rpi_books'])}, "
                          f"{sum(row['rescued_from_wide'] for row in rpi)} passed only with RPI; ")
        return (f"Structure quote observer: {state['status']}; last {age} min ago; scans {state['scans']}; "
                f"observations {state['observations']}; valid books {state['quotes']}; "
                f"structural candidates {state['candidates']}; last history {latest.get('loaded',0)}/"
                f"{latest.get('expected',0)}; last books {latest.get('quotes',0)}; {spread_status}{activity_status}"
                f"{recheck_status}{rpi_status}"
                f"last quote errors {json.dumps(latest.get('quote_errors',{}),sort_keys=True)}; research only. ")
    except Exception:
        return 'Structure quote observer: archive status unavailable. '


def _run_liquid_mark_context():
    global _liquid_mark_observer
    if os.getenv('STOCK_MARK_CONTEXT_ENABLED','1')!='1':return
    if _liquid_mark_observer is None:
        if not autotrader._shared_capacity.persistent_storage_ready():return
        from src.stock_structure_observer import observer_path
        from src.stock_mark_context import StockMarkContextObserver
        _liquid_mark_observer=StockMarkContextObserver(observer_path(os.environ['DB_PATH']),
            revision=os.getenv('RAILWAY_GIT_COMMIT_SHA') or os.getenv('GIT_COMMIT_SHA') or 'unknown')
    return _liquid_mark_observer.run()


def _liquid_mark_status_text():
    if os.getenv('STOCK_MARK_CONTEXT_ENABLED','1')!='1':return 'Liquid mark context: disabled. '
    if _liquid_mark_observer is None:return 'Liquid mark context: awaiting collection. '
    try:
        from src.stock_mark_context import PROFILE
        state=_liquid_mark_observer.store.summary(PROFILE)
        last=state.get('last') or {};latest=json.loads(last.get('summary') or '{}')
        return (f"Liquid mark context: {state['status']}; windows {state['scans']}; "
                f"mark {latest.get('mark_loaded',0)}/{latest.get('expected',0)}; "
                f"trade {latest.get('trade_loaded',0)}; books {latest.get('quotes',0)}; research only. ")
    except Exception:return 'Liquid mark context: archive status unavailable. '


from src.structure_observation_api import register_structure_observation_api
register_structure_observation_api(app,os.getenv('STRUCTURE_OBSERVER_AUDIT_TOKEN'),
    lambda: _structure_quote_observer.store if _structure_quote_observer is not None else None,
    lambda: _liquid_mark_observer.store if _liquid_mark_observer is not None else None)


@app.route("/status")
def status():
    day_start = int(time.time() // 86400) * 86400
    route = "Native stock X-Perp shadow"
    try:
        native_risk = get_route_daily_risk(day_start, route)
        native_loss_streak = get_today_loss_streak(day_start, route)
        risk_text = (
            f"Native UTC-day: {native_risk['total_r']:+.2f}R; "
            f"intraday low {native_risk['minimum_r']:+.2f}R; "
            f"loss streak {native_loss_streak}; "
            f"max streak {native_risk['max_loss_streak']}; "
            f"paused {'yes' if _native_xperp_daily_loss_pause() else 'no'}. ")
        regime_text = (
            "Premarket regime paused "
            f"{'yes' if _native_xperp_premarket_regime_pause() else 'no'}. ")
    except Exception as exc:
        risk_text = f"Native UTC-day audit unavailable: {type(exc).__name__}. "
        regime_text = "Premarket regime audit unavailable. "
    deploy_sha = (os.getenv("RAILWAY_GIT_COMMIT_SHA")
                  or os.getenv("GIT_COMMIT_SHA") or "unknown")[:8]
    execution_text = _execution_state_text()
    return (f"Mode: {DEPLOYMENT_MODE}. Strategy: {_active_strategy_label()}. "
            f"Build: {deploy_sha}. "
            f"Execution: {execution_text}. "
            f"Scanning {_scan_cadence_label()}. "
            f"Max entry delay: {NATIVE_XPERP_MAX_SIGNAL_AGE_SECONDS}s. "
            f"Max signals/15m: {VENUE_MAX_SIGNALS_PER_SCAN}. "
            f"Native rolling-hour cap: {NATIVE_XPERP_ROLLING_HOUR_CAP} total / "
            f"{NATIVE_XPERP_ROLLING_DIRECTION_HOUR_CAP} per direction. "
            f"Shared account cap: {AUTOTRADE_MAX_ACCOUNT_POSITIONS} positions / "
            f"{100 * AUTOTRADE_MAX_ACCOUNT_MARGIN_FRACTION:g}% margin / "
            f"{AUTOTRADE_ACCOUNT_WRITER_COUNT} writers. "
            f"{autotrader._shared_capacity.status_text()} "
            f"Persistent intent storage: {autotrader._shared_capacity.persistent_storage_ready()}. "
            f"Signal cache: {len(_signal_cache)} entries. {risk_text}{regime_text}"
            f"{earnings_calendar_status()} · {samsung_earnings_calendar.status()}. "
            f"{_stock_filter_results().replace(chr(10), ' | ')}. "
            f"{_structure_observer_status_text()}"
            f"{_liquid_mark_status_text()}"
            f"{_native_scan_status_text().replace(chr(10), ' | ')}"), 200


# ── Admin panel helpers ───────────────────────────────────────────────────────

# Persistent Telegram menu for the forward paper test.
_USER_KB = {
    "keyboard": [
        [{"text": "📋 Открытые сделки"}, {"text": "📈 Результаты"}],
        [{"text": "🤖 Автотрейдинг"}],
        [{"text": "🛡 Режим"}, {"text": "❓ Помощь"}],
    ],
    "resize_keyboard": True, "is_persistent": True,
}
_ADMIN_KB = {
    "keyboard": [
        [{"text": "🛠 Админ панель"}],
        [{"text": "📋 Открытые сделки"}, {"text": "📈 Результаты"}],
        [{"text": "🤖 Автотрейдинг"}],
        [{"text": "🛡 Режим"}, {"text": "❓ Помощь"}],
    ],
    "resize_keyboard": True, "is_persistent": True,
}
_GROUP_KB = {
    "keyboard": [
        [{"text": "📋 Открытые сделки"}, {"text": "📈 Результаты"}],
        [{"text": "🛡 Режим"}, {"text": "❓ Помощь"}],
    ],
    "resize_keyboard": True, "is_persistent": True,
}
_GROUP_ADMIN_KB = {
    "keyboard": [
        [{"text": "🛠 Админ панель"}],
        [{"text": "📋 Открытые сделки"}, {"text": "📈 Результаты"}],
        [{"text": "🛡 Режим"}, {"text": "❓ Помощь"}],
    ],
    "resize_keyboard": True, "is_persistent": True,
}

_ADMIN_KEYBOARD = {"inline_keyboard": [
    [{"text": "📊 Сигналы и сделки", "callback_data": "adm_sec_trading"},
     {"text": "🧩 Фильтры", "callback_data": "adm_sec_settings"}],
    [{"text": "📈 Аналитика", "callback_data": "adm_sec_analytics"},
     {"text": "👥 Люди", "callback_data": "adm_sec_people"}],
]}
_BACK_ROW = [{"text": "« Назад", "callback_data": "adm_back"}]
_KB_TRADING = {"inline_keyboard": [
    [{"text": "📊 Статистика", "callback_data": "adm_stats"},
     {"text": "📋 Сделки", "callback_data": "adm_open"}],
    [{"text": "🔍 Проверка сигналов", "callback_data": "adm_setups"}],
    _BACK_ROW,
]}

# Session windows. These three were lost when the venue strategy was written in
# (backtest.py still documents _in_extended_window as its original); the new scan
# calls _in_extended_window on every closed-market tick, so without them run_scan
# raised NameError every 5 minutes outside regular hours. Restored 2026-09-16.
def _in_extended_window(now=None) -> bool:
    """Inside an allowed extended-session window (see EXTENDED_SESSION_WINDOWS).

    Separate from the all-or-nothing off-session toggle because the two are not
    the same thing. Measured 2026-08-20: the London / US-pre-market window
    (04:00-09:00 ET) carries 51% of regular-session candle volume and quoted a
    3.63 bps median spread across all 26 tickers, while weekends carry 5% and
    are the one window whose backtest halves fall apart. Lumping them together
    was costing real trades to protect against a risk only some hours carry.

    Weekends are excluded here regardless of what the windows say.
    """
    if not EXTENDED_SESSION_WINDOWS:
        return False
    try:
        from zoneinfo import ZoneInfo
        et = (now or datetime.now(ZoneInfo("America/New_York")))
        if et.tzinfo is None:
            et = et.replace(tzinfo=ZoneInfo("America/New_York"))
        et = et.astimezone(ZoneInfo("America/New_York"))
        if et.weekday() >= 5:
            return False
        h = et.hour
        return any(lo <= h < hi for lo, hi in EXTENDED_SESSION_WINDOWS)
    except Exception:
        return False


def _off_session_enabled() -> bool:
    """Off-session scanning toggle: DB state wins, env OFF_SESSION_SIGNALS is
    the initial default. X-Perps trade 24/7 but off-session tape is thin."""
    state = get_bot_state("off_session_signals")
    if state is not None:
        return state == "1"
    from config import OFF_SESSION_SIGNALS
    return OFF_SESSION_SIGNALS


def _session_windows_text() -> str:
    """Human-readable summary of when the bot is allowed to look for setups.

    The single toggle was misleading: it read "вне сессии ВЫКЛ" while the bot
    in fact also scans the London window, and reading "ВКЛ" silently opened the
    post-market and weekends — the worst hours of the day per the 2026-08-20
    measurement. The panel now states the real windows.
    """
    from zoneinfo import ZoneInfo
    RG = ZoneInfo("Europe/Riga")
    ET = ZoneInfo("America/New_York")
    try:
        now = datetime.now(ET)
        shift = int((now.astimezone(RG).utcoffset() - now.utcoffset()).total_seconds() // 3600)
    except Exception:
        shift = 7
    lines_out = ["🇺🇸 Сессия США — всегда (16:30-23:00 Рига)"]
    # Merge windows that touch, so 20-24 and 0-4 read as one night block
    # instead of two adjacent lines the reader has to join up themselves.
    merged: list = []
    for lo, hi in sorted(EXTENDED_SESSION_WINDOWS):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    if len(merged) > 1 and merged[0][0] == 0 and merged[-1][1] == 24:
        merged = [(merged[-1][0], merged[0][1] + 24)] + merged[1:-1]
    for lo, hi in merged:
        a, b = (lo + shift) % 24, (hi + shift) % 24
        lines_out.append(f"🌍 {a:02d}:00-{b:02d}:00 Рига  ({lo % 24:02d}-{hi % 24:02d} Нью-Йорк)")
    if not EXTENDED_SESSION_WINDOWS:
        lines_out.append("🌍 Доп. окна: выключены")
    lines_out.append("🚫 Выходные — закрыты всегда")
    if _off_session_enabled():
        lines_out.append("")
        lines_out.append("⚠️ Тумблер «вне сессии» ВКЛ — он перекрывает окна и "
                         "открывает пост-маркет и выходные, худшие часы суток.")
    return chr(10).join(lines_out)


def _kb_settings():
    # Only controls that actually reach the venue strategy belong here. The
    # session toggle gates its scan and the block list filters its symbols;
    # both were unreachable from the menu until 2026-09-16 while still being
    # read by the code.
    return {"inline_keyboard": [
        [{"text": "🧩 Активные фильтры", "callback_data": "adm_shadow_status"}],
        [{"text": "🌙 Сигналы вне сессии", "callback_data": "adm_night_toggle"}],
        [{"text": "🚫 Блокировка тикеров", "callback_data": "adm_manblock"}],
        [{"text": "🩺 Проверка сервисов", "callback_data": "adm_health"}],
        _BACK_ROW,
    ]}

_KB_ANALYTICS = {"inline_keyboard": [
    [{"text": "🏆 Топ тикеров", "callback_data": "adm_top"},
     {"text": "💀 Худшие тикеры", "callback_data": "adm_worst"}],
    [{"text": "📦 Полный аудит", "callback_data": "adm_fullreport"}],
    _BACK_ROW,
]}
_KB_PEOPLE = {"inline_keyboard": [
    [{"text": "👥 Пользователи", "callback_data": "adm_users"},
     {"text": "👮 Админы", "callback_data": "adm_admins"}],
    _BACK_ROW,
]}


def _send_persistent_menu(chat_id: int, is_admin: bool = False, is_dm: bool = True):
    """Send the persistent bottom-bar keyboard. Admins get extra admin button;
    groups get the keyboard without the DM-only autotrade button."""
    if is_dm:
        kb = _ADMIN_KB if is_admin else _USER_KB
    else:
        kb = _GROUP_ADMIN_KB if is_admin else _GROUP_KB
    text = ("✅ *Меню готово*\nВыберите нужный раздел. Админ-панель доступна."
            if is_admin else
            "✅ *Меню готово*\nВыберите нужный раздел кнопками внизу.")
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown", "reply_markup": kb}
    if telegram_webhook_reply.queue("sendMessage", payload, priority=2):
        return
    try:
        _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json=payload,
            timeout=10,
        )
    except Exception as exc:
        log.warning("_send_persistent_menu failed (%s)", type(exc).__name__)


def _panel_message_key(chat_id: int, message_id: int):
    if chat_id is None or message_id is None:
        return None
    try:
        return (str(chat_id), int(message_id))
    except (TypeError, ValueError):
        return None


def _mark_photo_panel_message(chat_id: int, message_id: int):
    key = _panel_message_key(chat_id, message_id)
    if key:
        _photo_panel_messages.add(key)


def _send_admin_text(chat_id: int, text: str, reply_markup: dict):
    resp = _requests.post(
        f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
        json={
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "Markdown",
            "reply_markup": reply_markup,
        },
        timeout=10,
    )
    # Markdown parse failures return 400 and silently drop the message. Retry as
    # plain text so the admin always gets a reply (e.g. a setup reason with an
    # unbalanced `*`/`_`/backtick that slipped past escaping).
    if resp.status_code != 200 and "parse" in _telegram_error(resp).lower():
        resp = _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": chat_id, "text": text, "reply_markup": reply_markup},
            timeout=10,
        )
    return resp


def _clear_inline_keyboard(chat_id: int, message_id: int):
    try:
        _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/editMessageReplyMarkup",
            json={
                "chat_id": chat_id,
                "message_id": message_id,
                "reply_markup": {"inline_keyboard": []},
            },
            timeout=5,
        )
    except Exception as e:
        log.warning(f"_clear_inline_keyboard failed: {e}")


def _telegram_error(resp) -> str:
    try:
        return str(resp.json().get("description", ""))
    except Exception:
        return getattr(resp, "text", "") or ""


def _should_send_replacement(desc: str) -> bool:
    desc = (desc or "").lower()
    return (
        "no text in the message" in desc
        or "message is not a text message" in desc
        or "message can't be edited" in desc
        or "message to edit not found" in desc
    )


def _edit_admin_text(chat_id: int, message_id: int, text: str, reply_markup: dict):
    key = _panel_message_key(chat_id, message_id)
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown", "reply_markup": reply_markup}
    if key in _photo_panel_messages:
        if telegram_webhook_reply.queue("sendMessage", payload, priority=2):
            return
    elif message_id and telegram_webhook_reply.queue(
            "editMessageText", dict(payload, message_id=message_id), priority=2):
        return
    if key in _photo_panel_messages:
        _clear_inline_keyboard(chat_id, message_id)
        return _send_admin_text(chat_id, text, reply_markup)

    resp = _requests.post(
        f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/editMessageText",
        json={
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
            "parse_mode": "Markdown",
            "reply_markup": reply_markup,
        },
        timeout=10,
    )
    if resp.status_code == 200:
        return resp

    desc = _telegram_error(resp)
    if "message is not modified" in desc.lower():
        return resp

    # Markdown parse failure on edit (e.g. a setup reason with an unbalanced
    # `/[/_/* that slipped past escaping) — retry the SAME edit as plain text so
    # the button never appears dead. Without this the panel silently stops working.
    if "parse" in desc.lower():
        resp = _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/editMessageText",
            json={
                "chat_id": chat_id,
                "message_id": message_id,
                "text": text,
                "reply_markup": reply_markup,
            },
            timeout=10,
        )
        if resp.status_code == 200:
            return resp
        desc = _telegram_error(resp)

    if _should_send_replacement(desc):
        _clear_inline_keyboard(chat_id, message_id)
        return _send_admin_text(chat_id, text, reply_markup)

    log.warning(f"_edit_admin_text failed: {resp.status_code} {desc}")
    return resp


def _send_keyboard(chat_id: int, text: str):
    """Send message with admin inline keyboard."""
    if telegram_webhook_reply.queue("sendMessage", dict(
            chat_id=chat_id, text=text, parse_mode="Markdown", reply_markup=_ADMIN_KEYBOARD), priority=2):
        return
    try:
        if os.path.exists(ADMIN_PANEL_IMAGE_PATH):
            with open(ADMIN_PANEL_IMAGE_PATH, "rb") as photo:
                resp = _requests.post(
                    f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto",
                    data={"chat_id": chat_id},
                    files={"photo": photo},
                    timeout=10,
                )
            if resp.status_code != 200:
                log.warning(f"admin banner send failed: {resp.status_code} {_telegram_error(resp)}")

        _send_admin_text(chat_id, text, _ADMIN_KEYBOARD)
    except Exception as exc:
        log.warning("_send_keyboard failed (%s)", type(exc).__name__)


def _answer_callback(callback_id: str, text: str = ""):
    """Acknowledge a button press (stops Telegram spinner)."""
    payload = {"callback_query_id": callback_id, "text": text}
    if telegram_webhook_reply.queue("answerCallbackQuery", payload, priority=0):
        return
    try:
        _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/answerCallbackQuery",
            json=payload,
            timeout=5,
        )
    except Exception:
        pass


def _format_open_signal(s: dict) -> str:
    """One-liner display for an open signal with live price, nearest TP and SL."""
    import time as _t
    age_h = round((_t.time() - s["opened_at"]) / 3600, 1)
    icon  = "🟡" if s["status"] == "TP1_PARTIAL" else "🟢"
    entry = float(s["entry_price"])
    tp1   = float(s["tp1"])
    tp2   = float(s["tp2"])
    sl    = float(s["sl"])
    direction = s["direction"]

    # Nearest TP depends on status
    nearest_tp    = tp2 if s["status"] == "TP1_PARTIAL" else tp1
    nearest_label = "TP2" if s["status"] == "TP1_PARTIAL" else "TP1"

    # Live price: use cached value from last 1-min monitor run (no extra API call).
    # Falls back to a fresh OKX request only if cache is empty (bot just started).
    cur = _last_prices.get(s["symbol"]) or get_current_price(s["symbol"])
    if cur and entry:
        pct   = (cur - entry) / entry * 100
        arrow = "📈" if direction == "LONG" else "📉"
        # positive pnl means price moved in our favour
        pnl   = pct if direction == "LONG" else -pct
        pnl_s = f"+{pnl:.2f}%" if pnl >= 0 else f"{pnl:.2f}%"
        price_line = (
            f"{arrow} Сейчас: `{_format_price(cur)}`  ·  по сигналу {pnl_s}\n"
            f"🎯 Следующая цель {nearest_label}: `{_format_price(nearest_tp)}`\n"
            f"🛑 Стоп: `{_format_price(sl)}`")
    else:
        price_line = (
            f"🎯 Следующая цель {nearest_label}: `{_format_price(nearest_tp)}`\n"
            f"🛑 Стоп: `{_format_price(sl)}`")

    direction_ru = "LONG · рост" if direction == "LONG" else "SHORT · снижение"
    header = (
        f"{icon} *{_disp_sym(s['symbol'])}*  ·  {direction_ru}\n"
        f"💰 Вход: `{_format_price(entry)}`  ·  в работе {age_h} ч")
    return f"{header}\n{price_line}"


# ── Deals journal: pagination + symbol search ─────────────────────────────────
_DEALS_PER_PAGE = 5
_DEAL_STATUS_ICON = {
    "OPEN": "🟢", "TP1_PARTIAL": "🟡", "TP2_HIT": "✅",
    "BREAKEVEN": "⚖️", "SL_HIT": "❌", "EXPIRED": "⏱",
    "TP1_EXPIRED": "⏱", "TP1_HIT": "✅", "TP1_TRAIL": "✅",
    "TP1_STOP": "🟠",
}


def _edit_with_keyboard(chat_id: int, message_id: int, text: str, kb_rows: list):
    """Edit a message with a custom inline keyboard (Markdown)."""
    try:
        _edit_admin_text(chat_id, message_id, text, {"inline_keyboard": kb_rows})
    except Exception as e:
        log.warning(f"_edit_with_keyboard failed: {e}")


def _render_deals_page(chat_id: int, message_id: int, page: int, symbol: str = None):
    """Render one page (5 deals) of the journal with delete + nav + search buttons."""
    per   = _DEALS_PER_PAGE
    total = get_signals_count(symbol)
    if total == 0:
        msg = (f"🗑 *Сделки по {_disp_sym(symbol)}*\n\nНет сделок." if symbol
               else "🗑 *Управление сделками*\n\nСделок в базе нет.")
        _edit_message(chat_id, message_id, msg)
        return

    pages  = (total + per - 1) // per
    page   = max(0, min(page, pages - 1))
    offset = page * per
    sigs   = get_signals_page(per, offset, symbol)
    _RIGA  = _riga_tz()

    title = f"🗑 *Сделки по {_disp_sym(symbol)}*" if symbol else "🗑 *Управление сделками*"
    lines = [f"{title}  (стр. {page + 1}/{pages}, всего {total})\n"]
    kb_rows = []
    for s in sigs:
        icon   = _DEAL_STATUS_ICON.get(s["status"], "•")
        opened = datetime.fromtimestamp(s["opened_at"], tz=_RIGA).strftime("%d.%m %H:%M")
        lines.append(
            f"{icon} `#{s['id']}` *{_disp_sym(s['symbol'])}* {s['direction']} "
            f"@ {s['entry_price']}  [{s['status']}]  {opened}"
        )
        kb_rows.append([{
            "text": f"🗑 Удалить #{s['id']} {_disp_sym(s['symbol'])} {s['direction']}",
            "callback_data": f"adm_del_sig_{s['id']}",
        }])

    # Nav row: ◀️ (prev) | 🔍 Поиск | ▶️ (next)
    def _pcb(p):
        return f"adm_dsym_{symbol}_p{p}" if symbol else f"adm_deals_p{p}"
    nav = []
    if page > 0:
        nav.append({"text": "◀️", "callback_data": _pcb(page - 1)})
    nav.append({"text": "🔍 Поиск", "callback_data": "adm_deals_search"})
    if page < pages - 1:
        nav.append({"text": "▶️", "callback_data": _pcb(page + 1)})
    kb_rows.append(nav)

    if symbol:
        kb_rows.append([{"text": "📋 Все сделки", "callback_data": "adm_deals_p0"}])
    kb_rows.append([{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}])

    _edit_with_keyboard(chat_id, message_id, "\n".join(lines), kb_rows)


def _render_deals_symbol_picker(chat_id: int, message_id: int):
    """Show all journal symbols as buttons; click → that symbol's deals."""
    symbols = get_distinct_signal_symbols()
    if not symbols:
        _edit_message(chat_id, message_id, "🔍 *Поиск*\n\nВ журнале нет тикеров.")
        return
    kb_rows, row = [], []
    for sym in symbols:
        row.append({"text": _disp_sym(sym), "callback_data": f"adm_dsym_{sym}_p0"})
        if len(row) == 3:
            kb_rows.append(row); row = []
    if row:
        kb_rows.append(row)
    kb_rows.append([{"text": "« Назад к сделкам", "callback_data": "adm_deals_p0"}])
    _edit_with_keyboard(
        chat_id, message_id,
        "🔍 *Поиск по тикеру*\nВыбери тикер — покажу все её сделки:",
        kb_rows,
    )


def _render_manual_block_panel(chat_id: int, message_id: int):
    """Show manual block/unblock panel: active blocks + recently traded symbols."""
    _RIGA = _riga_tz()

    # Active blocks (auto + manual)
    blocks = get_active_symbol_blocks()

    # Recently traded symbols (last 30 signals) — candidates to block
    recent_syms = get_distinct_signal_symbols()[:20]
    blocked_syms = {b["symbol"] for b in blocks}

    lines = ["🔒 *Ручная блокировка тикеров*\n"]
    kb_rows = []

    if blocks:
        lines.append("*Заблокированы сейчас:*")
        for b in blocks:
            until = datetime.fromtimestamp(b["blocked_until"], tz=_RIGA).strftime("%d.%m %H:%M")
            lines.append(f"• *{_disp_sym(b['symbol'])}* до {until}")
            kb_rows.append([{
                "text": f"✅ Разблок {_disp_sym(b['symbol'])}",
                "callback_data": f"adm_mb_unblock_{b['symbol']}",
            }])
    else:
        lines.append("_Нет активных блоков._")

    # Symbols not currently blocked → show as block buttons (3 per row)
    free_syms = [s for s in recent_syms if s not in blocked_syms]
    if free_syms:
        lines.append("\n*Тикеры из журнала:*")
        row = []
        for sym in free_syms:
            row.append({"text": f"🚫 {_disp_sym(sym)}", "callback_data": f"adm_mb_block_{sym}"})
            if len(row) == 3:
                kb_rows.append(row); row = []
        if row:
            kb_rows.append(row)

    kb_rows.append([{"text": "✏️ Ввести символ вручную", "callback_data": "adm_mb_input"}])
    kb_rows.append([{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}])

    _edit_with_keyboard(chat_id, message_id, "\n".join(lines), kb_rows)


def _edit_message(chat_id: int, message_id: int, text: str):
    """Edit a detail view and attach a back button to the chat's current
    section (not the top-level panel), so the admin stays where they were."""
    try:
        back = {"inline_keyboard": [[{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}]]}
        _edit_admin_text(chat_id, message_id, text, back)
    except Exception as e:
        log.warning(f"_edit_message failed: {e}")


_USERS_PER_PAGE = 10


def _render_users_page(chat_id: int, message_id: int, page: int, query: str = ""):
    """Render paginated users list with search support."""
    total = get_users_count(query)
    pages = max(1, (total + _USERS_PER_PAGE - 1) // _USERS_PER_PAGE)
    page  = max(0, min(page, pages - 1))
    users = get_all_users(limit=_USERS_PER_PAGE, offset=page * _USERS_PER_PAGE, query=query)

    title = f"👥 *Пользователи*" + (f" — поиск: `{query}`" if query else "")
    lines = [f"{title}  ({total} чел., стр. {page + 1}/{pages})\n"]
    for u in users:
        fn    = u.get("first_name") or ""
        ln    = u.get("last_name") or ""
        name  = (fn + (" " + ln if ln else "")).strip() or "—"
        uname = f"@{u['username']}" if u.get("username") else f"`{u['user_id']}`"
        last  = datetime.fromtimestamp(u["last_seen"], tz=_riga_tz()).strftime("%d.%m %H:%M")
        lines.append(f"• {name} {uname} — {last} ({u.get('message_count', 1)} сообщ.)")

    kb_rows = []
    # Pagination nav
    def _ucb(p, q): return f"adm_users_q_{q}_p{p}" if q else f"adm_users_p{p}"
    nav = []
    if page > 0:
        nav.append({"text": "◀️", "callback_data": _ucb(page - 1, query)})
    nav.append({"text": "🔍 Поиск", "callback_data": "adm_users_search"})
    if page < pages - 1:
        nav.append({"text": "▶️", "callback_data": _ucb(page + 1, query)})
    if nav:
        kb_rows.append(nav)
    if query:
        kb_rows.append([{"text": "❌ Сбросить поиск", "callback_data": "adm_users_p0"}])
    kb_rows.append([{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}])
    _edit_with_keyboard(chat_id, message_id, "\n".join(lines), kb_rows)


def _handle_admin_callback(callback_id: str, chat_id: int,
                           message_id: int, data: str, user_id: int = 0):
    """Dispatch inline-button presses for the admin panel."""
    if _admin_role(user_id) == "moderator" and not _moderator_may(data):
        _answer_callback(callback_id, "⛔ Недостаточно прав.")
        return

    # Block/unblock use delayed answer with confirmation text — skip default here
    _silent_cb = data.startswith("adm_mb_block_") or data.startswith("adm_mb_unblock_")
    if not _silent_cb:
        _answer_callback(callback_id)

    if data == "adm_shadow_status":
        if NATIVE_XPERP_SHADOW_ENABLED:
            shadow_text = (
                "Нативный X-Perp разворот: 44 инструмента, свечи 15m\n"
                "Порог: |z| ≥ 2, движение ≥ 0.4%, ATR14 ≤ 1%\n"
                "Уровень: вход только пока 32-свечная опора не пробита\n"
                "LONG: тренд корзины за 96 точек не ниже −0.563%\n"
                "SHORT: не входить после падения корзины за 16 точек на "
                f"{abs(100 * NATIVE_XPERP_SHORT_MIN_BASKET_TREND):.2f}%+\n"
                "Защита 03:15–04:00 NY: если корзина 64 ≤ "
                f"{100 * PREMARKET_REGIME_MAX_BASKET_TREND_64:.0f}% и ликвидны ≤ "
                f"{100 * PREMARKET_REGIME_MAX_LIQUID_UNIVERSE_RATIO:.0f}% инструментов, "
                "пауза до следующего дня NY\n"
                "Рынок: 24/7, вход по текущей цене\n"
                "Цель: 2% при истощении / 3% в 06–12 UTC / иначе 2.5%\n"
                "Стоп: 1%, максимум 64 свечи\n"
                f"За скользящий час: максимум {NATIVE_XPERP_ROLLING_HOUR_CAP} входа, "
                f"из них не более {NATIVE_XPERP_ROLLING_DIRECTION_HOUR_CAP} в одну сторону\n"
                f"Пауза: после {NATIVE_XPERP_LOSS_PAUSE_STREAK} закрытых убытков за UTC-день\n"
            )
        else:
            shadow_text = (
                f"Боевой профиль: `{STOCK_VENUE_FILTER_PROFILE}`\n"
                "Теневая проверка: 2 режима на свечах 5m\n"
                "Вход: по текущей рыночной цене\n"
            )
        _edit_admin_text(
            chat_id, message_id,
            "🧩 *АКТИВНЫЕ ФИЛЬТРЫ*\n\n"
            f"Исполнение: *{_execution_state_text()}*\n"
            f"{shadow_text}"
            f"За 15-минутное окно: максимум {VENUE_MAX_SIGNALS_PER_SCAN} сигнала\n"
            "Нейросеть: отключена от решения\n\n"
            "Все сигналы и исходы записываются для независимой forward-проверки.",
            _kb_settings(),
        )
        return
    if DEPLOYMENT_MODE == "shadow" and (
            data == "adm_autotrade" or data.startswith("adm_at_")):
        _edit_admin_text(chat_id, message_id,
                         "🛡 *Теневой режим*\n\nРеальная торговля и старые AI-настройки отключены.",
                         _kb_settings())
        return

    if data in ("adm_sec_trading", "adm_sec_settings", "adm_sec_analytics", "adm_sec_people"):
        _admin_section[chat_id] = data

    if data == "adm_sec_trading":
        _edit_admin_text(chat_id, message_id, "📊 *Сигналы и сделки*\nВыберите раздел:", _KB_TRADING)

    elif data == "adm_sec_settings":
        _hdr = "🔧 *Настройки*\n\n*Когда бот ищет сетапы:*\n"
        _edit_admin_text(chat_id, message_id,
                         _hdr + _session_windows_text() + "\n\nВыбери раздел:",
                         _kb_settings())

    elif data == "adm_night_toggle":
        new_val = "0" if _off_session_enabled() else "1"
        set_bot_state("off_session_signals", new_val)
        note = ("🌙 Сигналы вне сессии США: *ВКЛЮЧЕНЫ*\n"
                "Бот сканит 24/7. Ночью движение тонкое — сигналы могут быть хуже."
                if new_val == "1" else
                "🌙 Сигналы вне сессии США: *ВЫКЛЮЧЕНЫ*\n"
                "Сканим только пока рынок США открыт (рекомендуется).")
        _edit_admin_text(chat_id, message_id, f"🔧 *Настройки*\n\n{note}", _kb_settings())

    elif data == "adm_market":
        from src.market_hours import status_text as _mh_status
        _mkt = _mh_status().replace("<b>", "*").replace("</b>", "*")
        _scan_mode = ("🌙 Скан вне сессии: ВКЛ — бот работает 24/7"
                      if _off_session_enabled() else
                      "Скан: только в сессию (вне сессии бот следит за открытыми позициями)")
        _edit_admin_text(chat_id, message_id, f"{_mkt}\n\n{_scan_mode}",
                         {"inline_keyboard": [[{"text": "🔄 Обновить", "callback_data": "adm_market"}],
                                              [{"text": "« Назад", "callback_data": "adm_back"}]]})

    elif data == "adm_sec_analytics":
        _edit_admin_text(chat_id, message_id, "📊 *Аналитика*\nВыбери раздел:", _KB_ANALYTICS)

    elif data == "adm_sec_people":
        _edit_admin_text(chat_id, message_id, "👥 *Люди*\nВыбери раздел:", _KB_PEOPLE)

    elif data == "adm_stats":
        try:
            txt = _paper_results_text(user_id)
        except Exception as e:
            log.exception("Admin paper results failed")
            txt = f"Не удалось посчитать результаты: {e}"
        _edit_message(chat_id, message_id, txt)

    elif data == "adm_fullreport":
        _edit_admin_text(
            chat_id, message_id,
            "📦 *Полный аудит*\n\nС какой даты считать?\n"
            "_Настройки фильтров менялись — данные до и после смешивать нельзя, "
            "иначе цифры ни о чём._",
            {"inline_keyboard": [
                [{"text": "7 дней",  "callback_data": "adm_rep_7"},
                 {"text": "30 дней", "callback_data": "adm_rep_30"}],
                [{"text": "📅 Своя дата", "callback_data": "adm_rep_date"},
                 {"text": "🗄 Всё время",  "callback_data": "adm_rep_all"}],
                [{"text": "« Назад", "callback_data": "adm_sec_analytics"}],
            ]},
        )

    elif data == "adm_rep_date":
        _pending_report_date[chat_id] = message_id
        try:
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={"chat_id": chat_id,
                      "text": "📅 С какой даты считать отчёт?\n"
                              "Формат: `26.07` или `26.07.2026`\n"
                              "Возьму всё, что есть с этой даты по сейчас.",
                      "parse_mode": "Markdown"},
                timeout=10,
            )
        except Exception as e:
            log.warning(f"report date prompt failed: {e}")

    elif data in ("adm_rep_7", "adm_rep_30", "adm_rep_all"):
        _answer_callback(callback_id, "Собираю отчёт…")
        _since, _label = {
            "adm_rep_7":   (time.time() - 7 * 86400,  "последние 7 дней"),
            "adm_rep_30":  (time.time() - 30 * 86400, "последние 30 дней"),
            "adm_rep_all": (0.0, "всё время"),
        }[data]
        _build_and_send_report(chat_id, message_id, _since, _label)

    elif data == "adm_open":
        try:
            sigs = get_open_signals()
            if not sigs:
                txt = "📋 *Открытые сделки*\n\nНет активных позиций."
            else:
                lines = ["📋 *Открытые сделки*\n"]
                for s in sigs:
                    lines.append(_format_open_signal(s))
                txt = "\n\n".join(lines)
        except Exception as e:
            txt = f"Ошибка: {e}"
        _edit_message(chat_id, message_id, txt)

    elif data == "adm_blocks":
        try:
            blocks = get_active_symbol_blocks()
            if not blocks:
                txt = "🚫 *Авто-блок*\n\nЗаблокированных тикеров нет."
                _edit_message(chat_id, message_id, txt)
            else:
                import time as _t
                lines = ["🚫 *Авто-блок*\n"]
                keyboard_rows = []
                for b in blocks:
                    until = datetime.fromtimestamp(b["blocked_until"], tz=_riga_tz()).strftime("%d.%m %H:%M")
                    lines.append(f"• *{_disp_sym(b['symbol'])}* до {until}\n  _{b['reason']}_")
                    keyboard_rows.append([{
                        "text": f"✅ Разблокировать {_disp_sym(b['symbol'])}",
                        "callback_data": f"adm_unblock_{b['symbol']}",
                    }])
                # add back-row with main buttons
                keyboard_rows.append([
                    {"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}
                ])
                _edit_with_keyboard(chat_id, message_id, "\n".join(lines), keyboard_rows)
        except Exception as e:
            _edit_message(chat_id, message_id, f"Ошибка: {e}")

    elif data.startswith("adm_unblock_"):
        symbol = data[len("adm_unblock_"):]
        try:
            unblock_symbol(symbol)
            txt = f"✅ *{_disp_sym(symbol)}* разблокирована.\n\nНажми 🚫 Авто-блок чтобы обновить список."
        except Exception as e:
            txt = f"Ошибка разблокировки: {e}"
        _edit_message(chat_id, message_id, txt)

    elif data == "adm_top" or data.startswith("adm_top_d"):
        try:
            _now_riga = datetime.now(_riga_tz())
            _midnight = _now_riga.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
            period_map = {
                "adm_top":    (30, None,      "30д"),
                "adm_top_d0": (30, _midnight, "сегодня"),
                "adm_top_d7": (7,  None,      "7д"),
                "adm_top_d30":(30, None,      "30д"),
            }
            days, since_ts, label = period_map.get(data, (30, None, "30д"))
            perfs = get_symbols_performance(days=days, since_ts=since_ts)
            top = [p for p in perfs if p["total_r"] > 0][:8]
            if not top:
                txt = f"🏆 *Топ тикеров ({label})*\n\nНет прибыльных тикеров с данными."
            else:
                lines = [f"🏆 *Топ тикеров ({label})*\n"]
                for i, p in enumerate(top, 1):
                    lines.append(
                        f"{i}. *{_disp_sym(p['symbol'])}*  {p['total_r']:+.2f}R  "
                        f"win {p['win_rate']}%  ({p['trades']} сд)"
                    )
                txt = "\n".join(lines)
            period_kb = [[
                {"text": "📅 Сегодня", "callback_data": "adm_top_d0"},
                {"text": "📅 7 дней",  "callback_data": "adm_top_d7"},
                {"text": "📅 30 дней", "callback_data": "adm_top_d30"},
            ], [{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}]]
            _edit_with_keyboard(chat_id, message_id, txt, period_kb)
        except Exception as e:
            _edit_message(chat_id, message_id, f"Ошибка: {e}")

    elif data == "adm_worst" or data.startswith("adm_worst_d"):
        try:
            _now_riga = datetime.now(_riga_tz())
            _midnight = _now_riga.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
            period_map = {
                "adm_worst":    (30, None,      "30д"),
                "adm_worst_d0": (30, _midnight, "сегодня"),
                "adm_worst_d7": (7,  None,      "7д"),
                "adm_worst_d30":(30, None,      "30д"),
            }
            days, since_ts, label = period_map.get(data, (30, None, "30д"))
            perfs = get_symbols_performance(days=days, since_ts=since_ts)
            worst = [p for p in reversed(perfs) if p["trades"] >= 1 and p["total_r"] < 0][:8]
            if not worst:
                txt = f"💀 *Худшие тикеры ({label})*\n\nНедостаточно данных или убытков нет."
            else:
                lines = [f"💀 *Худшие тикеры ({label})*\n"]
                for i, p in enumerate(worst, 1):
                    lines.append(
                        f"{i}. *{_disp_sym(p['symbol'])}*  {p['total_r']:+.2f}R  "
                        f"win {p['win_rate']}%  ({p['trades']} сд)"
                    )
                txt = "\n".join(lines)
            period_kb = [[
                {"text": "📅 Сегодня", "callback_data": "adm_worst_d0"},
                {"text": "📅 7 дней",  "callback_data": "adm_worst_d7"},
                {"text": "📅 30 дней", "callback_data": "adm_worst_d30"},
            ], [{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}]]
            _edit_with_keyboard(chat_id, message_id, txt, period_kb)
        except Exception as e:
            _edit_message(chat_id, message_id, f"Ошибка: {e}")

    elif data == "adm_users" or data == "adm_users_p0":
        _render_users_page(chat_id, message_id, 0)

    elif data.startswith("adm_users_p"):
        try:
            page = int(data[len("adm_users_p"):])
        except ValueError:
            page = 0
        _render_users_page(chat_id, message_id, page)

    elif data.startswith("adm_users_q_"):
        # Format: adm_users_q_{query}_p{N}
        rest = data[len("adm_users_q_"):]
        try:
            q_part, p_part = rest.rsplit("_p", 1)
            page = int(p_part)
        except ValueError:
            q_part, page = rest, 0
        _render_users_page(chat_id, message_id, page, query=q_part)

    elif data == "adm_users_search":
        _pending_users_search[chat_id] = True
        try:
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": "🔍 Введи @ник или Telegram ID для поиска:",
                    "parse_mode": "Markdown",
                },
                timeout=10,
            )
        except Exception as e:
            log.warning(f"users_search prompt failed: {e}")

    elif data == "adm_admins":
        try:
            dynamic  = get_dynamic_admins()
            mods     = [a for a in dynamic if a.get("role") == "moderator"]
            fulls    = [a for a in dynamic if a.get("role") != "moderator"]
            lines = ["👮 *Управление админами*\n"]
            lines.append("🔒 *Супер-админы (config):*")
            for aid in sorted(ADMIN_IDS):
                lines.append(f"  `{aid}`")
            if fulls:
                lines.append("\n➕ *Добавленные админы:*")
                for a in fulls:
                    fn   = a.get("first_name") or ""
                    un   = f" @{a['username']}" if a.get("username") else ""
                    lines.append(f"  • {fn}{un} `{a['user_id']}`")
            if mods:
                lines.append("\n🛡 *Модераторы:*")
                for a in mods:
                    fn   = a.get("first_name") or ""
                    un   = f" @{a['username']}" if a.get("username") else ""
                    lines.append(f"  • {fn}{un} `{a['user_id']}`")
            if not fulls and not mods:
                lines.append("\n_Добавленных админов/модераторов нет._")

            kb_rows = []
            if _is_super_admin(user_id):
                for a in dynamic:
                    label = a.get("first_name") or str(a["user_id"])
                    kb_rows.append([{
                        "text": f"❌ Удалить {label}",
                        "callback_data": f"adm_rm_admin_{a['user_id']}",
                    }])
                kb_rows.append([{
                    "text": "➕ Добавить администратора",
                    "callback_data": "adm_add_admin",
                }])
                kb_rows.append([{
                    "text": "➕ Добавить модератора",
                    "callback_data": "adm_add_moderator",
                }])
            kb_rows.append([{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}])
            _edit_with_keyboard(chat_id, message_id, "\n".join(lines), kb_rows)
        except Exception as e:
            _edit_message(chat_id, message_id, f"Ошибка: {e}")

    elif data.startswith("adm_rm_admin_"):
        if not _is_super_admin(user_id):
            _edit_message(chat_id, message_id, "⛔ Только супер-администратор может удалять.")
            return
        try:
            rm_id = int(data[len("adm_rm_admin_"):])
            remove_dynamic_admin(rm_id)
            txt = f"✅ Удалено: `{rm_id}`.\n\nНажми 👮 Админы чтобы обновить список."
        except Exception as e:
            txt = f"Ошибка удаления: {e}"
        _edit_message(chat_id, message_id, txt)

    elif data in ("adm_add_admin", "adm_add_moderator"):
        if not _is_super_admin(user_id):
            _edit_message(chat_id, message_id, "⛔ Только супер-администратор может добавлять.")
            return
        role = "moderator" if data == "adm_add_moderator" else "admin"
        _pending_add_admin[chat_id] = role
        label = "модератора" if role == "moderator" else "администратора"
        try:
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": f"Отправь *Telegram ID* нового {label}.\nПример: `123456789`",
                    "parse_mode": "Markdown",
                },
                timeout=10,
            )
        except Exception as e:
            log.warning(f"add_admin prompt failed: {e}")

    elif data == "adm_autotrade":
        try:
            rows = at_all_allowed()
            lines = ["🤖 *Автотрейдинг — доступ*\n"]
            if rows:
                for r in rows:
                    u_info = get_user_by_id(r["user_id"]) or {}
                    un = f"@{u_info['username']}" if u_info.get("username") else ""
                    st = "🟢 активен" if r.get("active") else ("🟡 ждёт настройки" if r.get("allowed") else "⚪")
                    lines.append(f"• {un} `{r['user_id']}` — {st}")
            else:
                lines.append("_Никто не добавлен._")
            if not keystore_ready():
                lines.append("\n⚠️ *AUTOTRADE\\_ENC\\_KEY не настроен* — подключение ключей не заработает.")
            kb_rows = []
            for r in rows:
                if r.get("allowed"):
                    kb_rows.append([{
                        "text": f"❌ Убрать {r['user_id']}",
                        "callback_data": f"adm_at_rm_{r['user_id']}",
                    }])
            kb_rows.append([{"text": "➕ Добавить в автотрейдинг", "callback_data": "adm_at_add"}])
            kb_rows.append([{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}])
            _edit_with_keyboard(chat_id, message_id, "\n".join(lines), kb_rows)
        except Exception as e:
            _edit_message(chat_id, message_id, f"Ошибка: {e}")

    elif data == "adm_at_add":
        _pending_add_autotrade[chat_id] = True
        try:
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": "Отправь *Telegram ID* пользователя для автотрейдинга.\nПример: `123456789`",
                    "parse_mode": "Markdown",
                },
                timeout=10,
            )
        except Exception as e:
            log.warning(f"at_add prompt failed: {e}")

    elif data.startswith("adm_at_rm_"):
        try:
            rm_id = int(data[len("adm_at_rm_"):])
            if at_remove(rm_id):
                txt = (f"✅ Пользователь `{rm_id}` убран из автотрейдинга.\n"
                       "API-ключи удалены из базы.")
                try:
                    autotrader._dm(rm_id, "🤖 Автотрейдинг отключён администратором. "
                                          f"Вопросы — `{AUTOTRADE_CONTACT}`.")
                except Exception:
                    pass
            else:
                txt = ("⚠️ У пользователя есть открытые позиции или незавершённые входы. "
                       "Доступ и ключи сохранены для сопровождения. "
                       "Повтори удаление после закрытия сделок.")
        except Exception as e:
            txt = f"Ошибка: {e}"
        _edit_message(chat_id, message_id, txt)

    elif data == "adm_deals" or data == "adm_deals_p0":
        _render_deals_page(chat_id, message_id, 0)

    elif data.startswith("adm_deals_p"):
        try:
            page = int(data[len("adm_deals_p"):])
        except ValueError:
            page = 0
        _render_deals_page(chat_id, message_id, page)

    elif data == "adm_deals_search":
        _render_deals_symbol_picker(chat_id, message_id)

    elif data.startswith("adm_dsym_"):
        # Format: adm_dsym_{SYMBOL}_p{N}
        rest = data[len("adm_dsym_"):]
        try:
            sym_part, page_part = rest.rsplit("_p", 1)
            page = int(page_part)
        except ValueError:
            sym_part, page = rest, 0
        _render_deals_page(chat_id, message_id, page, symbol=sym_part)

    elif data.startswith("adm_del_sig_"):
        try:
            sig_id = int(data[len("adm_del_sig_"):])
            delete_signal(sig_id)
        except Exception as e:
            log.warning(f"delete signal failed: {e}")
        # Refresh the deals list so the deleted row disappears in place
        _render_deals_page(chat_id, message_id, 0)

    elif data == "adm_manblock":
        _render_manual_block_panel(chat_id, message_id)

    elif data.startswith("adm_mb_block_"):
        symbol = data[len("adm_mb_block_"):]
        try:
            set_symbol_block(symbol, days=1, reason="Manual block by admin")
            _answer_callback(callback_id, f"🚫 {_disp_sym(symbol)} заблокирована на 24ч")
        except Exception as e:
            _answer_callback(callback_id, f"Ошибка: {e}")
        _render_manual_block_panel(chat_id, message_id)

    elif data.startswith("adm_mb_unblock_"):
        symbol = data[len("adm_mb_unblock_"):]
        try:
            unblock_symbol(symbol)
            _answer_callback(callback_id, f"✅ {_disp_sym(symbol)} разблокирована")
        except Exception as e:
            _answer_callback(callback_id, f"Ошибка: {e}")
        _render_manual_block_panel(chat_id, message_id)

    elif data == "adm_mb_input":
        _pending_block_chat[chat_id] = 1  # days
        try:
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": (
                        "Введи тикер акции для блокировки на 24ч.\n"
                        "Пример: `BTCUSDC` или `BTC`"
                    ),
                    "parse_mode": "Markdown",
                },
                timeout=10,
            )
        except Exception as e:
            log.warning(f"adm_mb_input prompt failed: {e}")

    elif data == "adm_health":
        # The button existed with no handler at all, so pressing it did nothing.
        # It now reports what the paper strategy actually depends on: the venue
        # instrument list, the candle feed, the database, and the last scan.
        import time as _t
        lines_h = ["🩺 *Проверка сервисов*", ""]
        try:
            inst = get_xperp_instruments()
            audited = (NATIVE_XPERP_SYMBOLS if NATIVE_XPERP_SHADOW_ENABLED
                       else AUDITED_SYMBOLS)
            covered = sorted(x for x in audited if x[:-4] in set(inst))
            lines_h.append(f"✅ X-Perp: инструментов {len(inst)}, "
                           f"из нашего списка доступно {len(covered)}/{len(audited)}")
            missing = [x for x in audited if x[:-4] not in set(inst)]
            if missing:
                lines_h.append(f"   ⚠️ нет инструмента: {', '.join(x[:-4] for x in missing[:8])}")
        except Exception as exc:
            lines_h.append(f"❌ X-Perp недоступен: {exc}")
        try:
            probe_symbol = "SOXSUSDT" if NATIVE_XPERP_SHADOW_ENABLED else "QQQUSDT"
            probe = get_klines_xperp(probe_symbol, limit=5)
            label = probe_symbol[:-4]
            lines_h.append(f"✅ Свечи {label}: получены" if probe
                           else f"❌ Свечи {label}: пусто")
        except Exception as exc:
            lines_h.append(f"❌ Свечи X-Perp: {exc}")
        try:
            open_n = len(get_open_signals())
            lines_h.append(f"✅ База: открытых paper-сделок {open_n}")
        except Exception as exc:
            lines_h.append(f"❌ База: {exc}")
        st = _last_scan_stats
        if st["ts"] > 0:
            lines_h.append(f"✅ Последний скан: {int((_t.time() - st['ts']) / 60)} мин назад, "
                           f"тикеров {st['coins']}, сигналов {st['setups']}")
        else:
            lines_h.append("⏳ Скан ещё не отработал в этом процессе")
        lines_h.append("")
        lines_h.append(f"Профиль: `{_active_strategy_label()}` ({STOCK_VENUE_FILTER_MODE})")
        lines_h.append(f"Исполнение: {_execution_state_text()}")
        _edit_admin_text(chat_id, message_id, chr(10).join(lines_h), _kb_settings())

    elif data == "adm_setups_date":
        _pending_setups_date[chat_id] = message_id
        try:
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": "📅 Введи дату в формате ДД.ММ или ДД.ММ.ГГГГ\nПример: `10.06` или `10.06.2026`",
                    "parse_mode": "Markdown",
                },
                timeout=10,
            )
        except Exception as e:
            log.warning(f"setups_date prompt failed: {e}")

    elif data == "adm_back":
        _admin_section.pop(chat_id, None)
        _edit_admin_text(chat_id, message_id, "🛠 *TUSA Admin Panel*\nВыбери раздел:", _ADMIN_KEYBOARD)

    elif data == "adm_open_new":
        # Sent after user-search results (new message, no message_id to edit) — open fresh panel
        _send_keyboard(chat_id, "🛠 *TUSA Admin Panel*\nВыбери раздел:")


_SETUPS_PER_PAGE = 10


def _setups_kb(chat_id, date_str: str, page: int, total_pages: int) -> list:
    """Nav keyboard for the paginated setup history."""
    nav = []
    if page > 0:
        nav.append({"text": "◀️", "callback_data": f"adm_setups_pg_{date_str}_{page - 1}"})
    if page < total_pages - 1:
        nav.append({"text": "▶️", "callback_data": f"adm_setups_pg_{date_str}_{page + 1}"})
    kb_rows = []
    if nav:
        kb_rows.append(nav)
    kb_rows.append([
        {"text": "📅 Другая дата", "callback_data": "adm_setups_date"},
        {"text": "« Назад",        "callback_data": _sec_back_cb(chat_id)},
    ])
    return kb_rows


def _format_setups_page(rows: list, date_str: str, page: int = 0,
                        per: int = _SETUPS_PER_PAGE) -> tuple:
    """Render one page of setup_log rows. Returns (text, total_pages)."""
    _riga = _riga_tz()
    if not rows:
        return f"🔍 *История сетапов за {date_str}*\n\nНет сетапов за эту дату.", 1

    total = len(rows)
    total_pages = (total + per - 1) // per
    page = max(0, min(page, total_pages - 1))
    page_rows = rows[page * per:(page + 1) * per]

    lines = [f"🔍 *История сетапов за {date_str}* — {total} шт. "
             f"(стр. {page + 1}/{total_pages})\n"]
    for r in page_rows:
        ts_str = datetime.fromtimestamp(r["ts"], tz=_riga).strftime("%H:%M")
        sym    = r.get("symbol", "?")
        direct = r.get("direction", "?")
        entry  = r.get("entry_price")
        tp1    = r.get("tp1")
        tp2    = r.get("tp2")
        dec    = r.get("decision") or "NO TRADE"
        conf   = r.get("confidence") or ""
        risk   = r.get("risk_score")
        reason = r.get("reason") or ""
        sent   = r.get("sent", 0)

        dir_icon = "📈" if direct == "LONG" else "📉"
        dec_icon = "✅" if dec in ("LONG", "SHORT") else "❌"
        sent_icon = "📤 отправлен" if sent else "🚫 отклонён"

        def _px(v):
            if v is None: return "?"
            return f"{v:,.0f}" if v >= 100 else f"{v:.4g}"

        entry_s = _px(entry)
        tp1_s   = _px(tp1)
        tp2_s   = _px(tp2)
        risk_s  = f" R{risk}" if risk is not None else ""
        conf_s  = f" {conf}" if conf else ""
        reason_safe  = (reason.replace("_", "\\_").replace("*", "\\*")
                              .replace("`", "\\`").replace("[", "\\["))[:60]
        reason_short = (reason_safe + "…") if len(reason) > 60 else reason_safe

        lines.append(
            f"{ts_str} {dir_icon} *{_disp_sym(sym)}* {direct}\n"
            f"  Вход: `{entry_s}` · TP1: `{tp1_s}` · TP2: `{tp2_s}`\n"
            f"  {dec_icon} Клод: {dec}{conf_s}{risk_s} — {sent_icon}\n"
            + (f"  _{reason_short}_\n" if reason_short else "")
        )

    return "\n".join(lines), total_pages


def _num(s):
    """Parse FF numeric string ('0.3%', '187K', '<0.1') → float or None."""
    if not s:
        return None
    t = s.strip().replace(",", "").replace("%", "").replace("<", "").replace(">", "")
    mult = 1.0
    if t and t[-1] in ("K", "k"):
        mult, t = 1e3, t[:-1]
    elif t and t[-1] in ("M", "m"):
        mult, t = 1e6, t[:-1]
    elif t and t[-1] in ("B", "b"):
        mult, t = 1e9, t[:-1]
    try:
        return float(t) * mult
    except Exception:
        return None


# (keyword substring, RU title, short RU explanation) — first match wins,
# so put more specific phrases before generic ones.
_RU_EVENTS = [
    ("ism manufacturing prices", "Цены в промышленности (ISM)",
     "ценовое давление у производителей — сигнал по инфляции"),
    ("ism manufacturing", "Деловая активность в промышленности (ISM)",
     "настроения производителей; выше 50 = рост экономики"),
    ("ism services", "Деловая активность в услугах (ISM)",
     "настроения в секторе услуг; выше 50 = рост"),
    ("non-farm", "Занятость вне сельского хозяйства (NFP)",
     "ключевой отчёт по рынку труда США"),
    ("nonfarm", "Занятость вне сельского хозяйства (NFP)",
     "ключевой отчёт по рынку труда США"),
    ("adp", "Занятость в частном секторе (ADP)",
     "предвестник NFP по найму в частном секторе"),
    ("unemployment rate", "Уровень безработицы", "доля безработных"),
    ("unemployment claims", "Заявки на пособие по безработице",
     "число новых заявок за неделю"),
    ("jobless claims", "Заявки на пособие по безработице",
     "число новых заявок за неделю"),
    ("core cpi", "Базовая инфляция (Core CPI)",
     "рост цен без еды и энергии"),
    ("cpi", "Инфляция (CPI)", "рост потребительских цен"),
    ("core ppi", "Базовые цены производителей (Core PPI)", "оптовая инфляция"),
    ("ppi", "Цены производителей (PPI)", "оптовая инфляция"),
    ("core pce", "Базовый PCE", "любимый показатель инфляции ФРС"),
    ("pce", "Расходы на личное потребление (PCE)", "инфляция и траты"),
    ("retail sales", "Розничные продажи", "потребительский спрос"),
    ("gdp", "ВВП", "темп роста экономики"),
    ("federal funds rate", "Решение ФРС по ставке",
     "главное событие — ставка ФРС"),
    ("interest rate decision", "Решение по процентной ставке",
     "уровень ключевой ставки"),
    ("fomc statement", "Заявление ФРС", "сопроводительный текст к ставке"),
    ("fomc meeting minutes", "Протокол заседания ФРС",
     "детали обсуждения ставки"),
    ("fomc economic projections", "Экономические прогнозы ФРС",
     "ожидания ФРС по ставке и инфляции"),
    ("powell", "Выступление главы ФРС Пауэлла",
     "намёки на курс по ставке"),
    ("bailey", "Выступление главы Банка Англии",
     "намёки на курс по ставке"),
    ("lagarde", "Выступление главы ЕЦБ", "намёки на курс по ставке"),
    ("fomc member", "Выступление члена ФРС", "намёки на курс по ставке"),
    ("fed chair", "Выступление главы ФРС", "намёки на курс по ставке"),
    ("member", "Выступление представителя ЦБ", "намёки на курс по ставке"),
    ("speaks", "Выступление представителя ЦБ", "намёки на курс по ставке"),
    ("consumer confidence", "Индекс доверия потребителей",
     "настроения покупателей"),
    ("consumer sentiment", "Индекс настроений потребителей",
     "настроения покупателей"),
    ("durable goods", "Заказы на товары длительного пользования",
     "спрос на дорогие товары"),
    ("trade balance", "Торговый баланс", "экспорт минус импорт"),
    ("building permits", "Разрешения на строительство",
     "активность в недвижимости"),
    ("crude oil inventories", "Запасы нефти", "влияет на цену нефти"),
    ("manufacturing pmi", "PMI в промышленности",
     "деловая активность; выше 50 = рост"),
    ("services pmi", "PMI в услугах", "деловая активность; выше 50 = рост"),
    ("flash manufacturing pmi", "Предв. PMI в промышленности",
     "ранняя оценка деловой активности"),
    ("flash services pmi", "Предв. PMI в услугах",
     "ранняя оценка деловой активности"),
    ("pmi", "Индекс деловой активности (PMI)",
     "выше 50 = рост, ниже = спад"),
    ("bank holiday", "Банковский выходной", "биржи/банки закрыты"),
]


def _ru_event(title: str):
    """Map an English FF title → (ru_title, ru_note). Falls back to original."""
    low = title.lower()
    for kw, ru, note in _RU_EVENTS:
        if kw in low:
            return ru, note
    return title, ""


# Market impact one-liners shown after actual result (better / worse than forecast).
# Tuple: (note_if_better, note_if_worse)
_MARKET_NOTES: dict = {
    "core cpi":        ("Базовая инфляция выше → ФРС не снижает ставку → крипта ↓",
                        "Базовая инфляция ниже → ФРС ближе к снижению → крипта ↑"),
    "cpi":             ("Инфляция выше ожиданий → ФРС жёстче → крипта/акции ↓",
                        "Инфляция ниже ожиданий → путь к снижению ставки → крипта ↑"),
    "core ppi":        ("Оптовая инфляция выше → давление сохраняется → осторожно",
                        "Оптовая инфляция ниже → хороший сигнал для рынков"),
    "ppi":             ("Цены производителей выше → инфляционное давление → крипта ↓",
                        "Цены производителей ниже → меньше инфляции → позитив"),
    "core pce":        ("PCE выше → ФРС не спешит со снижением → риски для крипты",
                        "PCE ниже → снижение ставки ближе → позитив для крипты"),
    "pce":             ("Расходы выше ожиданий → инфляционное давление",
                        "Расходы ниже → потребитель экономит → осторожно"),
    "non-farm":        ("Рынок труда силён → доллар ↑, крипта под давлением",
                        "Занятость слабее → доллар ↓, позитив для крипты"),
    "nonfarm":         ("Рынок труда силён → доллар ↑, крипта под давлением",
                        "Занятость слабее → доллар ↓, позитив для крипты"),
    "adp":             ("Частный найм активен → рынок труда силён → доллар ↑",
                        "Частный найм слабее → сигнал охлаждения экономики"),
    "unemployment rate": ("Безработица выше → экономика охлаждается",
                          "Безработица ниже → сильный рынок труда → доллар ↑"),
    "unemployment":    ("Заявки выросли → рынок труда слабеет",
                        "Заявки упали → рынок труда устойчив"),
    "jobless":         ("Заявки выросли → рынок труда слабеет",
                        "Заявки упали → рынок труда устойчив"),
    "gdp":             ("ВВП выше ожиданий → экономика сильнее → доллар ↑",
                        "ВВП ниже ожиданий → риски замедления → осторожно"),
    "retail sales":    ("Потребитель тратит больше → рост экономики",
                        "Розничные продажи слабее → потребитель экономит"),
    "federal funds":   ("Ставка выше ожиданий → доллар ↑, крипта ↓",
                        "Ставка ниже ожиданий → доллар ↓, крипта ↑"),
    "interest rate":   ("Ставка выше ожиданий → доллар ↑, крипта ↓",
                        "Ставка ниже ожиданий → доллар ↓, крипта ↑"),
    "ism manufacturing": ("Промышленность растёт → позитив для экономики",
                          "Промышленность сокращается → риски рецессии"),
    "ism services":    ("Сектор услуг растёт → позитив",
                        "Сектор услуг замедляется → осторожно"),
    "manufacturing pmi": ("Промышленность выше 50 → рост → позитив",
                          "Промышленность ниже 50 → сжатие → осторожно"),
    "services pmi":    ("Услуги выше 50 → рост экономики",
                        "Услуги ниже 50 → замедление"),
    "consumer confidence": ("Потребители оптимистичны → рост трат → позитив",
                            "Потребители пессимистичны → спад трат → осторожно"),
    "durable goods":   ("Спрос на товары высок → экономика активна",
                        "Спрос на товары слаб → инвестиции снижаются"),
}


def _market_note(event_title: str, is_better: bool) -> str:
    """Brief market impact note for a past event. Empty string if unknown."""
    low = event_title.lower()
    for kw, (note_b, note_w) in _MARKET_NOTES.items():
        if kw in low:
            return note_b if is_better else note_w
    return ""


# Market digest cache — get_daily_digest() hits Groq + RSS, cache 30 min so
# repeated button presses don't spam the API.
_digest_cache = {"at": 0.0, "items": []}


def _cached_digest() -> list:
    import time as _t
    now = _t.time()
    if now - _digest_cache["at"] > 1800:
        try:
            _digest_cache["items"] = get_daily_digest().get("items", [])
        except Exception:
            pass
        _digest_cache["at"] = now
    return _digest_cache["items"]


def _riga_tz():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo("Europe/Riga")
    except Exception:
        from datetime import timezone as _tz, timedelta as _td
        return _tz(_td(hours=3))


def _result_margin_for_user(user_id: int) -> tuple[float, bool]:
    """Client-selected margin share, or the documented 3% paper example."""
    try:
        row = at_get(user_id) or {}
        if row.get("size_mode") == "percent":
            value = float(row.get("size_value") or 0)
            if 1 <= value <= 10:
                return value, True
    except (TypeError, ValueError):
        pass
    return 3.0, False


def _paper_results_text(user_id: int) -> str:
    margin_pct, configured = _result_margin_for_user(user_id)
    now = datetime.now(_riga_tz())
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    kwargs = {"margin_pct": margin_pct, "leverage": AUTOTRADE_LEVERAGE}
    today = get_stats(since_ts=midnight, **kwargs)
    week = get_stats(days=7, **kwargs)
    month = get_stats(days=30, **kwargs)
    text = format_results_message(
        today, week, month, _riga_tz(), margin_pct, AUTOTRADE_LEVERAGE,
        configured=configured)
    return text + "\n\n" + _stock_filter_results()


def _send_paper_results(chat_id: int, user_id: int) -> None:
    text = _paper_results_text(user_id)
    connection = at_get(user_id) if chat_id == user_id else None
    if connection and connection.get("allowed") and connection.get("api_key_enc"):
        _at_reply_kb(chat_id, text, [[{
            "text": "💵 Реальные результаты OKX", "callback_data": "at_closed_results",
        }]])
    else:
        _reply(chat_id, text)


def _format_day_news() -> str:
    """'📰 Новости на сегодня' — economic calendar + market headlines, ≤10 total."""
    RIGA = _riga_tz()

    data   = get_day_events(max_events=10)
    events = data["events"]
    d      = data["date"]
    crypto = _cached_digest()                      # ≤5 AI-picked market headlines

    # Budget: ≤10 total. Reserve up to 4 slots for headlines, grow if calendar small.
    n_crypto = min(len(crypto), 4)
    n_macro  = min(len(events), 10 - n_crypto)
    n_crypto = min(len(crypto), 10 - n_macro)
    events, crypto = events[:n_macro], crypto[:n_crypto]

    header = f"📰 *Новости на сегодня* ({d.strftime('%d.%m')})"
    if data["weekend_rolled"]:
        header += "\n_Выходной — календарь на понедельник._"
    lines = [header]

    # ── Economic calendar ──
    if events:
        lines.append("\n🗓 *Экономический календарь*")
        for e in events:
            flag = "🔴" if e["impact"] == "high" else "🟡"
            when = ("весь день" if e["all_day"] or not e["when_utc"]
                    else e["when_utc"].astimezone(RIGA).strftime("%H:%M по Риге"))
            cc       = f"{e['country']} " if e["country"] else ""
            ru, note = _ru_event(e["title"])
            lines.append(f"{flag} *{cc}{ru}* — {when}")
            if note:
                lines.append(f"   📖 {note}")
            f_, p_, a_ = e["forecast"], e["previous"], e["actual"]
            extra_prev = f" / пред {p_}" if p_ else ""
            if e["passed"] and a_:
                # Event passed AND actual value published
                af, ff = _num(a_), _num(f_)
                if af is not None and ff is not None:
                    is_better = af > ff
                    tag = ("📈 лучше прогноза" if is_better else
                           "📉 хуже прогноза"  if af < ff else "➡️ по прогнозу")
                else:
                    is_better = None
                    tag = "✅ вышло"
                lines.append(f"   факт *{a_}* / прогноз {f_ or '—'}{extra_prev} → {tag}")
                if is_better is not None:
                    impact = _market_note(e["title"], is_better)
                    if impact:
                        lines.append(f"   💡 _{impact}_")
            elif e["passed"]:
                # Event passed but actual not published yet
                lines.append(f"   ✅ прошло · прогноз {f_ or '—'}{extra_prev} · _факт не опубликован_")
            else:
                # Upcoming event
                lines.append(f"   🔮 прогноз {f_ or '—'}{extra_prev}")

    # ── Market headlines ──
    if crypto:
        dir_emoji = {"BULLISH": "📈", "BEARISH": "📉", "NEUTRAL": "➡️"}
        lines.append("\n📊 *Новости рынка*")
        for it in crypto:
            em = dir_emoji.get(it.get("direction", "NEUTRAL"), "➡️")
            lines.append(f"{em} *{it.get('title', '')}*")
            expl = it.get("explanation", "")
            if expl:
                lines.append(f"   {expl}")

    if not events and not crypto:
        return header + "\n\nВажных событий и новостей нет. Спокойно 🌤"

    lines.append("\n🔴 высокая важность  🟡 средняя")
    return "\n".join(lines)


# ── Telegram webhook — handles incoming messages ──────────────────────────────
# ── Autotrade onboarding (DM dialog) ──────────────────────────────────────────

def _at_delete_msg(chat_id: int, message_id: int):
    """Delete a user's message that contains a secret (API key / passphrase)."""
    try:
        _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/deleteMessage",
            json={"chat_id": chat_id, "message_id": message_id},
            timeout=5,
        )
    except Exception as e:
        log.warning(f"_at_delete_msg failed: {e}")


def _at_reply_kb(chat_id: int, text: str, kb_rows: list):
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown",
               "reply_markup": {"inline_keyboard": kb_rows}}
    if telegram_webhook_reply.queue("sendMessage", payload, priority=2):
        return
    try:
        _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json=payload,
            timeout=10,
        )
    except Exception as exc:
        log.warning("_at_reply_kb failed (%s)", type(exc).__name__)


def _at_margin_preview(balance: float, pct: float) -> str:
    margin = balance * pct / 100
    return f"маржа ${margin:.2f}, позиция ≈ ${margin * AUTOTRADE_LEVERAGE:.2f}"


def _at_ask_size(chat_id: int, balance: float, resize: bool = False):
    """Ask for the percentage of the current balance used as margin."""
    prefix = "resize_" if resize else "size_"
    _at_onboarding[chat_id]["step"] = prefix + "percent"
    examples = ""
    if balance and math.isfinite(balance) and balance > 0:
        examples = (f"💰 Последний известный баланс *${balance:.2f}*. Примеры при {AUTOTRADE_LEVERAGE}x\n"
                    f"3% — {_at_margin_preview(balance, 3)}\n"
                    f"5% — {_at_margin_preview(balance, 5)}\n\n")
    _reply(chat_id,
           examples + "Какой *процент депозита* использовать как маржу в каждой сделке?\n"
           "Отправь число от *1 до 10*.\n\n"
           "_Перед каждым входом бот пересчитает маржу по свежему балансу. "
           "Объём позиции зависит от шага контракта._")


def _at_show_menu(chat_id: int, u: dict, *, notice: str = ""):
    """Status panel for an onboarded (active or paused) autotrader."""
    pct = float(u.get("size_value") or 0) if u.get("size_mode") == "percent" else 0
    mode_str = f"{str(pct).removesuffix('.0')}% от текущего депозита" if 1 <= pct <= 10 else "не задан"
    bal = u.get("last_balance")
    balance_known = bal is not None and math.isfinite(bal) and bal >= 0
    bal_str = f"${bal:.2f}" if balance_known else "—"
    preview = (f"По последнему балансу {_at_margin_preview(bal, pct)}\n"
               if balance_known and bal > 0 and 1 <= pct <= 10 else "")
    state = "🟢 включено" if u.get("active") else "⏸ выключено"
    from src.autotrade_risk_status import risk_status_text
    reset_version = None
    try:
        risk_state = json.loads(get_bot_state(f"risk_guard:{chat_id}") or "{}")
        risk_line = risk_status_text(risk_state, now=time.time(),
                                     max_drawdown=autotrader.AUTOTRADE_MAX_DRAWDOWN)
        reset_version = autotrader.drawdown_reset_version(risk_state)
    except Exception:
        risk_line = "Проверка лимитов счёта: сохранённые данные недоступны."
    execution_line = _execution_state_text()
    import sqlite3
    from src.exit_execution import cash_status
    try:
        receipt_line = cash_status(chat_id, time.time())
    except (ValueError, KeyError, TypeError, ArithmeticError, sqlite3.Error):
        receipt_line = ""
    tp1_pct = float(u.get("tp1_close_pct") or 0)
    from src.tp1_plan import tp1_setting_label
    tp1_str = tp1_setting_label(u)
    skip_line = ""
    try:
        last_skip = json.loads(
            get_bot_state(f"autotrade_last_skip:{chat_id}") or "{}")
        if last_skip.get("reason"):
            age_min = max(0, int((time.time() - float(last_skip.get("ts") or 0)) / 60))
            symbol = str(last_skip.get("symbol") or "?").replace("USDT", "")
            direction = str(last_skip.get("direction") or "")
            skip_line = (f"\nПоследний пропуск ({age_min} мин назад): "
                         f"*{symbol} {direction}* — {last_skip['reason']}\n")
    except Exception as exc:
        log.warning("autotrade last-skip status unavailable for %s: %s", chat_id, exc)
    rows = [[{"text": ("⏸ Выключить" if u.get("active") else "▶️ Включить"),
              "callback_data": "at_toggle"}],
            [{"text": "⚙️ Изменить размер сделки", "callback_data": "at_resize"}],
            [{"text": f"🎯 % закрытия на TP1: {tp1_pct:.0f}%", "callback_data": "at_tp1pct"}],
            [{"text": "🎯 TP1: 50% / минимум лот", "callback_data": "at_tp1auto50"}],
            [{"text": "🔎 Проверить подключение OKX", "callback_data": "at_check_connection"}],
            [{"text": "🔑 Заменить API-ключи", "callback_data": "at_rekey"}]]
    if reset_version:
        rows.insert(0, [{"text": "🔓 Сбросить паузу по просадке", "callback_data": f"at_reset_dd:{reset_version}"}])
        risk_line += "\nПосле сброса просадка отсчитывается от свежего баланса OKX."
    header = "🤖 *Автотрейдинг*\n\n"
    if notice:
        header += f"{notice}\n\n"
    _at_reply_kb(chat_id,
                  header + f"Подключение: {state}\nМаржа каждой сделки: *{mode_str}*\n{preview}"
                  f"Закрытие на TP1: *{tp1_str}*\n"
                  f"Исполнение стратегии: {execution_line}\n\n{risk_line}\n\n"
                  f"Баланс (посл. известный): {bal_str}\nПлечо: {AUTOTRADE_LEVERAGE}x, изолированная маржа"
                  f"{skip_line}\n\n{receipt_line}"
                  "_Обычный процент может округлиться до нуля. Режим «50% / минимум лот» "
                  "фиксирует допустимую часть; неделимую позицию — целиком на TP1. "
                  "Настройка действует на новые сделки с двумя целями. "
                  "По одной цели закрывается вся позиция._",
                  rows)


def _at_begin_keys(chat_id: int):
    """Start (or restart) the API-key part of onboarding."""
    _at_onboarding[chat_id] = {"step": "api_key", "data": {}}
    _reply(chat_id,
           "🔐 *Подключение OKX*\n\n"
           "Создай API-ключ на OKX: Профиль → API → *Торговля API*.\n"
           "Для подключения нужны *Чтение (Read)* и *Торговля (Trade)*.\n\n"
           "Шаг 1/3 — отправь *API Key*.\n"
           "_Сообщения с ключами я сразу удаляю из чата._")


def _at_handle_text(chat_id: int, user_id: int, text_raw: str, message_id: int) -> bool:
    """Autotrade onboarding step machine. Returns True if the message was consumed."""
    st = _at_onboarding.get(chat_id)
    if not st:
        return False
    step = st["step"]
    val  = text_raw.strip()

    # A command or a menu button aborts the dialog instead of being eaten as input
    if val.startswith("/") or val.lower() in (
        "🤖 автотрейдинг", "❓ помощь", "📋 открытые сделки",
        "📈 результаты", "📰 новости на сегодня", "🛠 админ панель",
    ):
        _at_onboarding.pop(chat_id, None)
        return False

    if step == "api_key":
        _at_delete_msg(chat_id, message_id)
        st["data"]["api_key"] = val
        st["step"] = "api_secret"
        _reply(chat_id, "Шаг 2/3 — отправь *Secret Key*.")
        return True

    if step == "api_secret":
        _at_delete_msg(chat_id, message_id)
        st["data"]["api_secret"] = val
        st["step"] = "passphrase"
        _reply(chat_id, "Шаг 3/3 — отправь *пасс-фразу* (passphrase), которую ты указал при создании ключа.")
        return True

    if step == "passphrase":
        _at_delete_msg(chat_id, message_id)
        st["data"]["passphrase"] = val
        _reply(chat_id, "⏳ Проверяю ключи на OKX...")
        creds = dict(st["data"])
        ok, balance = _okx_trade.get_balance(creds)
        if not ok:
            _at_onboarding.pop(chat_id, None)
            _reply(chat_id,
                   f"❌ Не получилось подключиться к OKX:\n`{balance}`\n\n"
                   f"Проверь ключи и нажми «🤖 Автотрейдинг» чтобы попробовать заново.")
            return True
        account_ok, account_check = _okx_trade.validate_autotrade_account(creds)
        if not account_ok:
            _at_onboarding.pop(chat_id, None)
            reason = str((account_check or {}).get("reason") or "config_unavailable")
            message = {
                "long_short_mode": (
                    "Аккаунт использует режим *Long/Short*. Закрой открытые "
                    "позиции и переключи режим позиций OKX на *Net* (односторонний)."),
                "trade_permission_missing": (
                    "У ключа нет права *Trade*. Создай новый ключ с правами "
                    "*Read + Trade*."),
            }.get(reason, "Не удалось проверить конфигурацию API-ключа OKX.")
            _reply(chat_id, f"❌ Ключи не сохранены.\n\n{message}")
            return True
        try:
            saved = at_set_keys(
                user_id, encrypt_secret(creds["api_key"]),
                encrypt_secret(creds["api_secret"]),
                encrypt_secret(creds["passphrase"]),
                account_key=_okx_trade.account_key(account_check))
            if not saved:
                _at_onboarding.pop(chat_id, None)
                _reply(chat_id, "❌ Ключи не сохранены. Сначала дождись закрытия "
                       "позиций и незавершённых входов со старыми ключами.")
                return True
            at_set_balance(user_id, balance)
        except Exception as e:
            _at_onboarding.pop(chat_id, None)
            log.warning(f"at_set_keys failed for {user_id}: {e}")
            _reply(chat_id, f"❌ Ошибка сохранения ключей. Напиши {AUTOTRADE_CONTACT}.")
            return True
        st["data"] = {}
        _reply(chat_id, "✅ Ключи работают и сохранены (в зашифрованном виде).")
        _at_ask_size(chat_id, balance)
        return True

    if step in ("size_percent", "resize_percent"):
        try:
            pct = float(val.replace(",", "."))
        except ValueError:
            _reply(chat_id, "Нужно число от 1 до 10. Например `2`.")
            return True
        if not (1 <= pct <= 10):
            _reply(chat_id, "Процент должен быть от *1 до 10*. Попробуй ещё раз.")
            return True
        at_set_mode(user_id, "percent", pct)
        _at_finish_size(chat_id, user_id, step, f"{str(pct).removesuffix('.0')}% от депозита")
        return True

    if step == "tp1pct":
        try:
            pct = float(val.replace(",", ".").rstrip("%"))
        except ValueError:
            _reply(chat_id, "Нужно число от 0 до 100. Например `0` или `50`.")
            return True
        if not (0 <= pct <= 100):
            _reply(chat_id, "Процент должен быть от *0 до 100*.")
            return True
        at_set_tp1_close_pct(user_id, pct)
        mode_str = st["data"].get("mode_str", "")
        _at_onboarding.pop(chat_id, None)
        _at_show_final_confirm(chat_id, mode_str, pct)
        return True

    if step == "tp1pct_change":
        try:
            pct = float(val.replace(",", ".").rstrip("%"))
        except ValueError:
            _reply(chat_id, "Нужно число от 0 до 100. Например `0` или `50`.")
            return True
        if not (0 <= pct <= 100):
            _reply(chat_id, "Процент должен быть от *0 до 100*.")
            return True
        at_set_tp1_close_pct(user_id, pct)
        _at_onboarding.pop(chat_id, None)
        label = "не закрывать (весь объём под трейлинг)" if pct <= 0 else f"{pct:.0f}% на TP1"
        _reply(chat_id, f"✅ Обновлено: {label}.")
        return True

    return False


def _at_finish_size(chat_id: int, user_id: int, step: str, mode_str: str):
    if step.startswith("resize_"):
        _at_onboarding.pop(chat_id, None)
        _reply(chat_id, f"✅ Размер сделки обновлён: *{mode_str}*.")
        return
    # First-time onboarding → ask the TP1 partial-close preference before
    # the final confirmation (default stays 0 = full position on trailing).
    _at_onboarding[chat_id] = {"step": "tp1pct", "data": {"mode_str": mode_str}}
    _reply(chat_id,
           "🎯 *Закрытие части позиции на TP1*\n\n"
           "По умолчанию стратегия держит ВСЮ позицию после TP1 и ведёт трейлинг-стопом "
           "(это провалидированный на бэктестах режим).\n\n"
           "Хочешь вместо этого закрывать часть позиции сразу на TP1? Напиши процент от "
           "*0 до 100* (0 = не закрывать, оставить всё под трейлинг; например `50` = "
           "закрыть половину на TP1, остаток — под трейлинг).")


def _at_show_final_confirm(chat_id: int, mode_str: str, tp1_pct: float):
    tp1_line = ("держим всю позицию, трейлинг с самого TP1" if tp1_pct <= 0
                else f"закрываем {tp1_pct:.0f}% на TP1, остаток — трейлинг")
    _at_reply_kb(chat_id,
                 f"⚠️ *Последний шаг*\n\n"
                 f"Бот будет *сам открывать реальные сделки* на твоём OKX:\n"
                 f"• маржа каждой сделки: *{mode_str}* (пересчёт перед входом)\n"
                 f"• плечо: 10x, изолированная маржа\n"
                 f"• TP1: {tp1_line}\n"
                 f"• стоп-лосс и тейки ставятся автоматически\n\n"
                 f"Торговля с плечом = риск потерять депозит. Включаем?",
                 [[{"text": "✅ Включить автотрейдинг", "callback_data": "at_confirm"},
                   {"text": "❌ Отмена", "callback_data": "at_cancel"}]])


def _at_handle_callback(cb_id: str, chat_id: int, user_id: int, data: str) -> bool:
    """Autotrade inline-button presses (user side). Returns True if handled."""
    if not data.startswith("at_"):
        return False
    u = at_get(user_id)
    if not u or not u.get("allowed"):
        _answer_callback(cb_id, "Нет доступа.")
        return True

    if data == "at_check_connection":
        if chat_id != user_id:
            _answer_callback(cb_id, "Проверка OKX доступна в личном чате.")
            return True
        if not u.get("api_key_enc"):
            _answer_callback(cb_id, "Подключи OKX в «Автотрейдинге».")
            return True
        from src.okx_connection_check import start_user_check
        started = start_user_check(user_id, u, lambda message: _reply(chat_id, message))
        _answer_callback(cb_id, "Проверяю подключение OKX." if started else "Проверка уже запущена.")
        return True

    if data == "at_closed_results":
        if chat_id != user_id:
            _answer_callback(cb_id, "Результаты OKX доступны в личном чате.")
            return True
        if not u.get("api_key_enc"):
            _answer_callback(cb_id, "Подключи OKX в «Автотрейдинге».")
            return True
        from src.okx_closed_pnl import start_user_report
        started = start_user_report(user_id, u, lambda message: _reply(chat_id, message))
        _answer_callback(cb_id, "Проверяю историю OKX." if started else "Проверка уже запущена.")
        return True

    if data == "at_confirm":
        if not AUTOTRADE_ENABLED:
            _answer_callback(cb_id, "Живая торговля пока не включена.")
            _reply(chat_id, "⏸ Живая торговля сейчас выключена глобально. Настройки сохранены, но новые позиции не откроются.")
            return True
        at_set_active(user_id, True)
        _answer_callback(cb_id, "Автотрейдинг включён!")
        _reply(chat_id, "🟢 *Автотрейдинг включён.* Сделки будут открываться автоматически по сигналам бота.")
    elif data == "at_cancel":
        _answer_callback(cb_id)
        _reply(chat_id, "Ок, автотрейдинг не включён. Нажми «🤖 Автотрейдинг» когда будешь готов.")
    elif data.startswith("at_reset_dd:"):
        if chat_id != user_id:
            _answer_callback(cb_id, "Сброс доступен в личном чате с ботом.")
            return True
        result, new_state = autotrader.reset_user_drawdown(user_id, data.removeprefix("at_reset_dd:"))
        notices = {
            "busy": "⏳ Бот сейчас проверяет счёт. Попробуй ещё раз.",
            "stale": "Пауза уже изменилась. Показано текущее состояние.",
            "not_connected": "Для сброса нужно подключение к OKX.",
            "balance_unavailable": "⚠️ OKX не вернул свежий баланс. Пауза сохранена.",
            "unavailable": "⚠️ Сброс сейчас недоступен. Пауза сохранена.",
        }
        if result == "reset":
            u = dict(u, last_balance=new_state["equity"])
            notice = "✅ Пауза по общей просадке сброшена."
            if new_state["daily_paused"]:
                notice += " Дневная пауза действует до следующего дня UTC."
        else:
            notice = notices[result]
        _answer_callback(cb_id)
        _at_show_menu(chat_id, u, notice=notice)
    elif data == "at_toggle":
        newly_active = not u.get("active")
        if newly_active and not AUTOTRADE_ENABLED:
            _answer_callback(cb_id, "Живая торговля пока не включена.")
            _reply(chat_id, "⏸ Живая торговля сейчас выключена глобально. Попробуй включить её позже.")
            return True
        at_set_active(user_id, newly_active)
        _answer_callback(cb_id)
        if newly_active:
            _reply(chat_id, "🟢 Автотрейдинг снова включён.")
        else:
            _reply(chat_id, "⏸ Автотрейдинг выключен. Новые сделки открываться не будут.\n"
                            "Уже открытые позиции бот продолжит вести до закрытия.")
    elif data == "at_resize":
        bal = u.get("last_balance")
        creds = autotrader._creds_of(u)
        if creds:
            ok, live_bal = _okx_trade.get_balance(creds)
            if ok:
                bal = live_bal
                at_set_balance(user_id, bal)
        _at_onboarding[chat_id] = {"step": "", "data": {}}
        _at_ask_size(chat_id, float(bal or 0), resize=True)
        _answer_callback(cb_id)
    elif data == "at_rekey":
        _answer_callback(cb_id)
        _at_begin_keys(chat_id)
    elif data in ("at_tp1auto50", "at_tp1set25", "at_tp1set50", "at_tp1set75"):
        minimum = data == "at_tp1auto50"
        pct = 50.0 if minimum else float(data.removeprefix("at_tp1set"))
        at_set_tp1_close_pct(user_id, pct, minimum_close=minimum)
        _at_onboarding.pop(chat_id, None)
        _answer_callback(cb_id, "Настройка TP1 сохранена")
        detail = ("Половина позиции с учётом минимального объёма биржи. "
            "Если на допустимые части она не делится, закроется целиком на TP1."
            if minimum else f"Выбрано {pct:g}% позиции; объём округляется вниз до шага биржи.")
        _reply(chat_id, "✅ " + detail + "\nТолько для новых сделок. Уже выставленные ордера не меняются.")
        _at_show_menu(chat_id, dict(u, tp1_close_pct=pct, tp1_minimum_close=int(minimum)))
    elif data == "at_tp1pct":
        _at_onboarding[chat_id] = {"step": "tp1pct_change", "data": {}}
        _answer_callback(cb_id)
        _at_reply_kb(chat_id,
               "Какой % позиции закрывать на TP1? Напиши число *0-100* "
               "(0 = не закрывать, оставить всё под защитой стопа).",
               [[{"text": "50% / минимум лот (неделимую — целиком)", "callback_data": "at_tp1auto50"}],
                [{"text": f"{p}%", "callback_data": f"at_tp1set{p}"} for p in (25,50,75)]])
    else:
        _answer_callback(cb_id)
    return True


@app.route("/webhook", methods=["POST"])
def webhook():
    supplied = flask_request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
    secret = _telegram_webhook_secret()
    if not secret or not supplied.isascii() or not hmac.compare_digest(supplied, secret):
        return "unauthorized", 401
    data = flask_request.get_json(silent=True)
    if not data:
        return "ok", 200

    # ── Inline button press ───────────────────────────────────────────────────
    cb = data.get("callback_query")
    if cb:
        user_id    = cb.get("from", {}).get("id")
        chat_id    = cb.get("message", {}).get("chat", {}).get("id")
        message_id = cb.get("message", {}).get("message_id")
        cb_data    = cb.get("data", "")
        cb_id      = cb.get("id")
        if cb.get("message", {}).get("photo"):
            _mark_photo_panel_message(chat_id, message_id)
        if cb_data not in ("prayer_commandments", "evening_ritual"):
            telegram_webhook_reply.begin(chat_id, cb_id)
        if (DEPLOYMENT_MODE == "shadow" and cb_data.startswith(("at_", "sw_"))
                and cb_data not in {"at_closed_results", "at_check_connection"}):
            _answer_callback(cb_id, "Теневой режим: реальные операции отключены")
            _reply(chat_id, "🛡 Сейчас бот только фиксирует paper-сделки. Реальные ордера запрещены.")
        elif cb_data == "prayer_commandments":
            _answer_callback(cb_id)
            send_commandments(chat_id)
        elif cb_data == "evening_ritual":
            _answer_callback(cb_id)
            send_evening_ritual(chat_id)
        elif cb_data.startswith("at_"):
            _at_handle_callback(cb_id, chat_id, user_id, cb_data)
        elif _is_admin(user_id):
            _handle_admin_callback(cb_id, chat_id, message_id, cb_data, user_id)
        else:
            _answer_callback(cb_id, "Нет доступа.")
        return telegram_webhook_reply.response()

    message = data.get("message") or data.get("channel_post")
    if not message:
        return "ok", 200

    chat_id  = message.get("chat", {}).get("id")
    user_id  = message.get("from", {}).get("id")
    from_obj = message.get("from", {})
    text_raw = message.get("text", "").strip()
    text     = text_raw.lower()

    if not chat_id:
        return "ok", 200

    # Track every user who interacts with the bot
    if user_id:
        try:
            upsert_user(
                user_id,
                username=from_obj.get("username"),
                first_name=from_obj.get("first_name"),
                last_name=from_obj.get("last_name"),
            )
        except Exception as _ue:
            log.warning(f"upsert_user failed: {_ue}")

    if not text:
        return "ok", 200

    # DM = positive chat_id (private chat with bot)
    is_dm = isinstance(chat_id, int) and chat_id > 0
    menu_text = text in {
        "/start", "🛡 режим", "📋 открытые сделки", "📋 paper-сделки",
        "📈 результаты", "📈 paper-результаты", "❓ помощь", "📰 новости на сегодня",
        "/status", "/старт", "/stats", "/статистика", "🛠 админ панель", "🤖 автотрейдинг",
    }

    # ── Autotrade onboarding dialog (DM only, consumes key/size inputs) ──────
    if is_dm and chat_id in _at_onboarding and not menu_text:
        try:
            msg_id = message.get("message_id")
            if _at_handle_text(chat_id, user_id, text_raw, msg_id):
                return "ok", 200
        except Exception as e:
            log.warning(f"autotrade onboarding failed for {user_id}: {e}")
            _at_onboarding.pop(chat_id, None)
            _reply(chat_id, f"❌ Что-то пошло не так. Нажми «🤖 Автотрейдинг» и попробуй заново.")
            return "ok", 200

    # ── Pending "add admin/moderator" state — super-admin just typed an ID ───
    if is_dm and _is_super_admin(user_id) and chat_id in _pending_add_admin:
        _pending_role = _pending_add_admin.pop(chat_id)
        raw_id = text_raw.strip()
        if raw_id.lstrip("-").isdigit():
            new_id = int(raw_id)
            # Try to look up name from users table (may already have interacted)
            u_info = get_user_by_id(new_id) or {}
            add_dynamic_admin(
                new_id,
                username=u_info.get("username"),
                first_name=u_info.get("first_name"),
                added_by=user_id,
                role=_pending_role,
            )
            label = "Модератор" if _pending_role == "moderator" else "Администратор"
            _reply(chat_id,
                   f"✅ {label} `{new_id}` добавлен.\n"
                   f"Ему нужно написать /start чтобы получить панель.")
        else:
            _reply(chat_id, "❌ Не похоже на Telegram ID. Нужно число, например `123456789`.")
        return "ok", 200

    # ── Pending "add autotrade" state — admin typed a user's ID ──────────────
    if is_dm and _is_admin(user_id) and _pending_add_autotrade.pop(chat_id, False):
        raw_id = text_raw.strip()
        if raw_id.lstrip("-").isdigit():
            new_id = int(raw_id)
            at_add_allowed(new_id, added_by=user_id)
            _reply(chat_id,
                   f"✅ Пользователь `{new_id}` добавлен в автотрейдинг.\n"
                   f"Теперь у него в личке с ботом заработает кнопка 🤖 Автотрейдинг.")
            try:
                autotrader._dm(new_id,
                               "🤖 Тебе открыт доступ к автотрейдингу!\n"
                               "Нажми /start и выбери кнопку «🤖 Автотрейдинг» для подключения.")
            except Exception:
                pass
        else:
            _reply(chat_id, "❌ Не похоже на Telegram ID. Нужно число, например `123456789`.")
        return "ok", 200

    # ── Pending "users search" state — admin typed a search query ────────────
    if is_dm and _is_admin(user_id) and _pending_users_search.pop(chat_id, False):
        query = text_raw.strip().lstrip("@")
        _reply(chat_id, f"🔍 Ищу: `{query}`...")
        _back_kb = {"inline_keyboard": [[{"text": "« К панели", "callback_data": "adm_open_new"}]]}
        try:
            total = get_users_count(query)
            users = get_all_users(limit=_USERS_PER_PAGE, offset=0, query=query)
            if not users:
                _send_admin_text(chat_id, f"👥 *Поиск `{query}`*\n\nНикто не найден.", _back_kb)
            else:
                lines = [f"👥 *Поиск `{query}`* — {total} чел.\n"]
                for u in users:
                    fn    = u.get("first_name") or ""
                    name  = fn.strip() or "—"
                    uname = f"@{u['username']}" if u.get("username") else f"`{u['user_id']}`"
                    last  = datetime.fromtimestamp(u["last_seen"], tz=_riga_tz()).strftime("%d.%m %H:%M")
                    lines.append(f"• {name} {uname} `{u['user_id']}` — {last}")
                _send_admin_text(chat_id, "\n".join(lines), _back_kb)
        except Exception as e:
            _send_admin_text(chat_id, f"Ошибка поиска: {e}", _back_kb)
        return "ok", 200

    # ── Setup-history date — only after pressing "Другая дата" (armed state) ──
    # Works in DM and in the signal group (no is_dm gate); a bare date typed
    # without arming the button is intentionally ignored.
    if _is_admin(user_id) and chat_id in _pending_setups_date:
        _pending_setups_date.pop(chat_id, None)
        _send_setups_for_date(chat_id, text_raw.strip())
        return "ok", 200

    # ── Full-report start date — armed by "Своя дата" ────────────────────────
    if _is_admin(user_id) and chat_id in _pending_report_date:
        _pending_report_date.pop(chat_id, None)
        _raw = text_raw.strip()
        _ts = _parse_date_to_ts(_raw)
        if _ts is None:
            _send_admin_text(
                chat_id,
                f"❌ Не понял дату *{_raw}*.\nФормат: `26.07` или `26.07.2026`",
                _KB_ANALYTICS,
            )
        else:
            _build_and_send_report(chat_id, None, _ts, f"с {_raw}")
        return "ok", 200

    # ── Pending "manual block" state — admin typed a symbol to block ──────────
    if is_dm and _is_admin(user_id) and chat_id in _pending_block_chat:
        days = _pending_block_chat.pop(chat_id)
        raw_sym = text_raw.strip().upper().replace("-", "").replace("/", "").replace("_", "")
        # Normalize any quote (USDC display / USDT internal / bare base) → internal USDT
        for q in ("USDC", "USDT"):
            if raw_sym.endswith(q):
                raw_sym = raw_sym[:-len(q)]
                break
        raw_sym = raw_sym + "USDT"
        try:
            set_symbol_block(raw_sym, days=days, reason="Manual block by admin")
            _reply(chat_id, f"🚫 *{_disp_sym(raw_sym)}* заблокирована на {days}ч (24ч).\nОткрой 🔒 Блок тикеров чтобы проверить.")
        except Exception as e:
            _reply(chat_id, f"Ошибка: {e}")
        return "ok", 200

    # User-facing buttons can reply on the incoming webhook connection even
    # when Railway cannot establish a separate connection to Telegram.
    telegram_webhook_reply.begin(chat_id)

    # /start → постоянное меню (у админов расширенное — ЛС и группа, группа
    # для этого бота admin-only, так что гейт по is_dm тут не нужен для админки;
    # автотрейдинг всё равно DM-only, is_dm решает какую клавиатуру слать)
    if text == "/start":
        _send_persistent_menu(chat_id, is_admin=_is_admin(user_id), is_dm=is_dm)

    # 🛠 Кнопка "Админ панель" → инлайн-панель
    elif text == "🛠 админ панель":
        if _is_admin(user_id):
            _send_keyboard(chat_id, "🛠 *TUSA Admin Panel*\nВыбери раздел:")
        else:
            _reply(chat_id, "Нет доступа.")

    # 🤖 Автотрейдинг — только в личке, только для допущенных админом
    elif text == "🛡 режим":
        _reply(chat_id,
               "🛡 *РЕЖИМ ИСПОЛНЕНИЯ*\n\n"
               f"Работает профиль `{_active_strategy_label()}`.\n"
               "Сигналы фиксируются по рынку и проверяются одинаково в PAPER и LIVE.\n"
               "Нейросеть не принимает торговых решений.\n"
               f"{_execution_state_text()}.\n"
               f"{autotrader._shared_capacity.status_text()}\n\n"
               f"{_stock_filter_results()}\n\n"
               f"🔎 {_native_scan_status_text()}")

    elif text == "🤖 автотрейдинг":
        if DEPLOYMENT_MODE == "shadow":
            _reply(chat_id, "🛡 Автотрейдинг отключён: идёт forward-проверка в paper-режиме.")
        elif not is_dm:
            _reply(chat_id, "🤖 Автотрейдинг настраивается только в личном чате с ботом.")
        else:
            u = at_get(user_id)
            if not u or not u.get("allowed"):
                _reply(chat_id,
                       f"⛔ У тебя нет права доступа к автотрейдингу.\n"
                       f"Чтобы подключиться — напиши `{AUTOTRADE_CONTACT}`.")
            elif not keystore_ready():
                _reply(chat_id, f"⚠️ Автотрейдинг временно недоступен (техническая настройка). Напиши `{AUTOTRADE_CONTACT}`.")
            elif u.get("api_key_enc") and u.get("size_mode") == "percent":
                _at_show_menu(chat_id, u)
            elif u.get("api_key_enc"):
                _at_onboarding[chat_id] = {"step": "", "data": {}}
                _at_ask_size(chat_id, float(u.get("last_balance") or 0))
            else:
                _at_begin_keys(chat_id)

    # 📋 Открытые сделки
    elif text in ("📋 открытые сделки", "📋 paper-сделки"):
        try:
            sigs = get_open_signals()
            if not sigs:
                _reply(chat_id, "📋 *Открытые сделки*\n\nНет активных позиций.")
            else:
                lines = ["📋 *Открытые сделки*\n"]
                for s in sigs:
                    lines.append(_format_open_signal(s))
                _reply(chat_id, "\n\n".join(lines))
        except Exception as e:
            _reply(chat_id, f"Ошибка: {e}")

    # 📈 Результаты
    elif text in ("📈 результаты", "📈 paper-результаты"):
        try:
            _send_paper_results(chat_id, user_id)
        except Exception as e:
            log.exception("Paper results failed")
            _reply(chat_id, f"Не удалось посчитать результаты: {e}")

    # 📰 Новости на сегодня
    elif text == "📰 новости на сегодня":
        try:
            _reply(chat_id, _format_day_news())
        except Exception as e:
            _reply(chat_id, f"Ошибка: {e}")

    # ❓ Помощь
    elif text == "❓ помощь":
        _reply(
            chat_id,
            "❓ *Как пользоваться ботом*\n\n"
            "📋 *Открытые сделки* — текущая цена, результат от входа, ближайшая цель и стоп.\n"
            "📈 *Результаты* — статистика PAPER. В личке подключённым пользователям доступна история OKX.\n"
            "🛡 *Режим* — активная стратегия и состояние реальных ордеров.\n\n"
            "*Как читать сигнал*\n"
            "LONG — ожидается рост, SHORT — снижение. Вход фиксируется по рыночной цене "
            "X-Perp в момент сигнала. Цель и стоп задаёт замороженный фильтр.\n\n"
            "*Как считаются результаты*\n"
            "Доля прибыльных = прибыльные / закрытые. Открытые сделки в неё не входят. "
            "Модель депозита использует выбранный клиентом процент маржи и плечо ×10.\n\n"
            "🧪 PAPER — виртуальная сделка для forward-проверки. Биржевой ордер не создаётся.")

    # /admin works in groups too; group privacy mode still delivers commands.
    elif text.startswith("/admin") or text in ("admin", "admin panel", "panel"):
        if _is_admin(user_id):
            _send_keyboard(chat_id, "🛠 *TUSA Admin Panel*\nВыбери раздел:")
        else:
            _reply(chat_id, "Нет доступа.")

    # /status — подробный статус
    elif text in ("/status", "/старт"):
        _reply(chat_id,
               f"🤖 *TUSA STOCKS BOT*\n"
               f"🧪 Режим: *{DEPLOYMENT_MODE.upper()}*\n"
               f"⏱ Скан: {_scan_cadence_ru()}\n"
               f"📊 Сигналов в кэше: {len(_signal_cache)}\n"
               f"💾 Данные: OKX\n"
               f"🧩 Профиль: `{_active_strategy_label()}`\n"
               f"🛡 {_execution_state_text()}\n\n"
               f"🔎 {_native_scan_status_text()}")

    # /stats — тот же проверяемый расчёт, что и у кнопки.
    elif text in ("/stats", "/статистика"):
        try:
            _send_paper_results(chat_id, user_id)
        except Exception as e:
            log.exception("Paper stats command failed")
            _reply(chat_id, f"Не удалось посчитать результаты: {e}")

    return telegram_webhook_reply.response()


def _reply(chat_id: int, text: str):
    """Send a reply to a specific chat. Falls back to plain text when Telegram
    rejects the Markdown (e.g. an unbalanced `_` from a @username)."""
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown"}
    if telegram_webhook_reply.queue("sendMessage", payload):
        return
    try:
        resp = _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json=payload,
            timeout=10,
        )
        if resp.status_code != 200 and "parse" in _telegram_error(resp).lower():
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={"chat_id": chat_id, "text": text},
                timeout=10,
            )
    except Exception as exc:
        log.warning("Reply failed (%s)", type(exc).__name__)


# ── Signal deduplication cache ────────────────────────────────────────────────
# Prevents sending the same signal for the same coin repeatedly.
# Format: { "BTCUSDT": ("LONG", 1714000000.0) }
_signal_cache: dict[str, tuple[str, float]] = {}

# ── News alert deduplication cache ────────────────────────────────────────────
# Prevents re-sending the same major event alert for 6 hours.
# Format: { "event name": timestamp_sent }
_news_alert_cache: dict[str, float] = {}
_NEWS_ALERT_COOLDOWN_HOURS = 6

# ── Scan-pause state ───────────────────────────────────────────────────────────
# Send "scan paused" only on the FIRST blocked scan, "scan resumed" when it lifts.
_scan_paused: bool = False

# The scheduler fires the position monitor and the signal scan on the same
# minute. APScheduler may run them on different worker threads, so the scan
# could otherwise read the book before this minute's TP/SL closes were stored.
# Serialise both paths and make run_scan reconcile the book itself before it
# evaluates exposure and the daily loss pause.
_portfolio_state_lock = threading.RLock()

# ── Live price cache ───────────────────────────────────────────────────────────
# Updated every 1 min by _check_open_signals() from kline close data.
# Used by _format_open_signal() so "open trades" never makes a live API call.
_last_prices: dict[str, float] = {}  # symbol → last known close price


def _cooldowns_load() -> None:
    """Restore both cooldown caches from the DB at boot.

    They used to live only in process memory, so every redeploy silently reset
    the signal cooldown to zero, and a symbol whose trade had already CLOSED
    could be re-signalled right after a restart.
    """
    global _signal_cache, _reject_cache
    try:
        raw = get_bot_state("cooldown_signals")
        if raw:
            _signal_cache = {k: (v[0], float(v[1])) for k, v in json.loads(raw).items()}
        raw = get_bot_state("cooldown_rejects")
        if raw:
            _reject_cache = {tuple(k.split("|", 1)): (float(v[0]), float(v[1]), float(v[2]))
                             for k, v in json.loads(raw).items()}
        log.info(f"Cooldowns restored: {len(_signal_cache)} signal, {len(_reject_cache)} reject")
    except Exception as e:
        log.warning(f"Cooldown restore failed (starting empty): {e}")


def _cooldowns_save() -> None:
    """Persist both caches after every mutation — they are tiny and a scan is
    minutes apart."""
    try:
        set_bot_state("cooldown_signals", json.dumps(
            {k: [v[0], v[1]] for k, v in _signal_cache.items()}))
        set_bot_state("cooldown_rejects", json.dumps(
            {f"{k[0]}|{k[1]}": [v[0], v[1], v[2]] for k, v in _reject_cache.items()}))
    except Exception as e:
        log.warning(f"Cooldown save failed: {e}")


def _cache_signal(symbol: str, direction: str):
    _signal_cache[f"{symbol}|{direction}"] = (direction, time.time())
    _cooldowns_save()


def _venue_signal_on_cooldown(symbol: str, direction: str, now: float | None = None) -> bool:
    """Match the frozen portfolio's three-hour symbol+direction cooldown."""
    now = time.time() if now is None else float(now)
    for key in (f"{symbol}|{direction}", symbol):
        cached = _signal_cache.get(key)
        if cached and cached[0] == direction \
                and now - float(cached[1]) < SIGNAL_COOLDOWN_HOURS * 3600:
            return True
    return False


def _venue_daily_loss_pause() -> bool:
    day_start = int(time.time() // 86400) * 86400
    return (VENUE_LOSS_PAUSE_STREAK > 0
            and get_today_sl_streak(day_start) >= VENUE_LOSS_PAUSE_STREAK)


_NATIVE_XPERP_PAUSE_DAY_KEY = "native_xperp_daily_pause_day"
_NATIVE_XPERP_PREMARKET_REGIME_DAY_KEY = (
    "native_xperp_premarket_regime_new_york_day")


def _native_xperp_daily_loss_pause() -> bool:
    """Latch the audited native-route loss pause until the next UTC day.

    The portfolio replay permanently pauses a UTC day as soon as its loss
    threshold is crossed.  Recomputing only the *current* streak let a later
    winner clear the condition and restart the live shadow route, so Railway
    could publish trades that the replay had rejected.  Persist the paused day
    so restarts and later profitable closes cannot silently resume that book.
    """
    day_start = int(time.time() // 86400) * 86400
    try:
        latched_day = int(get_bot_state(_NATIVE_XPERP_PAUSE_DAY_KEY) or -1)
    except (TypeError, ValueError):
        latched_day = -1
    if latched_day == day_start:
        return True

    risk = get_route_daily_risk(day_start, "Native stock X-Perp shadow")
    streak_pause = (
        NATIVE_XPERP_LOSS_PAUSE_STREAK > 0
        and risk["max_loss_streak"] >= NATIVE_XPERP_LOSS_PAUSE_STREAK)
    net_pause = (
        NATIVE_XPERP_DAILY_LOSS_R_CAP > 0
        and risk["minimum_r"] <= -NATIVE_XPERP_DAILY_LOSS_R_CAP)
    paused = streak_pause or net_pause
    if paused:
        set_bot_state(_NATIVE_XPERP_PAUSE_DAY_KEY, str(day_start))
    return paused


def _native_xperp_premarket_regime_pause(now: float | None = None) -> bool:
    """Keep a triggered premarket stress pause through the New York day."""
    stamp = time.time() if now is None else float(now)
    try:
        stored_day = str(get_bot_state(
            _NATIVE_XPERP_PREMARKET_REGIME_DAY_KEY) or "")
        return stored_day == new_york_calendar_day(stamp)
    except (TypeError, ValueError, OverflowError):
        return False


# ── Reject cooldown ────────────────────────────────────────────────────────────
# Kept only because the cache is loaded and saved with the signal cooldown. The
# rejection path itself belonged to the Claude gate and was removed on
# 2026-09-16, so nothing writes to this any more.
# {(symbol, direction): (rejected_price, atr, ts)}
_reject_cache: dict = {}


# ── Open-signal monitor (updates TP/SL hits in DB) ────────────────────────────
def _slice_candles_from_open(candles: dict, after_ts: float) -> dict:
    """Return only candles that opened after after_ts to avoid counting pre-entry moves."""
    idxs = [i for i, ts in enumerate(candles.get("time", [])) if float(ts) >= float(after_ts)]
    return {k: [v[i] for i in idxs] for k, v in candles.items()}


def _post_tp1_trail_mult(direction: str, entry: float, tp1: float, tp2: float,
                         high: float, low: float, close: float) -> float:
    """Context-aware runner trail chosen from the TP1-acceptance candle (post_tp1_v2).

    Strong follow-through past TP1 (close or wick well into the TP1→TP2 leg) → trail
    WIDE so the winner can run. Weak/rejected acceptance (closed back below TP1) →
    trail TIGHT to lock the gain. Falls back to the flat TRAIL_ATR_MULT for other
    exit profiles. Validated: lets winners run while bounding give-back.
    """
    base = max(0.0, float(TRAIL_ATR_MULT))
    if str(EXIT_PROFILE).lower() != "post_tp1_v2":
        return base
    leg = abs(float(tp2) - float(tp1))
    if leg <= 0:
        return base
    if str(direction).upper() == "LONG":
        close_progress = (float(close) - float(tp1)) / leg
        wick_progress  = (float(high) - float(tp1)) / leg
        failed_close   = float(close) < float(tp1)
    else:
        close_progress = (float(tp1) - float(close)) / leg
        wick_progress  = (float(tp1) - float(low)) / leg
        failed_close   = float(close) > float(tp1)
    if close_progress >= POST_TP1_STRONG_CLOSE_PROGRESS or wick_progress >= POST_TP1_STRONG_WICK_PROGRESS:
        return max(base, float(POST_TP1_STRONG_TRAIL_ATR_MULT))
    if failed_close or close_progress <= POST_TP1_WEAK_CLOSE_PROGRESS:
        return min(base, float(POST_TP1_WEAK_TRAIL_ATR_MULT))
    return base


def _deep_feed_breached(symbol: str, sl: float, direction: str,
                        monitor_from: float, candle_lim: int,
                        stop_close_confirm=None, bar_seconds: int = 900):
    """Did the DEEP global feed also breach this stop? None = unknown.

    One implementation for two callers: the sl_xperp_only diagnostic and
    the optional STOP_REQUIRE_GLOBAL_CONFIRM gate. The stop rule already
    exists in three places here; it does not need a fourth.

    Compares like with like: under a close-confirmed stop the X-Perp side
    triggered on a CLOSE, so asking the deep feed only for a wick touch
    would answer a different, near-always-yes question.
    """
    try:
        if int(bar_seconds) == 60:
            g = get_klines(symbol, interval="1m", limit=candle_lim,
                           interval_sec=60)
        elif int(bar_seconds) == 300:
            g = get_klines(symbol, interval="5m", limit=candle_lim,
                           interval_sec=300)
        else:
            g = get_klines(symbol, limit=candle_lim)
        gd = _slice_candles_from_open(g, monitor_from)
        close_confirm = (STOP_CLOSE_CONFIRM if stop_close_confirm is None
                         else bool(stop_close_confirm))
        if close_confirm:
            return any((float(x) <= sl) if direction == "LONG" else (float(x) >= sl)
                       for x in gd.get("close", []))
        if direction == "LONG":
            return any(float(x) <= sl for x in gd.get("low", []))
        return any(float(x) >= sl for x in gd.get("high", []))
    except Exception as _we:
        log.debug(f"  deep-feed stop check failed {symbol}: {_we}")
        return None


def _check_open_signals():
    """For each OPEN signal in DB, fetch current price and update status."""
    active_signals = get_open_signals()
    if not active_signals:
        return

    now = time.time()
    notifications = []

    def queue_private(user_id, message):
        notifications.append((autotrader._dm, (user_id, message)))

    for sig in active_signals:
        try:
            opened_at  = float(sig["opened_at"])
            age_hours  = (now - opened_at) / 3600
            bar_seconds = max(60, int(sig.get("strategy_bar_seconds") or 900))
            bars_per_hour = max(1, int(round(3600 / bar_seconds)))
            maximum_candles = 1200 if bar_seconds == 60 else 620
            candle_lim = max(
                8, min(maximum_candles,
                       int(age_hours * bars_per_hour) + 6))
            # Judge TP/SL on the X-Perp (user's actual market) — its wicks are
            # what the user's position really experiences. Global feed = fallback.
            # include_forming=True: catch SL/TP touches within the current still-
            # forming 15m candle instead of waiting up to ~15min (avg ~7.5min) for
            # it to close — was causing SL_HIT notifications to lag the real
            # exchange-side stop fill by minutes (found 2026-07-22 in the sister
            # crypto bot, same code pattern here — ported fix).
            interval = ("1m" if bar_seconds == 60 else
                        "5m" if bar_seconds == 300 else "15m")
            df_all = get_klines_xperp(
                sig["symbol"], limit=candle_lim, include_forming=True,
                interval=interval)
            if not df_all and _is_native_xperp_signal(sig):
                log.warning("Native exit data unavailable for %s; retrying on OKX",
                            sig["symbol"])
                continue
            if not df_all:
                df_all = (get_klines(sig["symbol"], interval="5m",
                                     limit=candle_lim, interval_sec=300,
                                     closed_only=False)
                          if bar_seconds == 300
                          else get_klines(sig["symbol"], limit=candle_lim))

            # Cache last close price — used by "open trades" display (no extra API call)
            if df_all.get("close"):
                _last_prices[sig["symbol"]] = df_all["close"][-1]

            status    = sig["status"]
            direction = sig["direction"]
            entry     = float(sig["entry_price"])
            tp1, tp2, sl = float(sig["tp1"]), float(sig["tp2"]), float(sig["sl"])
            runner_mode = str(sig.get("strategy_runner_mode") or "").lower()
            fixed_be_runner = runner_mode == "fixed_be"
            single_target = runner_mode == "single_target"

            # Inspect only candles that opened after signal time (OPEN)
            # or after TP1 was recorded (TP1_PARTIAL) to avoid pre-entry moves
            if status == "OPEN":
                # Native signals are market entries. Their audited entry bar
                # can precede Telegram publication, so including its earlier
                # price path can invent a TP/SL before the user could enter.
                monitor_from = (math.floor(opened_at / 60) * 60
                                if _is_native_xperp_signal(sig)
                                else float(sig.get("strategy_entry_bar_ts")
                                           or opened_at))
            elif fixed_be_runner:
                monitor_from = float(sig.get("runner_activation_bar_ts")
                                     or sig.get("tp1_hit_at") or opened_at)
            else:
                monitor_from = float(sig.get("tp1_hit_at") or opened_at)
            df = _slice_candles_from_open(df_all, monitor_from)

            expire_at = float(sig.get("strategy_expire_at") or 0.0)
            if expire_at:
                keep = [i for i, stamp in enumerate(df.get("time", []))
                        if float(stamp) < expire_at]
                df = {key: [values[i] for i in keep]
                      for key, values in df.items()}
            max_bars = int(sig.get("strategy_max_bars") or 0)
            max_bars_reached = False
            if max_bars > 0:
                strategy_start = float(sig.get("strategy_entry_bar_ts")
                                       or math.floor(opened_at / bar_seconds) * bar_seconds)
                strategy_end = strategy_start + max_bars * bar_seconds
                max_bars_reached = now >= strategy_end
                keep = [i for i, stamp in enumerate(df.get("time", []))
                        if float(stamp) < strategy_end]
                df = {key: [values[i] for i in keep] for key, values in df.items()}

            new_status   = None
            realized_r   = None
            crossed_tp1_before_close = False
            runner_trail_atr_mult = None   # frozen at TP1 candle, reused next cycles
            runner_activation_bar_ts = None
            live_trail_stop = None         # current trail level → autotrade SL amend
            exit_px      = df_all["close"][-1] if df_all.get("close") else entry

            # Runner exit after TP1 (post_tp1_v2): keep TP1_CLOSE_FRAC of the position
            # closed at TP1, trail the rest by a context-chosen ATR multiple.
            atr        = float(sig.get("atr") or 0.0)
            risk       = abs(entry - sl)
            tp1_r      = (abs(tp1 - entry) / risk) if risk > 0 else 0.0
            tp2_r      = (abs(tp2 - entry) / risk) if risk > 0 else 0.0
            strategy_frac = sig.get("strategy_tp1_close_frac")
            tp1_close_frac = max(0.0, min(1.0, float(
                TP1_CLOSE_FRAC if strategy_frac is None else strategy_frac)))
            runner_frac    = 1.0 - tp1_close_frac
            use_trail  = (TRAIL_RUNNER_ENABLED and atr > 0 and risk > 0
                          and not fixed_be_runner)
            strategy_stop = sig.get("strategy_stop_on_close")
            stop_close_confirm = (STOP_CLOSE_CONFIRM if strategy_stop is None
                                  else bool(strategy_stop))
            best_price = entry   # running peak since TP1
            # Trail multiple: reuse the one frozen at the TP1 candle; legacy rows
            # without it fall back to the flat base and recompute on first bar below.
            stored_trail_mult = sig.get("runner_trail_atr_mult")
            if stored_trail_mult not in (None, ""):
                try:
                    trail_atr_mult = max(0.0, float(stored_trail_mult))
                except (TypeError, ValueError):
                    trail_atr_mult = max(0.0, float(TRAIL_ATR_MULT))
            else:
                trail_atr_mult = max(0.0, float(TRAIL_ATR_MULT))

            from src.live_accounting import trailing_observation, marked_r
            if not df_all.get('close'):
                continue
            latest_quote = float(df_all['close'][-1])
            native_monitor = status == 'OPEN' and bar_seconds == 60 and _is_native_xperp_signal(sig)
            if native_monitor:
                from src.entry_window import clip_native_entry_minute, EntryWindowUnavailable, resolve_native_barrier_order
                from src.binance_client import get_xperp_entry_seconds, get_xperp_entry_second_trades

                def load_seconds(stamp):
                    return get_xperp_entry_seconds(sig['symbol'], stamp)

                def load_trades(stamp):
                    return get_xperp_entry_second_trades(sig['symbol'], stamp)

                try:
                    df=clip_native_entry_minute(df,opened_at=opened_at,direction=direction,
                        sl=sl,tp1=tp1,tp2=tp2,now=time.time(),
                        load_seconds=load_seconds,load_second_trades=load_trades)
                except Exception as exc:
                    reason=str(exc) if type(exc) is EntryWindowUnavailable else type(exc).__name__
                    log.warning('Native entry-window verification deferred #%s (%s)',sig['id'],reason)
                    continue
            from src.candle_evidence import bar_has_trade, traded_bars
            trade_df = traded_bars(df)
            fresh_quote = bar_has_trade(df_all, len(df_all['close']) - 1)
            if status == 'TP1_PARTIAL' and use_trail and trade_df.get('close'):
                live_trail_stop, crossed = trailing_observation(trade_df, direction=direction,
                    entry=entry, atr=atr, multiple=trail_atr_mult, quote=latest_quote)
                if not fresh_quote:
                    live_trail_stop, crossed = None, False
                resting_tp2_hit = (max(trade_df['high']) >= tp2
                    if direction == 'LONG' else min(trade_df['low']) <= tp2)
                if resting_tp2_hit or crossed:
                    new_status = 'TP2_HIT' if resting_tp2_hit else 'TP1_TRAIL'
                    exit_px = tp2 if resting_tp2_hit else latest_quote
                    realized_r = marked_r(direction=direction, entry=entry,
                        exit_price=exit_px, sl=sl, tp1=tp1,
                        tp1_fraction=tp1_close_frac, reached_tp1=True)
            _conf_flags = df.get("confirmed") or []
            for i in range(0 if status == "TP1_PARTIAL" and use_trail else len(df.get("close", []))):
                if not bar_has_trade(df, i):
                    continue
                opening = float(df["open"][i])
                high  = float(df["high"][i])
                low   = float(df["low"][i])
                close = float(df["close"][i])
                exit_px = close
                # Close-confirmed stop: the level must be breached by a CLOSED
                # candle's close, not a wick. Unconfirmed (still-forming)
                # candles never trigger it — their "close" is just the current
                # price. Falls back to wick-touch when the feed carries no
                # confirmed flags (global-feed fallback path).
                # Without flags we cannot know which bars are closed, and the
                # series always ENDS with the forming one. Defaulting to
                # "confirmed" there let a still-open bar's close — which is just
                # the current price — trigger the stop, so on the fallback feed
                # the rule silently became touch-the-level while backtest.py
                # still required a closed bar. Only get_klines_xperp() builds
                # these flags; the global-feed fallback next to it does not.
                if i < len(_conf_flags):
                    _is_confirmed = bool(_conf_flags[i])
                else:
                    _is_confirmed = i < len(df["close"]) - 1
                # A close-confirmed strategy still has a real exchange disaster
                # stop. Replay that backstop before any target so one wide bar
                # cannot be booked as TP2 after the exchange would have exited.
                _hard_stop = sl
                _hard_stop_breached = False
                if stop_close_confirm and risk > 0:
                    _backstop_r = max(1.0, float(STOP_EXCHANGE_BACKSTOP_R))
                    _hard_stop = (entry - risk * _backstop_r
                                  if direction == "LONG"
                                  else entry + risk * _backstop_r)
                    _hard_stop_breached = (
                        low <= _hard_stop if direction == "LONG"
                        else high >= _hard_stop)
                _close_stop_breached = stop_close_confirm and _is_confirmed and (
                    close <= sl if direction == "LONG" else close >= sl)
                # A resting stop-market cannot fill at its trigger after the
                # next candle opens beyond it.  The frozen X-Perp audit already
                # prices this as a gap fill at the candle open; the live PAPER
                # monitor used to award an impossible exact -1R instead.  Never
                # use the first observed candle's open: for market signals that
                # open can predate Telegram publication by part of one minute.
                _post_entry_bar = float(df["time"][i]) > monitor_from
                _gap_stop_breached = (
                    not stop_close_confirm and _post_entry_bar and (
                        opening <= sl if direction == "LONG" else opening >= sl))
                _sl_breached = (_hard_stop_breached or _close_stop_breached
                                if stop_close_confirm else
                                (_gap_stop_breached or
                                 (low <= sl if direction == "LONG" else high >= sl)))
                _sl_exit_px = (_hard_stop if _hard_stop_breached else
                               close if stop_close_confirm else sl)
                _sl_r = -1.0
                if _gap_stop_breached and risk > 0:
                    _sl_exit_px = opening
                    _sl_r = round(
                        ((_sl_exit_px - entry) if direction == "LONG" else
                         (entry - _sl_exit_px)) / risk,
                        4,
                    )
                if stop_close_confirm and risk > 0:
                    _sl_r = round(
                        ((_sl_exit_px - entry) if direction == "LONG" else (entry - _sl_exit_px)) / risk,
                        4,
                    )

                if (native_monitor and single_target and not stop_close_confirm and risk > 0
                        and _sl_breached and (high >= tp2 if direction == "LONG" else low <= tp2)):
                    new_status, exit_px = resolve_native_barrier_order(
                        df, i, direction=direction, stop=sl, target=tp2,
                        load_seconds=load_seconds, load_second_trades=load_trades)
                    realized_r = round((exit_px - entry) * (1 if direction == "LONG" else -1) / risk, 4)
                    break

                if status == "OPEN":
                    if direction == "LONG":
                        if _sl_breached:          realized_r = _sl_r; new_status, exit_px = "SL_HIT", _sl_exit_px;  break
                        if high >= tp2:
                            crossed_tp1_before_close = True
                            runner_trail_atr_mult = _post_tp1_trail_mult(
                                direction, entry, tp1, tp2, high, low, close)
                            if fixed_be_runner:
                                runner_activation_bar_ts = float(df["time"][i])
                            realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                            new_status, exit_px = "TP2_HIT", tp2; break
                        if high >= tp1:
                            runner_trail_atr_mult = _post_tp1_trail_mult(direction, entry, tp1, tp2, high, low, close)
                            if fixed_be_runner:
                                runner_activation_bar_ts = float(df["time"][i])
                            new_status, exit_px = "TP1_PARTIAL", tp1; break
                    else:
                        if _sl_breached:          realized_r = _sl_r; new_status, exit_px = "SL_HIT", _sl_exit_px;  break
                        if low <= tp2:
                            crossed_tp1_before_close = True
                            runner_trail_atr_mult = _post_tp1_trail_mult(
                                direction, entry, tp1, tp2, high, low, close)
                            if fixed_be_runner:
                                runner_activation_bar_ts = float(df["time"][i])
                            realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                            new_status, exit_px = "TP2_HIT", tp2; break
                        if low <= tp1:
                            runner_trail_atr_mult = _post_tp1_trail_mult(direction, entry, tp1, tp2, high, low, close)
                            if fixed_be_runner:
                                runner_activation_bar_ts = float(df["time"][i])
                            new_status, exit_px = "TP1_PARTIAL", tp1; break

                elif status == "TP1_PARTIAL":
                    if use_trail:
                        # Recompute the trail on the first bar for legacy rows missing it.
                        if i == 0 and stored_trail_mult in (None, ""):
                            trail_atr_mult = _post_tp1_trail_mult(direction, entry, tp1, tp2, high, low, close)
                        if direction == "LONG":
                            best_price = max(best_price, high)
                            trail_stop = max(entry, best_price - atr * trail_atr_mult)
                            live_trail_stop = trail_stop
                            if low <= trail_stop:
                                runner_r   = max(0.0, (trail_stop - entry) / risk)
                                realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, runner_r)
                                new_status, exit_px = "TP1_TRAIL", trail_stop; break
                            if high >= tp2:
                                realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                                new_status, exit_px = "TP2_HIT", tp2; break
                        else:
                            best_price = min(best_price, low)
                            trail_stop = min(entry, best_price + atr * trail_atr_mult)
                            live_trail_stop = trail_stop
                            if high >= trail_stop:
                                runner_r   = max(0.0, (entry - trail_stop) / risk)
                                realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, runner_r)
                                new_status, exit_px = "TP1_TRAIL", trail_stop; break
                            if low <= tp2:
                                realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                                new_status, exit_px = "TP2_HIT", tp2; break
                    else:
                        # The fixed runner can still reach TP2 on the TP1 bar;
                        # breakeven becomes active only from the next 5m bar.
                        activation_ts = float(sig.get("runner_activation_bar_ts") or 0.0)
                        same_activation_bar = (fixed_be_runner and activation_ts
                                               and float(df["time"][i]) <= activation_ts)
                        if direction == "LONG":
                            if same_activation_bar:
                                if low <= sl:
                                    realized_r = blended_r(
                                        tp1_close_frac, tp1_r,
                                        runner_frac, -1.0)
                                    new_status, exit_px = "TP1_STOP", sl
                                    break
                                if high >= tp2:
                                    realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                                    new_status, exit_px = "TP2_HIT", tp2; break
                                continue
                            if low <= entry:
                                be_fill = min(opening, entry) if _post_entry_bar else entry
                                realized_r = marked_r(
                                    direction=direction, entry=entry, exit_price=be_fill,
                                    sl=sl, tp1=tp1, tp1_fraction=tp1_close_frac, reached_tp1=True)
                                new_status, exit_px = "BREAKEVEN", be_fill; break
                            if high >= tp2:
                                realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                                new_status, exit_px = "TP2_HIT", tp2; break
                        else:
                            if same_activation_bar:
                                if high >= sl:
                                    realized_r = blended_r(
                                        tp1_close_frac, tp1_r,
                                        runner_frac, -1.0)
                                    new_status, exit_px = "TP1_STOP", sl
                                    break
                                if low <= tp2:
                                    realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                                    new_status, exit_px = "TP2_HIT", tp2; break
                                continue
                            if high >= entry:
                                be_fill = max(opening, entry) if _post_entry_bar else entry
                                realized_r = marked_r(
                                    direction=direction, entry=entry, exit_price=be_fill,
                                    sl=sl, tp1=tp1, tp1_fraction=tp1_close_frac, reached_tp1=True)
                                new_status, exit_px = "BREAKEVEN", be_fill; break
                            if low <= tp2:
                                realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                                new_status, exit_px = "TP2_HIT", tp2; break

            # Expire on MARKET-OPEN hours, not wall-clock: a weekend must not
            # age out a Friday signal whose underlying cannot move. Measured on
            # the 2022-2026 deep set, wall-clock expiry killed 25.7% of Friday
            # entries vs 1.7-5.3% Mon-Thu (62% of ALL expiries were Fridays).
            # SIGNAL_EXPIRY_MAX_DAYS is a hard calendar ceiling on top, so a
            # Friday entry cannot ride ~12 calendar days into its own earnings.
            _session_age = session_hours_between(opened_at, now)
            strategy_expired = (max_bars_reached
                                or bool(expire_at and now >= expire_at))
            global_expired = (not max_bars and not expire_at and (
                _session_age > SIGNAL_EXPIRY_HOURS
                or (SIGNAL_EXPIRY_MAX_DAYS > 0
                    and age_hours > SIGNAL_EXPIRY_MAX_DAYS * 24)))
            if new_status is None and (strategy_expired or global_expired):
                new_status = "TP1_EXPIRED" if status == "TP1_PARTIAL" else "EXPIRED"
                exit_px = (float(df["close"][-1])
                           if strategy_expired and df.get("close") else latest_quote)
                realized_r = marked_r(direction=direction, entry=entry, exit_price=exit_px,
                    sl=sl, tp1=tp1, tp1_fraction=tp1_close_frac,
                    reached_tp1=status == 'TP1_PARTIAL')

            # Optional second opinion before closing: the position trades on the
            # X-Perp, but the levels come from the deep feed and so does every
            # figure the model reports. With this on, a stop needs both to agree.
            # Default off -- see STOP_REQUIRE_GLOBAL_CONFIRM in config.py.
            _deep_ok = None
            if new_status == "SL_HIT":
                from config import STOP_REQUIRE_GLOBAL_CONFIRM as _REQ_DEEP
                _deep_ok = _deep_feed_breached(sig["symbol"], sl, direction,
                                               monitor_from, candle_lim,
                                               stop_close_confirm, bar_seconds)
                if (_REQ_DEEP and _deep_ok is False
                        and not (stop_close_confirm and _hard_stop_breached)):
                    log.info(f"  #{sig['id']} {sig['symbol']} — стоп только на X-Perp, "
                             f"глубокий фид не подтверждает, держим")
                    new_status = None
            if new_status == 'SL_HIT' and stop_close_confirm:
                if not _hard_stop_breached:
                    exit_px = latest_quote
                realized_r = marked_r(direction=direction, entry=entry,
                    exit_price=exit_px, sl=sl, tp1=tp1)
            if new_status:
                # TP2 necessarily crosses TP1. Persist and announce the
                # intermediate transition even when both first appear in one
                # poll, then close on TP2 below.
                if (crossed_tp1_before_close and status == "OPEN"
                        and not single_target):
                    update_signal_status(
                        sig["id"], "TP1_PARTIAL", tp1,
                        runner_trail_atr_mult=runner_trail_atr_mult,
                        runner_activation_bar_ts=runner_activation_bar_ts)
                    log.info(f"  Signal #{sig['id']} {sig['symbol']} → TP1_PARTIAL (same poll as TP2)")
                    notifications.append((send_signal_update, (sig, "TP1_PARTIAL", tp1)))
                update_signal_status(sig["id"], new_status, exit_px, realized_r=realized_r,
                                     runner_trail_atr_mult=runner_trail_atr_mult,
                                     runner_activation_bar_ts=runner_activation_bar_ts)
                # SL-wick diagnostic: real reversal (deep global feed also breached
                # SL) or thin-X-Perp execution noise (only X-Perp wicked to it)?
                if new_status == "SL_HIT" and _deep_ok is not None:
                    set_sl_xperp_only(sig["id"], 0 if _deep_ok else 1)
                log.info(f"  Signal #{sig['id']} {sig['symbol']} → {new_status}")
                notifications.append((send_signal_update, (sig, new_status, exit_px)))
                # Autotrade: mirror the transition on the exchange (close /
                # start-trailing) for every user holding this signal live.
                try:
                    autotrader.mirror_transition(sig, new_status, exit_px, notify=queue_private)
                except Exception as _ae:
                    log.warning(f"  Autotrade mirror failed #{sig['id']}: {_ae}")
            elif status == "TP1_PARTIAL" and live_trail_stop is not None:
                # No transition, trail may have moved — sync users' exchange SL.
                try:
                    autotrader.update_trailing(sig, live_trail_stop)
                except Exception as _ae:
                    log.warning(f"  Autotrade trail sync failed #{sig['id']}: {_ae}")

        except Exception as e:
            log.warning(f"  Could not check signal #{sig['id']}: {e}")

    for deliver, args in notifications:
        try:
            deliver(*args)
        except Exception as exc:
            log.warning("Signal lifecycle notification failed (%s)", type(exc).__name__)



# ── Shadow outcomes for unsent venue setups ──────────────────────────────────
def _resolve_unsent_venue_setup(setup: dict, candles: dict,
                                now: float | None = None):
    """Resolve one blocked/cooldown market setup on closed X-Perp candles.

    This is deliberately narrower than the retired Claude shadow tracker: it
    accepts only the fixed market bracket already persisted by the venue path.
    For a native market setup, a barrier in the decision candle requires
    matching minute or trade evidence from after the setup was observed.
    """
    now = time.time() if now is None else float(now)
    entry = float(setup["entry_price"])
    stop = float(setup["sl"])
    tp1 = float(setup["tp1"])
    tp2 = float(setup["tp2"])
    opened = float(setup["ts"])
    signal_bar = float(setup.get("signal_bar_ts") or 0.0)
    five_minute_shadow = setup.get("source") == "stock_venue_shadow_5m"
    native_xperp_shadow = setup.get("source") == "stock_xperp_native_shadow"
    bar_seconds = 300 if five_minute_shadow else 900
    entry_bar_open = (signal_bar + bar_seconds if signal_bar > 0
                      else math.floor(opened / bar_seconds) * bar_seconds)
    horizon_end = entry_bar_open + NATIVE_XPERP_HOLD_BARS * bar_seconds
    if native_xperp_shadow:
        from src.entry_window import clip_native_entry_bar, EntryWindowUnavailable
        from src.binance_client import (
            get_xperp_entry_minutes, get_xperp_entry_seconds, get_xperp_entry_second_trades,
        )

        opened = max(opened, entry_bar_open)
        first_bar = math.floor(opened / bar_seconds) * bar_seconds
        keep = [i for i, stamp in enumerate(candles.get("time", []))
                if first_bar <= float(stamp) < horizon_end]
        sliced = {key: [values[i] for i in keep] for key, values in candles.items()}
        times = sliced.get("time") or []
        if not times:
            return None
        if float(times[0]) != first_bar or any(b - a != bar_seconds for a, b in zip(times, times[1:])):
            raise EntryWindowUnavailable("native setup candle coverage incomplete")
        horizon_complete = float(times[-1]) + bar_seconds == horizon_end
        symbol = setup["symbol"]
        sliced = clip_native_entry_bar(
            sliced, opened_at=opened, bar_seconds=bar_seconds, direction=setup["direction"],
            sl=stop, tp1=tp1, tp2=tp2, now=now,
            load_minutes=lambda start, end: get_xperp_entry_minutes(symbol, start, end),
            load_seconds=lambda start: get_xperp_entry_seconds(symbol, start),
            load_second_trades=lambda start: get_xperp_entry_second_trades(symbol, start),
        )
    else:
        sliced = _slice_candles_from_open(candles, entry_bar_open)
    if not sliced.get("time"):
        return None
    from src.candle_evidence import bar_has_trade
    trade_indices = [i for i in range(len(sliced['time'])) if bar_has_trade(sliced, i)]
    if not trade_indices:
        return None
    intrabar = not native_xperp_shadow and float(sliced["time"][trade_indices[0]]) < opened
    result = simulate_exit(
        sliced, trade_indices, direction=setup["direction"],
        entry=entry, sl=stop, tp1=tp1, tp2=tp2,
        atr=float(setup.get("atr") or abs(entry - stop)),
        tp1_fraction=1.0, trail=False, trail_mult=0.0,
        # The frozen 5m research uses conservative touch stops.  Preserve the
        # existing production venue exit rule while keeping its forward sample
        # exactly comparable with the audited strategy.
        stop_on_close=(False if five_minute_shadow or native_xperp_shadow
                       else STOP_CLOSE_CONFIRM),
        backstop_r=STOP_EXCHANGE_BACKSTOP_R,
        choose_trail=lambda _h, _l, _c: 0.0,
        intrabar_entry=intrabar,
    )
    if result.outcome != "EXPIRED":
        reached_tp1 = int(result.outcome in {"TP1", "TP2", "TRAIL"})
        reached_tp2 = int(result.outcome == "TP2")
        return result.outcome, reached_tp1, reached_tp2, result.gross_r
    if not bar_has_trade(sliced, len(sliced['time']) - 1):
        return None

    if native_xperp_shadow:
        if now < horizon_end or not horizon_complete:
            return None
        return "EXPIRED", int(result.reached_tp1), 0, result.gross_r

    session_expired = session_hours_between(opened, now) > SIGNAL_EXPIRY_HOURS
    calendar_expired = (SIGNAL_EXPIRY_MAX_DAYS > 0
                        and now - opened > SIGNAL_EXPIRY_MAX_DAYS * 86400)
    if not (session_expired or calendar_expired):
        return None
    return "EXPIRED", int(result.reached_tp1), 0, result.gross_r


def _track_unsent_venue_setups() -> None:
    """Resolve scan-cap/cooldown candidates without sending Telegram messages."""
    try:
        pending = get_unresolved_venue_setups(limit=200)
        if not pending:
            return
        grouped: dict[tuple[str, int], list[dict]] = {}
        for setup in pending:
            bar_seconds = (300 if setup.get("source") == "stock_venue_shadow_5m"
                           else 900)
            grouped.setdefault((setup["symbol"], bar_seconds), []).append(setup)
        resolved = 0
        for (symbol, bar_seconds), setups in grouped.items():
            oldest = min(float(setup["ts"]) for setup in setups)
            limit = max(16, min(3000,
                                int((time.time() - oldest) / bar_seconds) + 8))
            try:
                if bar_seconds == 300:
                    candles = get_klines_xperp(symbol, limit=limit, interval="5m")
                else:
                    candles = get_klines_xperp(symbol, limit=limit)
            except Exception as exc:
                log.debug("Venue shadow candles failed %s: %s", symbol, exc)
                continue
            if not candles or not candles.get("time"):
                continue
            for setup in setups:
                signal_bar = float(setup.get("signal_bar_ts") or 0.0)
                needed = (signal_bar + bar_seconds if signal_bar > 0 else math.floor(
                    float(setup["ts"]) / bar_seconds) * bar_seconds)
                if float(candles["time"][0]) > needed:
                    log.warning("Venue shadow history truncated for setup #%s %s",
                                setup["id"], symbol)
                    continue
                try:
                    value = _resolve_unsent_venue_setup(setup, candles)
                except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                    from src.entry_window import EntryWindowUnavailable
                    reason = str(exc) if isinstance(exc, EntryWindowUnavailable) else type(exc).__name__
                    log.warning("Venue shadow evidence deferred #%s %s (%s)",
                                setup["id"], symbol, reason)
                    continue
                if value is None:
                    continue
                outcome, reached_tp1, reached_tp2, net_r = value
                mark_setup_resolved(setup["id"], outcome, reached_tp1,
                                    reached_tp2, net_r=net_r)
                resolved += 1
        if resolved:
            log.info("Venue shadow tracker resolved %s unsent setup(s)", resolved)
    except Exception as exc:
        log.warning("Venue shadow tracker failed: %s", exc)


def _resolve_shadow_exit_variant(row: dict, candles: dict,
                                 now: float | None = None):
    """Resolve the frozen three-target paper exit on completed 5m bars only."""
    now = time.time() if now is None else float(now)
    policy = row["policy"]
    first_fraction = float(policy["first_fraction"])
    mid_fraction = float(policy["mid_fraction"])
    far_fraction = float(policy["far_fraction"])
    if (min(first_fraction, mid_fraction, far_fraction) <= 0
            or abs(first_fraction + mid_fraction + far_fraction - 1.0) > 1e-9):
        raise ValueError("invalid shadow exit fractions")

    entry = float(row["entry_price"])
    stop = float(row["sl"])
    near = float(row["tp1"])
    risk = abs(entry - stop)
    direction = 1 if row["direction"] == "LONG" else -1
    if (not all(math.isfinite(value) for value in (entry, stop, near, risk))
            or entry <= 0 or risk <= 0
            or direction * (near - entry) <= 0
            or direction * (entry - stop) <= 0):
        raise ValueError("invalid shadow exit bracket")

    mid_target_r = float(policy["mid_target_r"])
    far_target_r = float(policy["far_target_r"])
    near_target_r = direction * (near - entry) / risk
    if not 0 < near_target_r < mid_target_r < far_target_r:
        raise ValueError("shadow exit targets must be strictly increasing")
    middle = entry + direction * risk * mid_target_r
    far = entry + direction * risk * far_target_r
    entry_bar = float(policy["entry_bar_ts"])
    expire_at = float(policy["expire_at"])
    cutoff = min(now, expire_at)

    bars = []
    confirmed = candles.get("confirmed")
    for index, raw_ts in enumerate(candles.get("time", [])):
        timestamp = float(raw_ts)
        if timestamp < entry_bar or timestamp + 300 > cutoff:
            continue
        if confirmed is not None and index < len(confirmed) and not confirmed[index]:
            continue
        bars.append(index)
    if not bars:
        return None

    activated = False
    middle_filled = False
    for index in bars:
        low = float(candles["low"][index])
        high = float(candles["high"][index])
        if not activated:
            stop_hit = low <= stop if direction > 0 else high >= stop
            near_hit = high >= near if direction > 0 else low <= near
            if stop_hit:  # conservative when stop and target share one bar
                return "SL", -1.0
            if not near_hit:
                continue
            activated = True
            middle_filled = (high >= middle if direction > 0 else low <= middle)
            far_hit = high >= far if direction > 0 else low <= far
            if far_hit:
                return "TP_FAR", (
                    first_fraction * near_target_r
                    + mid_fraction * mid_target_r
                    + far_fraction * far_target_r)
            # Breakeven starts on the following bar, as in the audit.
            continue

        be_hit = low <= entry if direction > 0 else high >= entry
        middle_hit = high >= middle if direction > 0 else low <= middle
        far_hit = high >= far if direction > 0 else low <= far
        if be_hit:
            result = first_fraction * near_target_r
            if middle_filled:
                result += mid_fraction * mid_target_r
            return ("TP_MID_BE" if middle_filled else "TP_NEAR_BE"), result
        if middle_hit:
            middle_filled = True
        if far_hit:
            return "TP_FAR", (
                first_fraction * near_target_r
                + mid_fraction * mid_target_r
                + far_fraction * far_target_r)

    if now < expire_at:
        return None
    # Do not mark a session-close outcome from a truncated feed.  The worker
    # may run immediately after the bell while the last completed candle is
    # still absent from the API response.
    if float(candles["time"][bars[-1]]) + 300 < expire_at:
        return None
    close = float(candles["close"][bars[-1]])
    close_r = direction * (close - entry) / risk
    if not activated:
        return "CLOSE", max(-1.0, min(near_target_r, close_r))
    close_r = max(0.0, min(far_target_r, close_r))
    result = first_fraction * near_target_r
    if middle_filled:
        result += mid_fraction * mid_target_r
    else:
        result += mid_fraction * close_r
    result += far_fraction * close_r
    return ("TP_MID_CLOSE" if middle_filled else "TP_NEAR_CLOSE"), result


def _track_shadow_exit_variants() -> None:
    """Collect forward evidence for exit candidates without changing signals."""
    try:
        pending = get_unresolved_shadow_exit_variants(limit=200)
        if not pending:
            return
        grouped: dict[str, list[dict]] = {}
        for row in pending:
            grouped.setdefault(row["symbol"], []).append(row)
        resolved = 0
        for symbol, rows in grouped.items():
            oldest = min(float(row["policy"]["entry_bar_ts"]) for row in rows)
            limit = max(16, min(3000, int((time.time() - oldest) / 300) + 8))
            try:
                candles = get_klines_xperp(symbol, limit=limit, interval="5m")
            except Exception as exc:
                log.debug("Shadow exit variant candles failed %s: %s", symbol, exc)
                continue
            if not candles or not candles.get("time"):
                continue
            for row in rows:
                needed = float(row["policy"]["entry_bar_ts"])
                if float(candles["time"][0]) > needed:
                    log.warning("Shadow exit variant history truncated #%s %s",
                                row["variant_id"], symbol)
                    continue
                value = _resolve_shadow_exit_variant(row, candles)
                if value is None:
                    continue
                outcome, net_r = value
                mark_shadow_exit_variant_resolved(
                    row["variant_id"], outcome, net_r)
                resolved += 1
        if resolved:
            log.info("Shadow exit tracker resolved %s variant(s)", resolved)
    except Exception as exc:
        log.warning("Shadow exit tracker failed: %s", exc)


# ── Main scanning function ────────────────────────────────────────────────────
_OI_MIN_DELTA_PCT = 0.3  # ignore OI moves below this (noise floor)


def _stock_venue_analysis(symbol: str, setup: dict) -> dict:
    direction = setup["direction"]
    five_minute_shadow = bool(setup.get("_five_minute_shadow"))
    runner_target = None
    expire_at = None
    if five_minute_shadow:
        runner_target = {
            "shadow_stock_5m_range_reversion_short": 1.0,
            "shadow_stock_5m_trend_pullback_short": 4.0,
        }.get(setup.get("module"))
        if runner_target is None:
            raise ValueError("unknown 5m stock shadow module")
        from src.market_hours import ET, _close_time_for
        signal_local = datetime.fromtimestamp(float(setup["signal_bar_ts"]), ET)
        expire_at = datetime.combine(
            signal_local.date(), _close_time_for(signal_local.date()),
            tzinfo=ET,
        ).timestamp()
    shadow_exit_variant = None
    if five_minute_shadow and setup.get("_shadow_exit_variant"):
        shadow_exit_variant = {
            **setup["_shadow_exit_variant"],
            "entry_bar_ts": float(setup["signal_bar_ts"]) + 300,
            "expire_at": float(expire_at),
        }
    tags = [f"Venue module {setup['module']}",
            f"QQQ regime {setup.get('qqq_regime', '?')}",
            f"Fixed target {setup['target_r']:.2f}R"]
    first_target_move_pct = float(setup.get("first_target_move_pct") or (
        100.0 * float(setup["atr"]) * float(setup["target_r"])
        / float(setup["entry"])))
    tags.append(f"First target move {first_target_move_pct:.2f}%")
    if five_minute_shadow:
        tags.append(f"5m volume ratio {setup['volume_ratio']:.2f}")
        tags.append(
            f"Barbell 70% @ {setup['target_r']:.2f}R, "
            f"runner 30% @ {runner_target:.2f}R")
    return {
        "symbol": symbol, "direction": direction, "decision": direction,
        "confidence": "HIGH", "risk_score": 1,
        "reason": (f"Forward stock X-Perp shadow module: {setup['module']}"
                   if five_minute_shadow
                   else f"Frozen stock X-Perp module: {setup['module']}"),
        "counter": "The recent direct-venue regime may change after entry",
        "current_price": setup["entry"], "market_price": setup["entry"],
        "atr": setup["atr"], "fixed_stop_atr": 1.0,
        "fixed_target_r": setup["target_r"], "entry_source": "MARKET",
        # Frozen forward-only exit contract selected on dev and confirmed on
        # validation + untouched hidden data.  Persisting it prevents the
        # global 15m trail from changing this 5m paper experiment on restart.
        "fixed_runner_target_r": runner_target,
        "strategy_tp1_close_frac": .70 if five_minute_shadow else None,
        "strategy_runner_mode": "fixed_be" if five_minute_shadow else None,
        "strategy_bar_seconds": 300 if five_minute_shadow else None,
        "strategy_entry_bar_ts": (
            float(setup["signal_bar_ts"]) + 300
            if five_minute_shadow else None),
        "strategy_stop_on_close": False if five_minute_shadow else None,
        "strategy_expire_at": expire_at,
        # Stored in a separate paper-only table.  The order and Telegram paths
        # continue using the frozen two-target contract above.
        "shadow_exit_variant": shadow_exit_variant,
        "entry_low": setup["entry"], "entry_high": setup["entry"],
        "mtf_score": 18, "mtf_score_max": 18, "rsi": 50,
        "volume_ratio": 1.0, "session": "NEW_YORK",
        "swing_trend": "bull" if direction == "LONG" else "bear",
        "signals": tags,
        "source": ("stock_venue_shadow_5m" if five_minute_shadow
                   else "stock_venue_regime"),
        "signal_bar_ts": float(setup["signal_bar_ts"]),
        "_shadow_only": five_minute_shadow or DEPLOYMENT_MODE == "shadow",
        "_five_minute_shadow": five_minute_shadow,
    }


def _native_xperp_analysis(setup: dict, market_price: float) -> dict:
    """Translate one frozen native setup into the paper-signal contract."""
    price = float(market_price)
    if not math.isfinite(price) or price <= 0:
        raise ValueError("invalid native X-Perp market price")
    direction = str(setup["direction"])
    signal_bar = float(setup["signal_bar_ts"])
    z_score = float(setup["cross_z"])
    atr_fraction = float(setup["atr14_fraction"])
    target_r = float(setup["target_r"])
    live_ready = (
        DEPLOYMENT_MODE == "live"
        and AUTOTRADE_ENABLED
        and _stock_forward_health()["ready"]
    )
    return {
        "symbol": setup["symbol"],
        "direction": direction,
        "decision": direction,
        "confidence": "HIGH",
        "risk_score": 1,
        "reason": "Native stock X-Perp shadow cross-sectional reversal",
        "_decision_context": setup,
        "counter": "A cross-sectional extreme can continue before reverting",
        "current_price": price,
        "market_price": price,
        "atr": price * NATIVE_STOCK_STOP_FRACTION,
        "fixed_stop_atr": 1.0,
        "fixed_target_r": target_r,
        "entry_source": "MARKET",
        "strategy_tp1_close_frac": 1.0,
        "strategy_runner_mode": "single_target",
        # Observe market-entry paper signals from their actual publication
        # time on one-minute X-Perp candles.  The old 15m monitor included the
        # pre-publication part of the entry candle and could score a price
        # touch that happened before the signal existed.
        "strategy_bar_seconds": 60,
        "strategy_entry_bar_ts": signal_bar + 900,
        "strategy_stop_on_close": False,
        "strategy_max_bars": int(setup["hold_bars"]) * 15,
        "strategy_expire_at": signal_bar + 900 * (int(setup["hold_bars"]) + 1),
        "entry_low": price,
        "entry_high": price,
        # Replayed next-bar price retained separately from the market quote.
        # Future reports can now attribute a stop to the filter or to entry
        # drift instead of treating both as the same failure.
        "zone_entry_price": float(setup["entry"]),
        "mtf_score": 18,
        "mtf_score_max": 18,
        "rsi": 50,
        "volume_ratio": 1.0,
        "session": "24_7",
        "swing_trend": "reversal",
        "signals": [
            f"Venue module {setup['module']}",
            f"Cross-sectional z {z_score:+.2f}",
            f"Two-bar move {100 * float(setup['signal_return']):+.2f}%",
            f"ATR14 {100 * atr_fraction:.2f}%",
            f"Basket trend 16 {100 * float(setup['basket_trend_16']):+.2f}%",
            f"Basket trend 32 {100 * float(setup['basket_trend_32']):+.2f}%",
            f"Basket trend 64 {100 * float(setup['basket_trend_64']):+.2f}%",
            f"Basket trend 96 {100 * float(setup['basket_trend_96']):+.2f}%",
            ("Liquid universe 8x6 "
             f"{100 * float(setup['liquid_universe_ratio']):.1f}%"),
            (f"Backing level {int(setup['backing_level_lookback_bars'])} bars: "
             f"{float(setup['backing_level']):.8g}"),
            f"Universe {int(setup['universe_n'])}",
            f"Routed price move target {target_r:.2f}% / stop 1.00%",
        ],
        "source": "stock_xperp_native_shadow",
        "signal_bar_ts": signal_bar,
        "_quality_rank": float(setup["_quality_rank"]),
        # A live deployment is necessary but insufficient: fresh forward
        # outcomes from this exact route must still have positive expectancy.
        # The signal remains observable in PAPER while that evidence recovers.
        "_shadow_only": not live_ready,
        "_native_xperp_shadow": True,
    }


def _publish_stock_venue_candidates(
        candidates: list[tuple[dict, int]],
        open_direction_counts: dict[str, int] | None = None,
        diagnostics: dict[str, int] | None = None, *,
        instruments: dict[str, str] | None = None) -> int:
    """Publish at most the historically replayed number of entries per scan."""
    reject_counts = diagnostics if diagnostics is not None else {}

    def reject(setup_id: int, reason: str) -> None:
        reject_counts[reason] = int(reject_counts.get(reason, 0)) + 1
        mark_setup_blocked(setup_id, reason)

    published = 0
    direction_counts = dict(open_direction_counts or {})
    scan_count = 0
    native_recent_hour_count = 0
    native_recent_direction_counts = {"LONG": 0, "SHORT": 0}
    if candidates:
        try:
            now = time.time()
            scan_bucket = int(time.time() // 900)
            recent_rows = get_recent_signals(limit=100)
            scan_count = sum(
                int(float(row.get("opened_at") or 0) // 900) == scan_bucket
                for row in recent_rows)
            native_recent_hour_count = sum(
                _is_native_xperp_signal(row)
                and float(row.get("opened_at") or 0) > now - 3600
                for row in recent_rows)
            for row in recent_rows:
                direction = str(row.get("direction") or "")
                if (direction in native_recent_direction_counts
                        and _is_native_xperp_signal(row)
                        and float(row.get("opened_at") or 0) > now - 3600):
                    native_recent_direction_counts[direction] += 1
        except Exception as exc:
            log.warning("Stock venue persistent scan count unavailable: %s", exc)
            scan_count = VENUE_MAX_SIGNALS_PER_SCAN
            native_recent_hour_count = NATIVE_XPERP_ROLLING_HOUR_CAP
            native_recent_direction_counts = {
                "LONG": NATIVE_XPERP_ROLLING_DIRECTION_HOUR_CAP,
                "SHORT": NATIVE_XPERP_ROLLING_DIRECTION_HOUR_CAP,
            }
    source_priority = {
        "stock_xperp_native_shadow": 0,
        "stock_venue_regime": 1,
        "stock_venue_shadow_5m": 2,
    }
    ordered = sorted(candidates, key=lambda item: (
        source_priority.get(item[0].get("source", "stock_venue_regime"), 1),
        float(item[0].get("_quality_rank", 0.0)),
        item[0].get("symbol", ""), item[0].get("direction", "")))
    for analysis, setup_id in ordered:
        native = analysis.get("source") == "stock_xperp_native_shadow"
        direction = analysis.get("direction", "")
        blackout, blackout_reason = is_earnings_blackout(
            analysis.get("symbol", ""))
        if blackout:
            reject(setup_id, "earnings_blackout")
            log.info("Stock setup blocked for %s: %s",
                     analysis.get("symbol", ""), blackout_reason)
            continue
        if (native
                and native_recent_hour_count >= NATIVE_XPERP_ROLLING_HOUR_CAP):
            reject(setup_id, "rolling_hour_cap")
            continue
        if (native and native_recent_direction_counts.get(direction, 0)
                >= NATIVE_XPERP_ROLLING_DIRECTION_HOUR_CAP):
            reject(setup_id, "rolling_direction_hour_cap")
            continue
        if scan_count >= VENUE_MAX_SIGNALS_PER_SCAN:
            # This persistent block prevents the same 15m candle from being
            # offered again by the next five-minute scheduler tick.
            reject(setup_id, "scan_cap")
            continue
        if direction_counts.get(direction, 0) >= MAX_SAME_DIRECTION_POSITIONS:
            reject(setup_id, "dir_cap")
            continue
        entry_bar = analysis.get("strategy_entry_bar_ts")
        if (native and entry_bar
                and time.time() - float(entry_bar) > NATIVE_XPERP_MAX_SIGNAL_AGE_SECONDS):
            reject(setup_id, "stale_at_publish")
            continue
        # Native PAPER outcomes can qualify the route for LIVE. Give those
        # signals the same publication checks, including during a forward pause.
        if instruments is not None and entry_bar and (native or not analysis.get('_shadow_only', True)):
            from src.publication_book import publication_book
            symbol = analysis['symbol'].removesuffix('USDT')
            inst_id = instruments.get(symbol)
            snapshot = None
            observed_at = None
            quote_receipts = []
            if inst_id:
                def fetch_publication_book():
                    try:
                        return _okx_trade.get_order_book(inst_id, timeout=1.0)
                    finally:
                        quote_receipts.append(str(round(time.time() * 1000)))

                wide, snapshot, observed_at = publication_book(
                    fetch_publication_book,
                    clock=time.time,
                )
                if snapshot is not None:
                    analysis['_publication_book'] = (snapshot, observed_at)
            else:
                wide = False
            late = time.time() - float(entry_bar) >= NATIVE_XPERP_MAX_SIGNAL_AGE_SECONDS
            if native:
                log.info("Stock publication book setup=%s symbol=%s bar=%s direction=%s "
                         "receipts_ms=%s checked_ms=%s spread_bps=%s wide=%s late=%s",
                         setup_id, analysis['symbol'], entry_bar, direction, ','.join(quote_receipts) or 'none',
                         round(observed_at * 1000) if observed_at is not None else 'none',
                         round(snapshot.spread_bps, 4) if snapshot is not None else 'unknown', wide, late)
            if wide or late:
                reason = 'stale_at_publish' if late else 'spread_at_publish'
                reject(setup_id, reason)
                continue
            if native:
                # PAPER counts toward live readiness. A ticker print, stale
                # book, or still-wide snapshot cannot price a new entry.
                if snapshot is None or snapshot.spread_bps > MAX_ENTRY_SPREAD * 10_000:
                    reject(setup_id, "book_unconfirmed_at_publish")
                    continue
                executable = snapshot.best_ask if direction == "LONG" else snapshot.best_bid
                context = analysis.get("_decision_context")
                if context is not None and not backing_level_allows_entry(context, executable):
                    reject(setup_id, "backing_level_at_publish")
                    continue
                analysis.update(current_price=executable, market_price=executable,
                                entry_low=executable, entry_high=executable,
                                atr=executable * NATIVE_STOCK_STOP_FRACTION)
        if not send_signal(analysis):
            reject(setup_id, "send_failed")
            continue
        mark_setup_sent(setup_id)
        _cache_signal(analysis["symbol"], analysis["direction"])
        signal_id = analysis.get("_signal_id")
        if signal_id:
            link_setup_to_signal(setup_id, signal_id)
            if native:
                context = analysis.get("_decision_context") or {}
                peers = context.get("active_peer_count")
                aligned = context.get("active_peer_aligned_count")
                z = context.get("active_peer_z")
                if peers is not None and aligned is not None:
                    log.info("stock active peer audit signal=%s symbol=%s active=%s aligned=%s "
                             "own_active_bars=%s active_z=%s would_skip=%s",
                             signal_id, analysis["symbol"], peers, aligned,
                             context.get("own_recent_traded_bars"), z,
                             peers*2 <= aligned and z < 2 if z is not None else "unknown")
            if not analysis.get("_shadow_only", True):
                signal = get_signal_by_id(signal_id)
                if signal is None:
                    log.error("Live signal %s disappeared before autotrade", signal_id)
                else:
                    if native:
                        context = analysis.get("_decision_context") or {}
                        signal = dict(signal, _native_backing_level=context.get("backing_level"))
                    autotrader.open_positions_for_signal(signal)
        published += 1
        scan_count += 1
        if native:
            native_recent_hour_count += 1
            native_recent_direction_counts[direction] = (
                native_recent_direction_counts.get(direction, 0) + 1)
        direction_counts[direction] = direction_counts.get(direction, 0) + 1
    return published


def _record_candidate_decision_books(
        candidates: list[tuple[dict, int]]) -> None:
    """Collect public books for PAPER and rejected candidates after publishing.

    The account thread may later replace this with the exact executable
    pre-entry book after a protected fill. Recording every decision first keeps
    skipped live entries measurable without delaying entry.
    """
    if not candidates:
        return
    try:
        instruments = get_xperp_instruments()
    except Exception as exc:
        log.warning("Decision-book instrument map unavailable: %s", exc)
        return
    for analysis, setup_id in candidates:
        symbol = str(analysis.get("symbol") or "")
        base = symbol[:-4] if symbol.endswith("USDT") else symbol
        inst_id = instruments.get(base)
        if not setup_id or not inst_id:
            continue
        try:
            spec = _okx_trade.get_xperp_spec(inst_id)
            if not spec:
                continue
            preflight = analysis.get('_publication_book')
            if preflight:
                snap, book_observed_at = preflight
                depth_usd = snap.depth_usd * float(spec['ctVal'])
            else:
                book = _okx_trade.get_order_book(inst_id)
                book_observed_at = time.time()
                if not book:
                    continue
                snap = order_book_snapshot(book, spec['ctVal'])
                depth_usd = snap.depth_usd
            record_setup_decision_book(
                setup_id, spread_bps=snap.spread_bps,
                depth_usd=depth_usd, imbalance=snap.imbalance,
                observed_at=book_observed_at)
        except Exception as exc:
            log.warning("Decision-book snapshot failed for %s: %s", symbol, exc)


def _persist_native_scan_audit(payload: dict) -> None:
    """Keep the latest scan explainable after a worker restart or quiet week."""
    strategy = payload.get("strategy") or {}
    log.info("Native X-Perp scan funnel %s", json.dumps({
        "signal_bar": strategy.get("signal_time"),
        "result": payload["result"],
        "strategy_result": strategy.get("result"),
        "fetched": payload.get("fetched"),
        "targets": payload.get("targets"),
        "raw_setups": payload.get("raw_setups"),
        "strategy_rejects": strategy.get("rejected", {}),
        "portfolio_rejects": payload.get("portfolio_rejects", {}),
        "publish_candidates": payload.get("publish_candidates"),
        "publication_rejects": payload.get("publish_rejects", {}),
        "published": payload.get("published"),
    }, separators=(",", ":")))
    try:
        set_bot_state("native_scan_audit", json.dumps(payload, ensure_ascii=False))
        timing = strategy.get("timing") or {}
        if {"load_seconds", "setup_seconds", "setup_ready_at"} <= timing.keys():
            set_bot_state("native_scan_last_timing", json.dumps(timing))
    except Exception as exc:
        log.warning("Native scan audit persistence failed: %s", exc)


def _native_closed_minute_activity(symbol: str, signal_bar: int, frame: dict) -> dict | None:
    """Use only confirmed contract volume belonging to the signal candle."""
    clocks = frame.get("time") or ()
    contracts = frame.get("volume_contracts") or ()
    confirmations = frame.get("confirmed") or ()
    if not clocks or not contracts or not confirmations or clocks[-1] != signal_bar or confirmations[-1] != 1:
        return None
    begin = int(signal_bar)
    try:
        from src.binance_client import get_xperp_entry_minutes
        from src.stock_structure_observer import closed_minute_activity

        rows = [list(row) for row in get_xperp_entry_minutes(symbol, begin, begin + 900)]
        return closed_minute_activity(rows, begin + 900, float(contracts[-1]))
    except Exception as exc:
        log.debug("Native closed minute activity unavailable for %s (%s)", symbol, type(exc).__name__)
        return None


def _run_native_xperp_shadow_scan() -> None:
    """Publish only the frozen 44-symbol native route as paper signals."""
    if not NATIVE_XPERP_SHADOW_ENABLED:
        return
    if _native_xperp_daily_loss_pause():
        _persist_native_scan_audit({
            "ts": time.time(), "result": "daily_loss_pause",
            "loss_pause_streak": NATIVE_XPERP_LOSS_PAUSE_STREAK,
            "daily_loss_r_cap": NATIVE_XPERP_DAILY_LOSS_R_CAP,
        })
        log.warning(
            "Native X-Perp daily loss pause active (streak cap %s, daily loss cap %s R)",
            NATIVE_XPERP_LOSS_PAUSE_STREAK, NATIVE_XPERP_DAILY_LOSS_R_CAP)
        return
    if _native_xperp_premarket_regime_pause():
        _persist_native_scan_audit({
            "ts": time.time(), "result": "premarket_liquidity_regime_pause",
            "premarket_regime_new_york_day": new_york_calendar_day(time.time()),
        })
        log.warning("Native X-Perp shadow paused for the New York day after "
                    "an illiquid premarket crash regime")
        return
    scan_started = time.monotonic()
    instruments = get_xperp_instruments()
    available = set(instruments)
    targets = sorted(
        symbol for symbol in NATIVE_XPERP_SYMBOLS
        if symbol[:-4] in available)
    if len(targets) < 10:
        _persist_native_scan_audit({
            "ts": time.time(), "result": "insufficient_instruments",
            "available_instruments": len(available), "targets": len(targets),
        })
        log.warning("Native X-Perp shadow refused: only %s symbols available",
                    len(targets))
        return

    fetched = {}
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _fetch(symbol: str):
        # The regime gate reads 96 historical cross-sectional moves and every
        # move itself needs two earlier bars.  The previous limit of 80 made
        # ``basket_trends`` return None on every scan, so this route could never
        # emit a candidate even though its unit tests used 120 bars.
        return symbol, get_klines_xperp(
            symbol, limit=NATIVE_XPERP_REQUIRED_HISTORY_BARS)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_fetch, symbol) for symbol in targets]
        for future in as_completed(futures):
            try:
                symbol, candles = future.result()
                if candles:
                    fetched[symbol] = candles
            except Exception as exc:
                log.warning("Native X-Perp candle fetch failed: %s", exc)

    now = time.time()
    fetch_finished = time.monotonic()
    strategy_audit = {}
    setups = native_shadow_setups(
        fetched, now=now, diagnostics=strategy_audit)
    signal_bar_ts = strategy_audit.get("signal_time")
    peer_evidence = active_peer_evidence(fetched, signal_bar_ts) if setups and signal_bar_ts is not None else {}
    long_peer_moves = (active_peer_hour_moves(fetched, signal_bar_ts)
                       if signal_bar_ts is not None and any(s["direction"] == "LONG" for s in setups) else {})
    strategy_audit["timing"] = {
        "load_seconds": round(fetch_finished - scan_started, 3),
        "setup_seconds": round(time.monotonic() - fetch_finished, 3),
        "setup_ready_at": time.time(),
    }
    if strategy_audit.get("premarket_regime_trigger"):
        regime_day = str(strategy_audit["premarket_regime_new_york_day"])
        set_bot_state(_NATIVE_XPERP_PREMARKET_REGIME_DAY_KEY, regime_day)
        bar_lengths = [len(row.get("close") or [])
                       for row in fetched.values()]
        _persist_native_scan_audit({
            "ts": now,
            "result": "premarket_liquidity_regime_trigger",
            "available_instruments": len(available),
            "targets": len(targets),
            "fetched": len(fetched),
            "required_history_bars": NATIVE_XPERP_REQUIRED_HISTORY_BARS,
            "minimum_fetched_bars": min(bar_lengths) if bar_lengths else 0,
            "maximum_fetched_bars": max(bar_lengths) if bar_lengths else 0,
            "strategy": strategy_audit,
            "raw_setups": 0,
            "portfolio_rejects": {},
            "publish_rejects": {},
            "publish_candidates": 0,
            "published": 0,
        })
        log.warning("Native X-Perp shadow latched the illiquid premarket "
                    "crash pause for New York day %s", regime_day)
        return
    active_rows = get_open_signals()
    active = {row["symbol"] for row in active_rows}
    blocked = {row["symbol"] for row in get_active_symbol_blocks()}
    open_direction_counts = {
        direction: sum(row.get("direction") == direction for row in active_rows)
        for direction in ("LONG", "SHORT")
    }
    candidates = []
    minute_activity_audit = {"verified": 0, "unverified": 0}
    portfolio_rejects = {
        "already_open": 0, "symbol_blocked": 0, "duplicate_bar": 0,
        "backing_level_crossed": 0, "cooldown": 0, "market_unavailable": 0,
        "broad_stock_selloff": 0, "quiet_signal_candle": 0,
    }
    for setup in setups:
        symbol = setup["symbol"]
        setup.update(peer_evidence.get(symbol, {}))
        setup.update(exit_range_evidence(fetched.get(symbol), setup.get("signal_bar_ts")))
        if setup["direction"] == "LONG":
            setup.update(long_breadth_evidence(long_peer_moves, symbol))
        if symbol in active:
            portfolio_rejects["already_open"] += 1
            continue
        if symbol in blocked:
            portfolio_rejects["symbol_blocked"] += 1
            continue
        try:
            market = get_xperp_price(symbol)
            if market is None:
                portfolio_rejects["market_unavailable"] += 1
                continue
            setup.update(market_observed_at=time.time(),market_reference_price=float(market),
                market_sample_kind='ticker_last')
            analysis = _native_xperp_analysis(setup, float(market))
            setup_id = log_setup_candidate_once(analysis)
            if not setup_id:
                portfolio_rejects["duplicate_bar"] += 1
                continue
            analysis["_setup_log_id"] = setup_id
            if not backing_level_allows_entry(setup, float(market)):
                portfolio_rejects["backing_level_crossed"] += 1
                mark_setup_blocked(setup_id, "backing_level")
                continue
            if setup.get("long_breadth_blocked"):
                portfolio_rejects["broad_stock_selloff"] += 1
                mark_setup_blocked(setup_id, "broad_stock_selloff")
                continue
            if _venue_signal_on_cooldown(symbol, analysis["direction"], now):
                portfolio_rejects["cooldown"] += 1
                mark_setup_blocked(setup_id, "cooldown")
                continue
            activity = _native_closed_minute_activity(symbol, setup["signal_bar_ts"], fetched.get(symbol, {}))
            minute_activity_audit["verified" if activity is not None else "unverified"] += 1
            if activity is not None and (activity["active_minutes"] < 3 or activity["newest_traded_minute"] > 2):
                portfolio_rejects["quiet_signal_candle"] += 1
                mark_setup_blocked(setup_id, "quiet_signal_candle")
                log.info("Native stock minute activity refused setup=%s instrument=%s minutes=%s age_minutes=%s",
                         setup_id, symbol, activity["active_minutes"], activity["newest_traded_minute"])
                continue
            candidates.append((analysis, setup_id))
        except Exception as exc:
            log.warning("Native X-Perp setup failed for %s: %s", symbol, exc)
    publish_rejects = {}
    strategy_audit["closed_minute_activity"] = minute_activity_audit
    published = _publish_stock_venue_candidates(
        candidates, open_direction_counts, publish_rejects, instruments=instruments)
    _record_candidate_decision_books(candidates)
    bar_lengths = [len(row.get("close") or []) for row in fetched.values()]
    audit = {
        "ts": now,
        "result": ("published" if published else
                   "qualified_but_not_published" if candidates else
                   strategy_audit.get("result", "no_candidates")),
        "available_instruments": len(available),
        "targets": len(targets),
        "fetched": len(fetched),
        "required_history_bars": NATIVE_XPERP_REQUIRED_HISTORY_BARS,
        "minimum_fetched_bars": min(bar_lengths) if bar_lengths else 0,
        "maximum_fetched_bars": max(bar_lengths) if bar_lengths else 0,
        "strategy": strategy_audit,
        "raw_setups": len(setups),
        "portfolio_rejects": portfolio_rejects,
        "publish_rejects": publish_rejects,
        "publish_candidates": len(candidates),
        "published": published,
        "open_long": open_direction_counts.get("LONG", 0),
        "open_short": open_direction_counts.get("SHORT", 0),
    }
    _persist_native_scan_audit(audit)
    _last_scan_stats.update(
        coins=len(fetched), setups=len(setups), fresh=len(candidates),
        enriched=len(candidates), sent=published, ts=now)
    log.info(
        "Native X-Perp shadow scan complete: %s/%s symbols, %s candidates, "
        "%s paper signals", len(fetched), len(targets), len(candidates), published)


def _run_stock_venue_strategy_scan() -> None:
    """Run only the frozen stock X-Perp router and publish paper signals."""
    from src.market_hours import is_market_open
    # The admin toggle has to reach this scan too, or it is a control that
    # silently does nothing. Same order the old scan used: regular session,
    # then the all-or-nothing off-session switch, then the measured windows.
    if (not is_market_open() and not _off_session_enabled()
            and not _in_extended_window()):
        log.info("Stock venue scan skipped: US market is closed")
        return
    if STOCK_VENUE_FILTER_MODE == "off":
        log.warning("Stock venue scan disabled by STOCK_VENUE_FILTER_MODE=off")
        return
    if _venue_daily_loss_pause():
        log.warning("Stock venue scan paused after %s consecutive UTC-day stops",
                    VENUE_LOSS_PAUSE_STREAK)
        return

    available = set(get_xperp_instruments())
    targets = sorted(s for s in AUDITED_SYMBOLS if s[:-4] in available)
    fetch_symbols = sorted(set(targets) | {"QQQUSDT", "SPYUSDT"})
    fetched = {}
    fetched_5m = {}

    from concurrent.futures import ThreadPoolExecutor, as_completed
    def _fetch(symbol: str):
        fifteen = get_klines_xperp(symbol, limit=3000)
        five = (get_klines_xperp(symbol, limit=110, interval="5m")
                if DEPLOYMENT_MODE == "shadow"
                and symbol in STOCK_5M_SHADOW_SYMBOLS else None)
        return symbol, fifteen, five
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(_fetch, symbol) for symbol in fetch_symbols]):
            try:
                symbol, candles, candles_5m = future.result()
                if candles:
                    fetched[symbol] = candles
                if candles_5m:
                    fetched_5m[symbol] = candles_5m
            except Exception as exc:
                log.warning("Stock venue candle fetch failed: %s", exc)

    qqq, spy = fetched.get("QQQUSDT"), fetched.get("SPYUSDT")
    qqq_5m = fetched_5m.get("QQQUSDT")
    if not qqq or not spy:
        log.warning("Stock venue scan refused: QQQ/SPY context is unavailable")
        return
    active_rows = get_open_signals()
    active = {row["symbol"] for row in active_rows}
    open_direction_counts = {
        direction: sum(row.get("direction") == direction for row in active_rows)
        for direction in ("LONG", "SHORT")
    }
    # Blocked tickers are skipped here too. The admin panel could block a symbol
    # and the scan would keep publishing it, which made the control a placebo.
    blocked = {row["symbol"] for row in get_active_symbol_blocks()}
    if blocked:
        log.info("Stock venue scan: %d blocked symbol(s) skipped", len(blocked))
    candidates = []
    for symbol in targets:
        candles = fetched.get(symbol)
        if not candles or symbol in active or symbol in blocked:
            continue
        try:
            market = get_xperp_price(symbol) or float(candles["close"][-1])
            rows = stock_venue_setups(
                candles, qqq, spy, market_price=float(market),
                profile=STOCK_VENUE_FILTER_PROFILE, symbol=symbol,
            )
            fresh_production = False
            for row in rows:
                row.setdefault("signal_bar_ts", candles["time"][-1])
                analysis = _stock_venue_analysis(symbol, row)
                setup_id = log_setup_candidate_once(analysis)
                if not setup_id:
                    continue
                analysis["_setup_log_id"] = setup_id
                if _venue_signal_on_cooldown(symbol, analysis["direction"]):
                    mark_setup_blocked(setup_id, "cooldown")
                    continue
                candidates.append((analysis, setup_id))
                fresh_production = True
            candles_5m = fetched_5m.get(symbol)
            if (not fresh_production and DEPLOYMENT_MODE == "shadow"
                    and qqq_5m and candles_5m):
                five_minute = stock_five_minute_shadow_setup(
                    candles_5m, qqq_5m,
                    entry_time=float(candles_5m["time"][-1]) + 300,
                    market_price=float(market), symbol=symbol)
                if five_minute:
                    analysis = _stock_venue_analysis(symbol, five_minute)
                    setup_id = log_setup_candidate_once(analysis)
                    if setup_id:
                        analysis["_setup_log_id"] = setup_id
                        if _venue_signal_on_cooldown(symbol, analysis["direction"]):
                            mark_setup_blocked(setup_id, "cooldown")
                        else:
                            candidates.append((analysis, setup_id))
        except Exception as exc:
            log.warning("Stock venue strategy failed for %s: %s", symbol, exc)
    published = _publish_stock_venue_candidates(candidates, open_direction_counts)
    _record_candidate_decision_books(candidates)
    _last_scan_stats.update(coins=len(targets), setups=published, fresh=published,
                            ts=time.time())
    log.info("Stock venue scan complete: %s symbols, %s candidates, %s paper signals",
             len(targets), len(candidates), published)


def run_scan():
    """Publish paper signals from the frozen X-Perp router.

    The old SMC scan was removed on 2026-09-16: it is not a fallback, it is a
    different strategy, and keeping it reachable meant two books could publish
    into the same tables. This is now the only scan path.
    """
    with _portfolio_state_lock:
        try:
            _check_open_signals()
        except Exception as exc:
            # Exposure and the loss-pause streak are unknown until open signals
            # have been reconciled. Failing closed prevents a stale book from
            # admitting a new batch after stops or while positions are open.
            log.warning("Stock venue scan refused: open-signal reconciliation failed: %s", exc)
            return None
        if NATIVE_XPERP_SHADOW_ENABLED:
            return _run_native_xperp_shadow_scan()
        return _run_stock_venue_strategy_scan()


# ── Morning digest ────────────────────────────────────────────────────────────
def run_morning_digest():
    """Fetch last 18h headlines + today's high-impact econ calendar, send pre-market."""
    log.info("=== Morning digest started ===")
    try:
        digest = get_daily_digest()

        # Fold in today's HIGH-impact econ events (CPI/FOMC/NFP...) — the
        # single most actionable pre-market heads-up for equities, previously
        # only visible via the separate "📰 Новости на сегодня" button.
        try:
            day = get_day_events(max_events=10)
            high = [e for e in day["events"] if e["impact"] == "high" and not e["passed"]]
            cal_lines = []
            for e in high:
                ru, _note = _ru_event(e["title"])
                when = ("весь день" if e["all_day"] or not e["when_utc"]
                        else e["when_utc"].astimezone(_riga_tz()).strftime("%H:%M"))
                cc = f"{e['country']} " if e["country"] else ""
                cal_lines.append(f"🔴 {cc}{ru} — {when} (Рига)")
            digest["calendar"] = cal_lines
        except Exception as e:
            log.warning(f"Morning digest: calendar merge failed: {e}")

        send_morning_digest(digest)
        log.info(
            f"Morning digest sent — {len(digest.get('items', []))} items, "
            f"{len(digest.get('calendar', []))} high-impact events, "
            f"overall={digest.get('overall')}"
        )
    except Exception as e:
        log.error(f"Morning digest failed: {e}")


# ── Daily prayer (Mon–Fri 08:00 Riga) ────────────────────────────────────────
def run_daily_prayer():
    """Send the morning Dimoslav prayer with commandments button."""
    log.info("=== Daily prayer started ===")
    try:
        ok = send_daily_prayer()
        log.info(f"Daily prayer {'sent' if ok else 'FAILED'}")
    except Exception as e:
        log.error(f"Daily prayer failed: {e}")


# ── Evening prayer (Mon–Fri 23:50 Riga) ──────────────────────────────────────
def run_evening_prayer():
    """Send the evening Dimoslav prayer with ritual button."""
    log.info("=== Evening prayer started ===")
    try:
        ok = send_evening_prayer()
        log.info(f"Evening prayer {'sent' if ok else 'FAILED'}")
    except Exception as e:
        log.error(f"Evening prayer failed: {e}")


# ── Weekly digest (Sunday 22:00 Riga = 19:00 UTC summer) ─────────────────────
def run_weekly_digest():
    """Collect 7-day trade stats, generate Groq commentary, send to Telegram."""
    log.info("=== Weekly digest started ===")
    try:
        stats = get_weekly_stats()
        commentary = generate_weekly_commentary(stats)
        send_weekly_digest(stats, commentary)
        log.info(
            f"Weekly digest sent — {stats['n_total']} trades, "
            f"WR={stats['wr']}%, R={stats['total_r']:+.2f}"
        )
    except Exception as e:
        log.error(f"Weekly digest failed: {e}")


# ── Self-ping (keeps Render free tier awake) ──────────────────────────────────
def _app_url() -> str:
    """Return the public URL of this deployment from any known env var."""
    for key in ("APP_URL", "RENDER_EXTERNAL_URL", "RAILWAY_PUBLIC_DOMAIN"):
        val = os.environ.get(key, "").strip().rstrip("/")
        if val:
            # RAILWAY_PUBLIC_DOMAIN gives just the domain, add https://
            if not val.startswith("http"):
                val = f"https://{val}"
            return val
    return ""


def _self_ping():
    """Ping own health endpoint every 4 minutes to keep the service alive."""
    url = _app_url()
    if not url:
        log.info("No APP_URL set — self-ping disabled (local run)")
        return
    while True:
        time.sleep(240)  # 4 minutes
        try:
            _requests.get(f"{url}/", timeout=10)
            log.info("Self-ping OK")
        except Exception as e:
            log.warning(f"Self-ping failed: {e}")


# ── Webhook setup ────────────────────────────────────────────────────────────
_webhook_registered = False


def _telegram_webhook_secret():
    if not TELEGRAM_TOKEN:
        return ""
    return hmac.new(TELEGRAM_TOKEN.encode(), b"tusa-stocks:webhook:v1", hashlib.sha256).hexdigest()


def _setup_webhook():
    """Register Telegram webhook so bot can receive messages."""
    global _webhook_registered
    if _webhook_registered:
        return
    url = _app_url()
    secret = _telegram_webhook_secret()
    if not url or not secret:
        return
    webhook_url = f"{url}/webhook"
    try:
        resp = _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/setWebhook",
            json={"url": webhook_url, "secret_token": secret},
            timeout=10,
        )
        _webhook_registered = resp.status_code == 200 and resp.json().get("ok") is True
        if _webhook_registered:
            log.info("Authenticated Telegram webhook registration confirmed")
        else:
            log.warning("Telegram webhook registration refused (HTTP %s)", resp.status_code)
    except Exception as exc:
        log.warning("Webhook setup failed (%s)", type(exc).__name__)


# ── Startup ───────────────────────────────────────────────────────────────────
def _monitor_open_signals():
    """Lightweight 1-min job: check open trades for TP1/SL/BE hits. 24/7."""
    try:
        with _portfolio_state_lock:
            _check_open_signals()
    except Exception as e:
        log.warning(f"Open-signal monitor failed: {e}")
    # Real exchange position state, independent of the engine's own (slower,
    # kline-based) status detection — catches SL/TP/trail fires within one
    # cycle instead of waiting minutes for _check_open_signals to notice.
    try:
        autotrader.poll_exchange_closes()
    except Exception as e:
        log.warning(f"Autotrade exchange-close poll failed: {e}")


# Each (csv, flag) seeds once. Add new batches as new tuples — already-seeded
# batches skip via their own bot_state flag, so redeploys never re-seed and new
# batches load independently of old ones.
_BT_SEED_DIR = os.path.dirname(os.path.abspath(__file__))
_BT_SEED_BATCHES = [
    ("backtest_seed_stocks.csv", "bt_seed_stocks_v5_done"),
]

# Bump whenever the seed CSV is regenerated under different trade geometry or a
# corrected cost/exit model. Priors are per-ticker base rates ("setups shaped
# like this resolved TP1 X% of the time"), so they are only meaningful while the
# geometry that produced them matches what the bot trades live — a mismatch
# feeds Claude a systematically wrong prior. On a generation change every
# source='backtest' row is wiped before the new batch loads, so a redeployed bot
# converges to exactly one generation instead of stacking contradictory ones.
#   v1: original run          (BACKTEST_TP_WINDOW unit bug, 12h not 48h)
#   v2: TP-window fixed       (WR 73.9%, +0.475R/tr)
#   v3: fee corrected to OKX's real 0.05% taker + TP1_R_MULT 1.0 -> 0.7
#   v4: expiry made session-aware + 5-day calendar ceiling, matching live
#   v5: TP1_R_MULT reverted 0.7 -> 1.0 (final geometry)
#       (1676tr, WR 73.9%, +0.591R/tr)
_BT_SEED_GENERATION = "v5"


def start_bot():
    log.info("Starting TUSA Stocks Bot...")
    # Data source diagnostics — OKX public API (EU region: no geoblock, no proxy)
    _okx_base = os.environ.get("OKX_BASE_URL", "")
    log.info(f"Data source: OKX{' via '+_okx_base if _okx_base else ' (default hosts)'}")

    # Initialise signal-tracking DB
    try:
        init_db()
        log.info("Database initialised")
    except Exception as e:
        log.warning(f"DB init failed: {e}")

    # One-shot Claude memory seeding from historical backtest (2024+)
    # Cooldowns survive redeploys (2026-08-03) — load before the first scan.
    _cooldowns_load()

    # Self-healing backfill (ported 2026-07-31): link pre-fix sent setup_log
    # rows to their real signal so the next shadow-tracker tick corrects any
    # wrong independently-simulated outcome. Cheap, idempotent, self-limiting.
    try:
        _n = backfill_setup_signal_links()
        if _n:
            log.info(f"Linked {_n} pre-fix sent setup(s) to their real signal")
        # Resolve immediately rather than waiting for the 15-min tick.
        _r = resolve_sent_setups_from_signals()
        if _r:
            log.info(f"Corrected {_r} sent setup outcome(s) from real signals at boot")
    except Exception as e:
        log.warning(f"Setup-signal backfill failed: {e}")

    # Dedup guard: only send once per 60s per container (prevents
    # double-message during Render zero-downtime deploys where old + new
    # instances briefly overlap).
    _flag = "/tmp/tusa_started"
    try:
        skip = False
        if os.path.exists(_flag):
            if time.time() - os.path.getmtime(_flag) < 60:
                skip = True
        if not skip:
            open(_flag, "w").close()
            send_status(
                "🤖 *Stocks Bot Online*\n"
                f"Профиль `{_active_strategy_label()}`, "
                f"скан: {_scan_cadence_ru()}.\n"
                f"{_execution_state_text()}.\n"
                "Нейросеть не принимает решений."
            )
    except Exception as e:
        log.warning(f"Could not send startup message: {e}")

    # APScheduler's default misfire_grace_time is ONE SECOND: a job whose
    # run time slips by more than that is dropped outright, not run late.
    # For this process that meant the 1-min position monitor could simply
    # not run - leaving an open trade with a stale exchange stop and no
    # trail update - and a dropped zone-watch tick meant entering later and
    # worse. Running late beats not running at all here. max_instances=1
    # still prevents two copies of the same job overlapping, and coalesce
    # collapses a backlog into a single run rather than a burst.
    scheduler = BackgroundScheduler(
        daemon=True,
        job_defaults={"max_instances": 1, "coalesce": True,
                      "misfire_grace_time": 60},
    )

    def _job_problem(event):
        kind = {EVENT_JOB_MISSED: "MISSED (ran too late, dropped)",
                EVENT_JOB_MAX_INSTANCES: "SKIPPED (previous run still going)",
                EVENT_JOB_ERROR: "ERROR"}.get(event.code, str(event.code))
        log.warning(f"Scheduler job {event.job_id}: {kind}")

    scheduler.add_listener(_job_problem,
                           EVENT_JOB_MISSED | EVENT_JOB_MAX_INSTANCES |
                           EVENT_JOB_ERROR)

    # Native signal scan at +10s after each 15m close, then one retry at +70s.
    # A live OKX boundary probe on 2026-11-03 found the prior X-Perp candle
    # confirmed by +2s.  The old +60s first scan needlessly moved the market
    # entry away from the audited next-bar open; unrelated +6/+11 minute scans
    # could only return stale setups because MAX_SIGNAL_AGE_SECONDS is 180.
    scheduler.add_job(
        run_scan, "cron",
        minute="0,1,15,16,30,31,45,46",
        second=10,
        timezone="UTC",
    )

    # TP/SL monitor — every 1 min, 24/7, lightweight (only price checks).
    scheduler.add_job(
        _monitor_open_signals, "cron",
        minute="*",
        timezone="UTC",
    )

    # Resolve candidates withheld by scan/direction/cooldown caps. This worker
    # records evidence only; it cannot publish a message or place an order.
    scheduler.add_job(
        _track_unsent_venue_setups, "cron",
        minute="3,18,33,48",
        timezone="UTC",
    )

    # Resolve the independent three-target paper variant one minute later so
    # it never competes with the primary setup tracker for network/DB time.
    scheduler.add_job(
        _track_shadow_exit_variants, "cron",
        minute="4,19,34,49",
        timezone="UTC",
    )

    # 09:00 America/New_York = 30 min before the 9:30 bell — pre-market
    # briefing right when it's actionable. Fixed leftover from the crypto
    # bot's 10:00 Riga slot (6+ hours before this bot's session even opens).
    # NY timezone self-adjusts for US DST regardless of Riga's own DST dates.
    scheduler.add_job(
        run_morning_digest, "cron",
        day_of_week="mon-fri", hour=9, minute=0,
        timezone="America/New_York",
    )

    # Morning prayer — Mon–Fri 08:00 Riga
    scheduler.add_job(
        run_daily_prayer, "cron",
        day_of_week="mon-fri", hour=8, minute=0,
        timezone="Europe/Riga",
    )

    # Evening prayer — Mon–Fri 23:50 Riga
    scheduler.add_job(
        run_evening_prayer, "cron",
        day_of_week="mon-fri", hour=23, minute=50,
        timezone="Europe/Riga",
    )

    # Weekly digest — Sunday 22:00 Riga (19:00 UTC summer / 20:00 UTC winter, DST auto)
    scheduler.add_job(
        run_weekly_digest, "cron",
        day_of_week="sun", hour=22, minute=0,
        timezone="Europe/Riga",
    )
    scheduler.add_job(_setup_webhook, 'interval', seconds=60,
                      id='telegram_webhook_setup', max_instances=1, coalesce=True)
    scheduler.add_job(prefetch_earnings_calendar, 'interval', minutes=5,
                      id='earnings_calendar_prefetch', max_instances=1, coalesce=True,
                      misfire_grace_time=120,
                      next_run_time=datetime.now(timezone.utc))
    scheduler.add_job(samsung_earnings_calendar.refresh, 'interval', minutes=5,
                      id='samsung_earnings_calendar_prefetch', max_instances=1, coalesce=True,
                      misfire_grace_time=120,
                      next_run_time=datetime.now(timezone.utc))
    if AUTOTRADE_ENABLED:
        scheduler.add_job(autotrader.maintain_equity_guards,'interval',seconds=60,
                          id='equity_guard_recovery',max_instances=1,coalesce=True)
        from src.entry_execution import audit_entry_fills
        scheduler.add_job(audit_entry_fills, 'interval', seconds=60,
                          id='entry_fill_verification', next_run_time=datetime.now(timezone.utc))
        from src.exit_execution import audit_exit_fills
        scheduler.add_job(audit_exit_fills, 'interval', seconds=60,
                          id='exit_fill_verification', max_instances=1, coalesce=True)
    if (os.getenv('STOCK_STRUCTURE_OBSERVER_ENABLED','1')=='1'
            or os.getenv('STOCK_MARK_CONTEXT_ENABLED','1')=='1'):
        from apscheduler.executors.pool import ThreadPoolExecutor as SchedulerPool
        scheduler.add_executor(SchedulerPool(1),alias='structure_research')
    if os.getenv('STOCK_STRUCTURE_OBSERVER_ENABLED','1')=='1':
        scheduler.add_job(_run_structure_quote_observer,'cron',minute='0,15,30,45',second=20,
                          timezone='UTC',id='structure_quote_observer',executor='structure_research',
                          max_instances=1,coalesce=True,next_run_time=datetime.now(timezone.utc))
    if os.getenv('STOCK_MARK_CONTEXT_ENABLED','1')=='1':
        scheduler.add_job(_run_liquid_mark_context,'cron',minute='0,15,30,45',second=40,
                          timezone='UTC',id='liquid_mark_context',executor='structure_research',
                          max_instances=1,coalesce=True,misfire_grace_time=120,
                          next_run_time=datetime.now(timezone.utc))
    scheduler.start()
    if AUTOTRADE_ENABLED:
        threading.Thread(target=autotrader.maintain_equity_guards,daemon=True).start()
    if autotrader._shared_capacity.enabled:
        scheduler.add_job(autotrader.maintain_shared_capacity,'interval',seconds=60,
                          id='shared_capacity_maintenance',max_instances=1,coalesce=True)
        threading.Thread(target=autotrader.maintain_shared_capacity,daemon=True).start()
    log.info("Scheduler: venue scan every 5 min (:01/:06/...), paper monitor every 1 min")

    # Register Telegram webhook
    _setup_webhook()

    # First scan immediately
    threading.Thread(target=run_scan, daemon=True).start()

    # Self-ping — only needed on hosts that idle-sleep (e.g. Render free tier).
    # Off by default: Railway runs the container 24/7, so it's pointless there.
    # Set SELF_PING_ENABLED=1 to re-enable if moving back to a sleeping host.
    if os.getenv("SELF_PING_ENABLED", "0") != "0":
        threading.Thread(target=_self_ping, daemon=True).start()
        log.info("Self-ping enabled")
    else:
        log.info("Self-ping disabled (Railway does not idle-sleep)")


if os.getenv("BOT_STARTUP_ENABLED", "1") != "0":
    start_bot()  # gunicorn startup; disabled explicitly by offline verification

def _warn_stop_rule_coupling() -> None:
    """Shout if STOP_CLOSE_CONFIRM is off, because it silently changes TWO things.

    The obvious one is the monitor's stop rule. The one that costs money is in
    src/autotrader.py: moving the exchange stop out to STOP_EXCHANGE_BACKSTOP_R
    is gated on this same flag, so switching it off ALSO plants the exchange OCO
    directly on the signal's stop, where it fires on the first wick — exactly
    what the close-confirmed rule exists to prevent.

    Added 2026-08-29 after live data showed ten of twenty-four stops booked at
    the level rather than beyond it, and an average stop of -1.209R against the
    backtest's -1.534R. Both are signatures of touch-triggered exits. Whether
    the flag really is off in this deployment is the account owner's to check —
    this makes the answer visible in the logs instead of inferable from fills.
    """
    if STOP_CLOSE_CONFIRM:
        return
    log.warning("=" * 70)
    log.warning("STOP_CLOSE_CONFIRM=0 — stops fire on a WICK TOUCH, not a close.")
    log.warning("  This also stops the exchange SL being moved out to the %.1fR",
                float(STOP_EXCHANGE_BACKSTOP_R))
    log.warning("  backstop, so the exchange OCO sits ON the signal stop and")
    log.warning("  triggers first on any spike. The backtest models the OTHER")
    log.warning("  rule, so its figures will not describe this deployment.")
    log.warning("=" * 70)


_warn_stop_rule_coupling()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
