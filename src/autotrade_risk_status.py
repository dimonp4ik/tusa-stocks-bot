"""Read-only presentation of the last account-equity guard decision."""
import math
from datetime import datetime, timezone


def _positive(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def risk_status_text(state, *, now, max_drawdown=None):
    """Never reevaluate/reset a guard or promise that an entry can be sent."""
    if not isinstance(state, dict):
        return "Проверка лимитов счёта: сохранённые данные недоступны."
    day = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
    if state.get('paused'):
        lines = ["⏸ Новые входы остановлены: лимит общей просадки.",
                 "Автопауза снимется после 3 свежих проверок за минимум 2 минуты "
                 "в пределах прежнего лимита и без дневной паузы."]
        status=state.get('recovery_status')
        if status=='checking':
            lines.append(f"Подтверждений восстановления: {int(state.get('recovery_checks') or 0)}/3.")
        elif status=='daily_pause':
            lines.append('Сначала должна закончиться дневная пауза: следующий день UTC.')
        elif status=='balance_unavailable':
            lines.append('Свежий баланс пока недоступен; восстановление не подтверждено.')
        threshold=_positive(state.get('recovery_equity_threshold'))
        if threshold is not None:
            # The guard uses strict >. Display the first whole cent that clears it.
            from decimal import Decimal
            cents = int(Decimal(str(threshold)) * 100) + 1
            minimum = Decimal(cents) / 100
            lines.append(f'Для снятия паузы при балансе в центах нужно минимум ${minimum:.2f}.')
            balance = _positive(state.get('equity'))
            checked_at = _positive(state.get('checked_at'))
            if (balance is not None and checked_at is not None and 0 <= now-checked_at <= 150
                    and status == 'below_recovery_threshold' and balance <= threshold):
                gap = minimum - Decimal(str(balance))
                lines.append(f'До этой суммы по последней проверке около ${gap:.2f}.'
                             if gap >= Decimal('0.01') else 'До этой суммы меньше цента.')
        lines.append('Смена дня не снимает общую паузу. При неизменном балансе ниже порога '
                     'она сохранится. Бумажные сделки баланс не меняют.')
    elif state.get('daily_paused') and state.get('day') == day:
        lines = ["⏸ Новые входы остановлены: дневной лимит потерь.",
                 "Дневная пауза действует до следующего дня UTC."]
    else:
        lines = ["Лимиты счёта: сохранённой действующей паузы нет.",
                 "Перед входом бот заново проверяет счёт и ограничения."]
    peak = _positive(state.get('peak'))
    equity = _positive(state.get('equity'))
    checked = _positive(state.get('checked_at'))
    limit = _positive(state.get('max_drawdown'))
    if peak is not None:
        current_limit = _positive(max_drawdown)
        threshold = (f" Порог от этого максимума при текущем лимите "
                     f"{current_limit*100:g}%: ${peak*(1-current_limit):.2f}."
                     if current_limit is not None and current_limit < 1 else "")
        lines.append(f"Сохранённый максимум счёта: ${peak:.2f}.{threshold}")
        lines.append("Этот бот хранит свой максимум счёта и состояние паузы. У второго бота они могут отличаться.")
    # Legacy records contain peak/day but no timestamped equity. Do not pair
    # their peak with an unrelated last_balance and invent the trigger loss.
    if peak is not None and equity is not None and checked is not None and checked <= now + 1:
        age = max(0, int((now - checked) / 60))
        drawdown = max(0., (peak - equity) / peak * 100.)
        suffix = f"; порог {limit * 100:g}%" if limit is not None and limit < 1 else ""
        lines.append(f"Последняя проверка ({age} мин назад): баланс ${equity:.2f}, "
                     f"максимум ${peak:.2f}, просадка {drawdown:.2f}%{suffix}.")
    elif state.get('paused') or (state.get('daily_paused') and state.get('day') == day):
        lines.append("В старой записи нет снимка баланса и времени срабатывания; "
                     "сумму исходного убытка по ней подтвердить нельзя.")
    reset_at = _positive(state.get('manual_reset_at'))
    reset_equity = _positive(state.get('manual_reset_equity'))
    old_peak = _positive(state.get('pre_reset_peak'))
    if reset_at is not None and reset_at <= now and reset_equity is not None and old_peak is not None:
        moment = datetime.fromtimestamp(reset_at, timezone.utc).strftime('%d.%m %H:%M UTC')
        lines.append(f'Ручной сброс {moment}. Баланс при сбросе ${reset_equity:.2f}, '
                     f'прежний максимум ${old_peak:.2f}.')
    return '\n'.join(lines)
