from datetime import datetime
from unittest.mock import Mock, patch

import pytest
import requests

from src import earnings_calendar
from src import samsung_earnings_calendar as samsung


def event(title, date):
    return f'<dl class="ir-event-list__detail"><dt>{title}</dt><dd>{date}</dd></dl>'


def test_parse_samsung_earnings_ignores_roadshows_and_range_dates():
    html = (
        event('3Q26 Earnings Conference Call', 'October 29, 2026, 10:00 a.m. KST')
        + event('3Q26 Guidance Announcement', 'October 8, 2026')
        + event('Goldman Sachs, Tech Tour', 'December 10, 2026')
        + event('4Q26 Domestic NDR', 'January 29 ~ February 1, 2027')
    )
    assert {d.isoformat() for d in samsung.parse_dates(html)} == {'2026-10-29','2026-10-08'}
    with pytest.raises(ValueError):
        samsung.parse_dates(event('Conference', 'October 29, 2026'))


def test_samsung_prefetch_is_bounded_and_blocks_without_fetching_during_scan(monkeypatch):
    monkeypatch.setattr(samsung, '_next_attempt', 0)
    monkeypatch.setattr(samsung, '_checked_at', None)
    monkeypatch.setattr(samsung, '_dates', frozenset())
    html = event('3Q26 Earnings Conference Call', 'October 29, 2026, 10:00 a.m. KST')
    response = Mock(text=html,content=html.encode(),status_code=200)
    clock = [1_000_000]
    with (patch.object(samsung.time,'time',side_effect=lambda:clock[0]),
          patch.object(samsung.requests,'get',return_value=response) as get,
          patch.object(samsung,'datetime',wraps=datetime) as local):
        local.now.return_value = datetime(2026,10,28,23,55,tzinfo=samsung._KST)
        samsung.refresh()
        samsung.refresh()
        assert 'завтра' in earnings_calendar.is_earnings_blackout('SAMSUNGUSDT')[1]
        local.now.return_value = datetime(2026,10,29,0,5,tzinfo=samsung._KST)
        assert 'сегодня' in earnings_calendar.is_earnings_blackout('SAMSUNGUSDC')[1]
        assert samsung.status().endswith('актуален')
        get.assert_called_once()

        clock[0] += 6 * 3600 + 1
        get.side_effect = requests.Timeout
        samsung.refresh()
        samsung.refresh()
        assert get.call_count == 2
        assert samsung.status().endswith('не подтверждён')
        assert earnings_calendar.is_earnings_blackout('SAMSUNGUSDT')[0]
        clock[0] += 18 * 3600
        assert earnings_calendar.is_earnings_blackout('SAMSUNGUSDT') == (False, "")
        assert get.call_count == 2
