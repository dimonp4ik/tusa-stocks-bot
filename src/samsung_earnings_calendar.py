"""Read verified earnings and guidance dates from Samsung investor relations."""

from datetime import datetime, timedelta
from html.parser import HTMLParser
import logging
import re
import time
from zoneinfo import ZoneInfo

import requests


_URL = "https://www.samsung.com/global/ir/ir-events-presentations/events/"
_KST = ZoneInfo("Asia/Seoul")
_TITLE = re.compile(r"[1-4]Q\s*\d{2,4}\s+(?:Earnings Conference Call|Guidance Announcement)", re.I)
_DATE = re.compile(r"[A-Za-z]+ \d{1,2}, \d{4}(?=,|$)")
_log = logging.getLogger(__name__)
_dates = frozenset()
_checked_at = None
_next_attempt = 0


class _Events(HTMLParser):
    def __init__(self):
        super().__init__()
        self.records = []
        self._entry = None
        self._field = None

    def handle_starttag(self, tag, attrs):
        if tag == "dl" and "ir-event-list__detail" in (dict(attrs).get("class") or "").split():
            self._entry = {}
        if self._entry is not None and tag in ("dt", "dd"):
            self._field = tag

    def handle_data(self, data):
        if self._entry is not None and self._field is not None:
            self._entry.setdefault(self._field, []).append(data)

    def handle_endtag(self, tag):
        if tag == self._field:
            self._field = None
        if tag == "dl" and self._entry is not None:
            self.records.append(self._entry)
            self._entry = None
            self._field = None


def parse_dates(document):
    events = _Events()
    events.feed(document)
    dates = set()
    for entry in events.records:
        title = " ".join("".join(entry.get("dt", [])).split())
        if not _TITLE.fullmatch(title):
            continue
        description = " ".join("".join(entry.get("dd", [])).split())
        match = _DATE.match(description)
        if match:
            for date_format in ("%B %d, %Y", "%b %d, %Y"):
                try:
                    dates.add(datetime.strptime(match[0], date_format).date())
                except ValueError:
                    continue
                break
    if not dates:
        raise ValueError("Samsung IR earnings calendar could not be verified")
    return frozenset(dates)


def refresh():
    """Fetch on the existing scheduler, away from the order path."""
    global _dates, _checked_at, _next_attempt
    now = time.time()
    if now < _next_attempt:
        return
    _next_attempt = now + 5 * 60
    try:
        response = requests.get(_URL, timeout=(3, 10), allow_redirects=False)
        response.raise_for_status()
        if response.status_code != 200 or len(response.content) > 1024**2:
            raise ValueError("Unexpected Samsung IR response")
        dates = parse_dates(response.text)
    except (requests.RequestException, ValueError):
        _log.warning("Samsung investor-relations calendar unavailable")
        return
    _dates, _checked_at = dates, now
    _next_attempt = now + 6 * 3600


def status():
    fresh = _checked_at is not None and 0 <= time.time() - _checked_at < 6 * 3600
    return "Samsung IR · календарь актуален" if fresh else "Samsung IR · календарь не подтверждён"


def blackout():
    if _checked_at is None or not 0 <= time.time() - _checked_at <= 24 * 3600:
        return False, ""
    today = datetime.now(_KST).date()
    for label, date in (("сегодня", today), ("завтра", today + timedelta(days=1))):
        if date in _dates:
            return True, f"отчёт или прогноз Samsung {label} ({date:%d.%m} KST)"
    return False, ""
