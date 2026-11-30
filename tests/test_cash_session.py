import unittest
from datetime import datetime,timezone
from cash_session_lab import session
from src.market_hours import xperp_underlying_phase
class CashSessionTests(unittest.TestCase):
    def at(self,text):return session(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp())
    def test_dst_changes_utc_open(self):
        self.assertEqual(self.at('2026-03-06T14:30:00'),'first_hour')
        self.assertEqual(self.at('2026-03-09T13:30:00'),'first_hour')
        self.assertEqual(self.at('2026-03-06T13:30:00'),'outside')
    def test_holiday_and_early_close(self):
        self.assertEqual(self.at('2026-07-03T15:00:00'),'closed')
        self.assertEqual(self.at('2026-11-27T18:00:00'),'outside')
        self.assertEqual(self.at('2026-11-27T17:30:00'),'last_hour')

    def test_broker_entry_session_uses_new_york_boundaries(self):
        for stamp, expected in (
                ("2026-11-27T08:59:59+00:00", "weekday_overnight"),
                ("2026-11-27T09:00:00+00:00", "premarket"),
                ("2026-11-27T17:59:59+00:00", "regular"),
                ("2026-11-27T18:00:00+00:00", "after_early_close"),
                ("2026-11-29T14:45:00+00:00", "weekend"),
                ("2026-11-26T15:00:00+00:00", "holiday"),
                ("2026-08-03T07:59:59+00:00", "weekday_overnight"),
                ("2026-08-03T08:00:00+00:00", "premarket")):
            with self.subTest(stamp=stamp):
                self.assertEqual(xperp_underlying_phase(datetime.fromisoformat(stamp)), expected)
