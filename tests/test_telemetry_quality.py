"""Boundary tests for telemetry freshness classification."""

import unittest
from datetime import datetime, timedelta, timezone

from microclimate_sim import generate_telemetry
from telemetry_quality import classify_telemetry_freshness


class TelemetryFreshnessTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 26, 8, tzinfo=timezone.utc)

    def records_with_latest_age(self, age):
        start = self.now - age - timedelta(hours=71)
        return generate_telemetry("normal", start=start)

    def test_fresh_boundary_is_inclusive_at_six_hours(self):
        self.assertEqual(
            classify_telemetry_freshness(
                self.records_with_latest_age(timedelta(hours=6)), now=self.now
            ),
            "fresh",
        )

    def test_reading_older_than_six_hours_is_delayed(self):
        self.assertEqual(
            classify_telemetry_freshness(
                self.records_with_latest_age(timedelta(hours=7)), now=self.now
            ),
            "delayed",
        )

    def test_delayed_boundary_is_inclusive_at_twenty_four_hours(self):
        self.assertEqual(
            classify_telemetry_freshness(
                self.records_with_latest_age(timedelta(hours=24)), now=self.now
            ),
            "delayed",
        )

    def test_reading_older_than_twenty_four_hours_is_stale(self):
        self.assertEqual(
            classify_telemetry_freshness(
                self.records_with_latest_age(timedelta(hours=25)), now=self.now
            ),
            "stale",
        )

    def test_equivalent_timezone_offsets_have_same_classification(self):
        records = self.records_with_latest_age(timedelta(hours=7))
        kampala_now = self.now.astimezone(timezone(timedelta(hours=3)))
        self.assertEqual(
            classify_telemetry_freshness(records, now=self.now),
            classify_telemetry_freshness(records, now=kampala_now),
        )

    def test_rejects_naive_clock(self):
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            classify_telemetry_freshness(
                self.records_with_latest_age(timedelta(hours=1)),
                now=self.now.replace(tzinfo=None),
            )

    def test_rejects_future_latest_reading(self):
        with self.assertRaisesRegex(ValueError, "future"):
            classify_telemetry_freshness(
                self.records_with_latest_age(-timedelta(hours=1)), now=self.now
            )


if __name__ == "__main__":
    unittest.main()
