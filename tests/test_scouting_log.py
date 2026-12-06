"""Exercise the offline observation log and CSV export."""

import csv
import unittest
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from scouting_log import COLUMNS, EAT, RECENT_LIMIT, export_observations, recent_observations, save_observation


class ScoutingLogTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "local data" / "scouting.sqlite3"
        self.observation = {
            "observed_at": datetime(2025, 9, 9, 7, 15, tzinfo=timezone.utc),
            "field_code": "MZ-01", "section_code": "North-1",
            "plants_checked": 20, "plants_with_possible_signs": 0,
        }

    def save(self, **changes):
        return save_observation(self.path, **(self.observation | changes))

    def test_empty_reads_and_invalid_entries_create_no_database(self):
        self.assertEqual(recent_observations(self.path), [])
        self.assertEqual(list(csv.reader(StringIO(export_observations(self.path)))), [list(COLUMNS)])
        cases = (
            ({"field_code": "  "}, "Field code"),
            ({"section_code": "=1+2"}, "Section code"),
            ({"plants_checked": 0}, "positive whole number"),
            ({"plants_with_possible_signs": 21}, "between zero and plants checked"),
            ({"plants_with_possible_signs": True}, "whole number"),
            ({"observed_at": datetime.now(EAT) + timedelta(hours=1)}, "at or before now"),
        )
        for changes, message in cases:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                self.save(**changes)
        self.assertFalse(self.path.exists())

    def test_persistent_log_ignores_duplicate_and_preserves_zero_count(self):
        self.assertTrue(self.save())
        same_minute = datetime(2025, 9, 9, 10, 15, 30, tzinfo=EAT)
        self.assertFalse(self.save(observed_at=same_minute, field_code="mz-01", plants_with_possible_signs=4))
        entries = recent_observations(self.path)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["observed_at_eat"], "2025-09-09T10:15+03:00")
        self.assertEqual(entries[0]["plants_with_possible_signs"], 0)

    def test_preview_is_bounded_and_export_includes_every_observation(self):
        for offset in reversed(range(RECENT_LIMIT + 1)):
            self.save(observed_at=self.observation["observed_at"] + timedelta(minutes=offset))
        entries = recent_observations(self.path)
        self.assertEqual(len(entries), RECENT_LIMIT)
        exported = list(csv.DictReader(StringIO(export_observations(self.path))))
        self.assertEqual(len(exported), RECENT_LIMIT + 1)
        self.assertEqual(exported[0]["observed_at_eat"], "2025-09-09T10:15+03:00")
        self.assertEqual(exported[-1]["observed_at_eat"], entries[0]["observed_at_eat"])
