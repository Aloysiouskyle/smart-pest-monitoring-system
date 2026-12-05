"""Check that uploaded readings meet the hourly telemetry contract."""

import csv
import unittest
from datetime import datetime, timedelta, timezone
from io import StringIO

from forecasting_agent import assess_risk
from sensor_csv import MAX_SENSOR_CSV_BYTES, SENSOR_COLUMNS, load_sensor_csv


def observations(start=datetime(2024, 5, 1, 21, tzinfo=timezone.utc)):
    return [
        dict(zip(SENSOR_COLUMNS, ((start + timedelta(hours=hour)).isoformat(), 25, 72, 0.2, 31)))
        for hour in range(72)
    ]


def to_csv(rows, header=SENSOR_COLUMNS):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=header, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


class SensorCsvTests(unittest.TestCase):
    def test_valid_upload_normalizes_offsets_and_flows_into_assessment(self):
        rows = observations()
        rows[1]["timestamp"] = "2024-05-02T01:00:00+03:00"
        window = load_sensor_csv(to_csv(rows, header=SENSOR_COLUMNS[::-1]))
        self.assertEqual(window[0]["timestamp"], "2024-05-02T00:00:00+03:00")
        self.assertEqual(window[-1]["timestamp"], "2024-05-04T23:00:00+03:00")
        self.assertEqual(window[0]["soil_moisture_pct"], 31.0)
        self.assertEqual(assess_risk(window).matching_hours, 72)

    def test_rejects_incomplete_extra_and_nonconsecutive_windows(self):
        rows = observations()
        for window in (rows[:-1], rows + rows[:1]):
            with self.subTest(count=len(window)), self.assertRaisesRegex(ValueError, "72 hourly observations"):
                load_sensor_csv(to_csv(window))
        for stamp in (rows[0]["timestamp"], rows[2]["timestamp"], "2024-05-01T22:30:00Z", "2024-05-01T22:00:00"):
            broken = [rows[0], dict(rows[1], timestamp=stamp), *rows[2:]]
            with self.subTest(stamp=stamp), self.assertRaisesRegex(ValueError, "Observation 2"):
                load_sensor_csv(to_csv(broken))

    def test_rejects_invalid_measurements(self):
        for column, value in (("temperature_c", ""), ("relative_humidity_pct", "nan"),
                              ("rainfall_mm_per_hour", "-1"), ("soil_moisture_pct", "110")):
            rows = observations()
            rows[0][column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, column):
                load_sensor_csv(to_csv(rows))

    def test_rejects_unreadable_files_and_future_observations(self):
        header = ",".join(SENSOR_COLUMNS).encode()
        invalid_files = (
            (to_csv(observations(), header=SENSOR_COLUMNS[:-1]), "CSV header"),
            (header + b"\n2024-05-01T21:00:00Z,25", "5 values"),
            (header + b'\n"unterminated', "Could not read CSV"),
            (b"\xff", "UTF-8"),
            (b" " * (MAX_SENSOR_CSV_BYTES + 1), "64 KiB"),
            (to_csv(observations(datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0))), "current hour"),
        )
        for file, message in invalid_files:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                load_sensor_csv(file)
