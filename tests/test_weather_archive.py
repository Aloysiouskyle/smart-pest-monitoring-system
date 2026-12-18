"""Check source dates, units and completeness before field-facing display."""

import json
import unittest
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from email.message import Message
from email.utils import format_datetime
from http.client import IncompleteRead
from io import BytesIO
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from unittest.mock import Mock, call, patch

from forecasting_agent import assess_risk
from weather_archive import (_fetch_payload, EAT, ForecastWindow, WeatherDataError, is_forecast_fresh,
                             load_historical_window, load_weather_outlook, remaining_forecast_records)


def weather_payload(soil_variable="soil_moisture_0_to_7cm"):
    start = datetime(2026, 11, 17)
    return {
        "latitude": 0.31634447, "longitude": 32.765625,
        "timezone": "Africa/Kampala",
        "hourly_units": {
            "time": "iso8601", "temperature_2m": "°C", "relative_humidity_2m": "%",
            "rain": "mm", soil_variable: "m³/m³",
        },
        "hourly": {
            "time": [(start + timedelta(hours=i)).isoformat(timespec="minutes") for i in range(72)],
            "temperature_2m": [25.0] * 72,
            "relative_humidity_2m": [72] * 72,
            "rain": [0.1] * 72,
            soil_variable: [0.31] * 72,
        },
    }


def opener(payload):
    return Mock(return_value=BytesIO(json.dumps(payload).encode("utf-8")))


class HistoricalWindowTests(unittest.TestCase):
    def load(self, payload):
        return load_historical_window(0.35, 32.75, date(2026, 11, 19),
                                      opener=opener(payload), today=date(2026, 11, 26))

    def test_complete_window_flows_into_existing_agent(self):
        payload = weather_payload()
        open_mock = opener(payload)
        window = load_historical_window(0.35, 32.75, date(2026, 11, 19),
                                        opener=open_mock, today=date(2026, 11, 26))
        self.assertEqual(len(window.records), 72)
        self.assertEqual(window.records[0]["timestamp"], "2026-11-17T00:00:00+03:00")
        self.assertEqual(window.records[-1]["timestamp"], "2026-11-19T23:00:00+03:00")
        self.assertEqual(window.records[0]["soil_moisture_pct"], 31.0)
        self.assertEqual(window.grid_latitude, 0.31634447)
        self.assertEqual(assess_risk(window.records).matching_hours, 72)
        self.assertIn("start_date=2026-11-17", open_mock.call_args.args[0])

    def test_rejects_gaps_bad_units_and_missing_measurements(self):
        for change in ("gap", "unit", "missing", "null"):
            payload = weather_payload()
            if change == "gap":
                payload["hourly"]["time"][20] = payload["hourly"]["time"][19]
            elif change == "unit":
                payload["hourly_units"]["soil_moisture_0_to_7cm"] = "%"
            elif change == "missing":
                payload["hourly"]["rain"].pop()
            else:
                payload["hourly"]["temperature_2m"][5] = None
            with self.subTest(change=change), self.assertRaises(WeatherDataError):
                self.load(payload)

    def test_rejects_recent_dates_and_invalid_coordinates(self):
        with self.assertRaises(WeatherDataError):
            load_historical_window(0.35, 32.75, date(2026, 11, 25), today=date(2026, 11, 26))
        with self.assertRaises(WeatherDataError):
            load_historical_window(99, 32.75, date(2026, 11, 19), today=date(2026, 11, 26))


class ForecastWindowTests(unittest.TestCase):
    # 21:30 UTC on the previous date is 00:30 in Uganda.
    now = datetime(2026, 11, 16, 21, 30, tzinfo=timezone.utc)

    def test_uses_the_forecast_soil_layer_and_requests_72_local_hours(self):
        open_mock = opener(weather_payload("soil_moisture_0_to_1cm"))
        window = load_weather_outlook(0.35, 32.75, opener=open_mock, now=self.now)
        request = urlsplit(open_mock.call_args.args[0])
        query = parse_qs(request.query)
        self.assertEqual(request.netloc, "api.open-meteo.com")
        self.assertEqual(query["start_hour"], ["2026-11-17T00:00"])
        self.assertEqual(query["end_hour"], ["2026-11-19T23:00"])
        self.assertEqual(query["timezone"], ["Africa/Kampala"])
        self.assertEqual(query["hourly"], ["temperature_2m,relative_humidity_2m,rain,soil_moisture_0_to_1cm"])
        self.assertEqual(open_mock.call_args.kwargs["timeout"], 15)
        self.assertEqual(len(window.records), 72)
        self.assertEqual(window.records[0]["timestamp"], "2026-11-17T00:00:00+03:00")
        self.assertEqual(window.records[-1]["timestamp"], "2026-11-19T23:00:00+03:00")
        self.assertEqual(window.records[0]["soil_moisture_pct"], 31.0)
        self.assertEqual(window.retrieved_at, self.now.astimezone(EAT))
        self.assertIn("Weather Forecast API", window.source)
        self.assertIn("not a scientifically validated", assess_risk(window.records).limitation)

    def test_rejects_timezone_naive_or_invalid_reference_time(self):
        for current in (datetime(2026, 11, 17, 0, 30), "2026-11-17T00:30"):
            with self.subTest(current=current), self.assertRaisesRegex(WeatherDataError, "timezone offset"):
                load_weather_outlook(0.35, 32.75, opener=Mock(), now=current)

    def test_rejects_complete_outlook_from_the_wrong_hours(self):
        payload = weather_payload("soil_moisture_0_to_1cm")
        payload["hourly"]["time"] = [
            (datetime.fromisoformat(stamp) - timedelta(days=1)).isoformat(timespec="minutes")
            for stamp in payload["hourly"]["time"]
        ]
        with self.assertRaisesRegex(WeatherDataError, "requested hours"):
            load_weather_outlook(0.35, 32.75, opener=opener(payload), now=self.now)

    def test_provider_failures_raise_weather_data_error(self):
        errors = (
            (HTTPError("https://api.open-meteo.com", 503, "Unavailable", None, None), "HTTP 503"),
            (URLError("network unavailable"), "Could not reach or read Open-Meteo"),
            (TimeoutError(), "Could not reach or read Open-Meteo"),
            (IncompleteRead(b"{}"), "Could not reach or read Open-Meteo"),
        )
        for error, message in errors:
            with self.subTest(error=type(error)), self.assertRaisesRegex(WeatherDataError, message):
                load_weather_outlook(0.35, 32.75, opener=Mock(side_effect=error), now=self.now)
        for raw in (b"invalid JSON", b"\xff"):
            with self.subTest(raw=raw), self.assertRaisesRegex(WeatherDataError, "unreadable"):
                load_weather_outlook(0.35, 32.75, opener=Mock(return_value=BytesIO(raw)), now=self.now)


class ForecastFreshnessTests(unittest.TestCase):
    reference = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)

    def window(self, retrieved):
        return ForecastWindow([], 0.35, 32.75, 0.3163, 32.7656, retrieved)

    def test_fresh_at_threshold_and_stale_after(self):
        for elapsed, fresh in ((timedelta(0), True),
                               (timedelta(hours=5), True),
                               (timedelta(hours=6), True),
                               (timedelta(hours=6, seconds=1), False)):
            with self.subTest(elapsed=elapsed):
                self.assertIs(
                    is_forecast_fresh(self.window(self.reference - elapsed), now=self.reference),
                    fresh,
                )

    def test_timezone_offsets_compare_same_instant(self):
        retrieved = (self.reference - timedelta(hours=2)).astimezone(timezone(timedelta(hours=3)))
        self.assertTrue(is_forecast_fresh(self.window(retrieved), now=self.reference))

    def test_custom_limit(self):
        window = self.window(self.reference - timedelta(hours=2))
        self.assertFalse(is_forecast_fresh(window, now=self.reference, max_age=timedelta(hours=1)))
        self.assertTrue(is_forecast_fresh(window, now=self.reference, max_age=timedelta(hours=3)))

    def test_rejects_invalid_and_future_timestamps(self):
        invalid = (datetime(2026, 12, 10, 12),
                   "2026-12-10T12:00",
                   self.reference + timedelta(seconds=1))
        for retrieved in invalid:
            with self.subTest(retrieved=retrieved), self.assertRaises(WeatherDataError):
                is_forecast_fresh(self.window(retrieved), now=self.reference)
        for current in (datetime(2026, 12, 10, 12), "2026-12-10T12:00"):
            with self.subTest(current=current), self.assertRaises(WeatherDataError):
                is_forecast_fresh(self.window(self.reference), now=current)
        for limit in (timedelta(0), timedelta(hours=-1), "6 hours"):
            with self.subTest(limit=limit), self.assertRaises(WeatherDataError):
                is_forecast_fresh(self.window(self.reference), now=self.reference, max_age=limit)


class RemainingForecastTests(unittest.TestCase):
    # 21:30 UTC is 00:30 the next day in Uganda.
    now = ForecastWindowTests.now

    def setUp(self):
        self.window = load_weather_outlook(
            0.35, 32.75, opener=opener(weather_payload("soil_moisture_0_to_1cm")), now=self.now,
        )

    def test_minutes_within_hour_and_exact_hour_boundary(self):
        for minutes, first_index in ((0, 0), (29, 0), (30, 1), (5 * 60, 5), (6 * 60, 6)):
            with self.subTest(minutes=minutes):
                current = self.now + timedelta(minutes=minutes)
                remaining = remaining_forecast_records(self.window, now=current)
                self.assertEqual(len(remaining), 72 - first_index)
                self.assertEqual(remaining, self.window.records[first_index:])
        self.assertEqual(len(self.window.records), 72)

    def test_equal_instants_in_different_timezones_give_equal_coverage(self):
        current = self.now + timedelta(hours=5)
        offset = timezone(timedelta(hours=-4, minutes=-30))
        window = replace(self.window, retrieved_at=self.now.astimezone(offset))
        self.assertEqual(
            remaining_forecast_records(window, now=current.astimezone(offset)),
            remaining_forecast_records(window, now=current.astimezone(EAT)),
        )
        self.assertEqual(remaining_forecast_records(window, now=current)[0]["timestamp"],
                         "2026-11-17T05:00:00+03:00")

    def test_request_crossing_hour_boundary_loses_earlier_hour_at_retrieval(self):
        retrieved = self.now + timedelta(minutes=30, seconds=2)
        window = replace(self.window, retrieved_at=retrieved)
        self.assertEqual(remaining_forecast_records(window, now=retrieved), window.records[1:])

    def test_rejects_stale_and_invalid_clock_values(self):
        with self.assertRaisesRegex(WeatherDataError, "stale"):
            remaining_forecast_records(self.window, now=self.now + timedelta(hours=6, microseconds=1))
        with self.assertRaisesRegex(WeatherDataError, "stale"):
            remaining_forecast_records(self.window, now=self.now + timedelta(hours=2),
                                       max_age=timedelta(hours=1))
        with self.assertRaisesRegex(WeatherDataError, "timezone offset"):
            remaining_forecast_records(self.window, now=self.now.replace(tzinfo=None))
        with self.assertRaisesRegex(WeatherDataError, "future"):
            remaining_forecast_records(self.window, now=self.now - timedelta(seconds=1))

    def test_rejects_gap_short_window_and_bad_timestamps(self):
        records = self.window.records
        gap = records[:10] + records[11:] + records[-1:]
        bad_stamp = [{**records[0], "timestamp": "malformed"}, *records[1:]]
        naive_stamp = [{**records[0], "timestamp": "2026-11-17T00:00:00"}, *records[1:]]
        for invalid in (gap, records[:-1], bad_stamp, naive_stamp):
            with self.subTest(first=invalid[0], length=len(invalid)):
                with self.assertRaisesRegex(WeatherDataError, "invalid hourly records"):
                    remaining_forecast_records(replace(self.window, records=invalid), now=self.now)

    def test_rejects_future_only_or_fully_elapsed_window(self):
        with self.assertRaisesRegex(WeatherDataError, "starts after the current Uganda hour"):
            earlier = self.now - timedelta(hours=1)
            remaining_forecast_records(replace(self.window, retrieved_at=earlier), now=earlier)
        with self.assertRaisesRegex(WeatherDataError, "All hours .* have elapsed"):
            remaining_forecast_records(self.window, now=self.now + timedelta(hours=72),
                                       max_age=timedelta(hours=73))


class WeatherRetryTests(unittest.TestCase):
    def test_recovers_from_transient_errors(self):
        for error in (URLError("offline"), TimeoutError(),
                      HTTPError("https://api.open-meteo.com", 503, "Unavailable", None, None),
                      HTTPError("https://api.open-meteo.com", 429, "Rate limited", None, None)):
            with self.subTest(error=error), patch("weather_archive.time.sleep") as sleep:
                request = Mock(side_effect=[error, BytesIO(b'{"ok": true}')])
                self.assertEqual(_fetch_payload("https://api.open-meteo.com", request), {"ok": True})
                self.assertEqual(request.call_count, 2)
                sleep.assert_called_once_with(1)

    def test_exhaustion_is_bounded(self):
        request = Mock(side_effect=URLError("offline"))
        with patch("weather_archive.time.sleep") as sleep:
            with self.assertRaisesRegex(WeatherDataError, "Could not reach"):
                _fetch_payload("https://api.open-meteo.com", request)
            self.assertEqual(request.call_count, 3)
            self.assertEqual(sleep.call_args_list, [call(1), call(2)])

    def test_permanent_errors_are_not_retried(self):
        for response in (HTTPError("https://api.open-meteo.com", 400, "Bad request", None, None),
                         BytesIO(b"invalid JSON"), BytesIO(b'{"error": true}'), BytesIO(b"[]")):
            with self.subTest(response=response), patch("weather_archive.time.sleep") as sleep:
                request = Mock(side_effect=[response])
                with self.assertRaises(WeatherDataError):
                    _fetch_payload("https://api.open-meteo.com", request)
                self.assertEqual(request.call_count, 1)
                sleep.assert_not_called()

    def test_success_on_first_attempt_does_not_sleep(self):
        request = Mock(return_value=BytesIO(b'{"ok": true}'))
        with patch("weather_archive.time.sleep") as sleep:
            self.assertEqual(_fetch_payload("https://api.open-meteo.com", request), {"ok": True})
            request.assert_called_once_with("https://api.open-meteo.com", timeout=15)
            sleep.assert_not_called()


class RetryAfterTests(unittest.TestCase):
    url = "https://api.open-meteo.com"
    now = datetime(2026, 12, 18, 12, tzinfo=timezone.utc)

    def http_error(self, value, code=429):
        headers = Message()
        if value is not None:
            headers["Retry-After"] = value
        return HTTPError(self.url, code, "Temporary failure", headers, None)

    def test_numeric_retry_after_on_transient_responses(self):
        for code in (429, 503):
            for value, delay in (("5", 5), ("10", 10), (" 0004 ", 4), ("0", 1)):
                with self.subTest(code=code, value=value), patch("weather_archive.time.sleep") as sleep:
                    request = Mock(side_effect=[self.http_error(value, code), BytesIO(b'{}')])
                    self.assertEqual(_fetch_payload(self.url, request), {})
                    self.assertEqual(request.call_args_list, [call(self.url, timeout=15)] * 2)
                    sleep.assert_called_once_with(delay)

    def test_http_date_is_respected(self):
        for seconds, expected in ((7, 7), (0, 1), (-10, 1)):
            value = format_datetime(self.now + timedelta(seconds=seconds), usegmt=True)
            with self.subTest(seconds=seconds), patch("weather_archive.time.sleep") as sleep, \
                    patch("weather_archive.datetime", wraps=datetime) as clock:
                clock.now.return_value = self.now
                request = Mock(side_effect=[self.http_error(value), BytesIO(b'{}')])
                self.assertEqual(_fetch_payload(self.url, request), {})
                sleep.assert_called_once_with(expected)

    def test_fractional_time_until_http_date_rounds_up(self):
        value = format_datetime(self.now + timedelta(seconds=5), usegmt=True)
        with patch("weather_archive.time.sleep") as sleep, \
                patch("weather_archive.datetime", wraps=datetime) as clock:
            clock.now.return_value = self.now + timedelta(microseconds=1)
            request = Mock(side_effect=[self.http_error(value), BytesIO(b'{}')])
            self.assertEqual(_fetch_payload(self.url, request), {})
            sleep.assert_called_once_with(5)

    def test_invalid_headers_keep_default_backoff(self):
        for value in (None, "", "bad header", "-1", "1.5", "NaN", "１２"):
            with self.subTest(value=value), patch("weather_archive.time.sleep") as sleep:
                request = Mock(side_effect=[self.http_error(value), self.http_error(value), BytesIO(b'{}')])
                self.assertEqual(_fetch_payload(self.url, request), {})
                self.assertEqual(request.call_count, 3)
                self.assertEqual(sleep.call_args_list, [call(1), call(2)])

    def test_long_delay_stops_without_early_retry(self):
        future = format_datetime(self.now + timedelta(seconds=11), usegmt=True)
        for value in ("11", "3600", "9" * 5000, future):
            with self.subTest(value=value[:40]), patch("weather_archive.time.sleep") as sleep, \
                    patch("weather_archive.datetime", wraps=datetime) as clock:
                clock.now.return_value = self.now
                request = Mock(side_effect=self.http_error(value))
                with self.assertRaisesRegex(WeatherDataError, "HTTP 429.*longer retry delay"):
                    _fetch_payload(self.url, request)
                request.assert_called_once_with(self.url, timeout=15)
                sleep.assert_not_called()

    def test_last_attempt_still_fails_without_extra_sleep(self):
        request = Mock(side_effect=[self.http_error("5"), self.http_error("6"), self.http_error("7")])
        with patch("weather_archive.time.sleep") as sleep:
            with self.assertRaisesRegex(WeatherDataError, "HTTP 429"):
                _fetch_payload(self.url, request)
            self.assertEqual(request.call_count, 3)
            self.assertEqual(sleep.call_args_list, [call(5), call(6)])

    def test_header_cannot_make_permanent_error_retryable(self):
        request = Mock(side_effect=self.http_error("5", 400))
        with patch("weather_archive.time.sleep") as sleep:
            with self.assertRaisesRegex(WeatherDataError, "HTTP 400"):
                _fetch_payload(self.url, request)
            request.assert_called_once_with(self.url, timeout=15)
            sleep.assert_not_called()
