"""Load a 72-hour regional weather window for prototype evaluation.

Open-Meteo historical values are modelled/reanalysis estimates for a grid cell.
They are not readings from a sensor installed in a farmer's maize field.
"""

import json
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from typing import Callable
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from forecasting_agent import validate_telemetry
from microclimate_sim import TelemetryRecord


EAT = ZoneInfo("Africa/Kampala")
ENDPOINT = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_ENDPOINT = "https://api.open-meteo.com/v1/forecast"
HOURS = 72
WEATHER_UNITS = {"temperature_2m": "°C", "relative_humidity_2m": "%", "rain": "mm"}
HISTORICAL_SOIL = "soil_moisture_0_to_7cm"
FORECAST_SOIL = "soil_moisture_0_to_1cm"
MAX_RETRY_DELAY_SECONDS = 10  # Prototype UI wait budget for each retry.


class WeatherDataError(ValueError):
    """A weather request or response cannot supply a complete window."""


@dataclass(frozen=True)
class HistoricalWindow:
    records: list[TelemetryRecord]
    requested_latitude: float
    requested_longitude: float
    grid_latitude: float
    grid_longitude: float
    first_date: date
    last_date: date
    source: str = "Open-Meteo Historical Weather API (regional reanalysis)"


@dataclass(frozen=True)
class ForecastWindow:
    records: list[TelemetryRecord]
    requested_latitude: float
    requested_longitude: float
    grid_latitude: float
    grid_longitude: float
    retrieved_at: datetime
    source: str = "Open-Meteo Weather Forecast API (regional weather-model outlook)"


FORECAST_MAX_AGE = timedelta(hours=6)  # Configurable prototype policy, not a validated agronomic threshold.


def is_forecast_fresh(
    window: ForecastWindow, *, now: datetime | None = None,
    max_age: timedelta = FORECAST_MAX_AGE,
) -> bool:
    """Return whether a cached forecast was retrieved recently enough to display.

    Freshness concerns the download time, not the forecast's scientific accuracy.
    Reject invalid or future timestamps rather than silently trusting the cache.
    """
    if not isinstance(max_age, timedelta) or max_age <= timedelta(0):
        raise WeatherDataError("Forecast freshness limit must be a positive duration")
    retrieved = window.retrieved_at
    current = datetime.now(EAT) if now is None else now
    for value in (retrieved, current):
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise WeatherDataError("Forecast timestamps must include a timezone offset")
    age = current.astimezone(EAT) - retrieved.astimezone(EAT)
    if age < timedelta(0):
        raise WeatherDataError("Forecast retrieval time cannot be in the future")
    return age <= max_age


def remaining_forecast_records(
    window: ForecastWindow, *, now: datetime | None = None,
    max_age: timedelta = FORECAST_MAX_AGE,
) -> list[TelemetryRecord]:
    """Keep the current Uganda hour and later rows from a fresh cached outlook.

    The returned window may be shorter than 72 hours. A 72-hour assessment
    requires a refresh in that case.
    """
    current = datetime.now(EAT) if now is None else now
    if not is_forecast_fresh(window, now=current, max_age=max_age):
        hours = max_age / timedelta(hours=1)
        raise WeatherDataError(f"The cached outlook is stale (older than {hours:g} hours)")

    current_hour = current.astimezone(EAT).replace(minute=0, second=0, microsecond=0)
    try:
        instants = validate_telemetry(window.records)
    except ValueError as error:
        raise WeatherDataError(f"The cached outlook has invalid hourly records: {error}") from error

    if instants[0] > current_hour:
        raise WeatherDataError("The cached outlook starts after the current Uganda hour")
    elapsed_hours = (current_hour - instants[0]) // timedelta(hours=1)
    remaining = window.records[elapsed_hours:]
    if not remaining:
        raise WeatherDataError("All hours in the cached outlook have elapsed")
    return remaining


def _measurement(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WeatherDataError(f"Missing or nonnumeric {name} in weather response")
    if not low <= value <= high:
        raise WeatherDataError(f"Invalid {name} in weather response")
    return float(value)


def _retry_after_seconds(value: str | None) -> int | None:
    """Parse Retry-After seconds or an HTTP date; ignore malformed headers."""
    if not isinstance(value, str) or not (value := value.strip()):
        return None
    if value.isascii() and value.isdecimal():
        digits = value.lstrip("0") or "0"
        # Avoid converting arbitrarily large integers from an external header.
        if len(digits) > len(str(MAX_RETRY_DELAY_SECONDS)):
            return MAX_RETRY_DELAY_SECONDS + 1
        return int(digits)
    try:
        deadline = parsedate_to_datetime(value)
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        return max(0, math.ceil((deadline - datetime.now(timezone.utc)).total_seconds()))
    except (ValueError, TypeError, OverflowError):
        return None


def _fetch_payload(url: str, opener: Callable) -> dict:
    for attempt in range(3):
        delay = 2 ** attempt
        try:
            with opener(url, timeout=15) as response:
                payload = json.load(response)
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise WeatherDataError(f"Open-Meteo returned HTTP {error.code}.") from error
            retry_after = _retry_after_seconds(
                error.headers.get("Retry-After") if error.headers is not None else None
            )
            if retry_after is not None:
                if retry_after > MAX_RETRY_DELAY_SECONDS:
                    # Do not retry earlier than the server requested just to fit the UI budget.
                    raise WeatherDataError(
                        f"Open-Meteo returned HTTP {error.code} and requested a longer retry delay. "
                        "Please try loading weather again later."
                    ) from error
                delay = max(delay, retry_after)
        except (OSError, HTTPException) as error:
            if attempt == 2:
                raise WeatherDataError("Could not reach or read Open-Meteo.") from error
        except ValueError as error:
            raise WeatherDataError("Open-Meteo returned unreadable weather data.") from error
        else:
            if not isinstance(payload, dict) or payload.get("error"):
                raise WeatherDataError("Open-Meteo did not return weather data.")
            return payload
        time.sleep(delay)


def _parse_records(
    payload: dict, expected_first: datetime, soil_variable: str
) -> tuple[list[TelemetryRecord], float, float]:
    """Check complete hourly weather and preserve the service's grid coordinates."""
    if payload.get("timezone") != "Africa/Kampala":
        raise WeatherDataError("Weather response did not use Uganda local time")
    hourly = payload.get("hourly")
    units = payload.get("hourly_units")
    expected_units = {**WEATHER_UNITS, soil_variable: "m³/m³"}
    if not isinstance(hourly, dict) or not isinstance(units, dict):
        raise WeatherDataError("Weather response has no hourly measurements or units")
    if any(units.get(key) != value for key, value in expected_units.items()):
        raise WeatherDataError("Weather response has unexpected measurement units")
    timestamps = hourly.get("time")
    if not isinstance(timestamps, list) or len(timestamps) != HOURS:
        raise WeatherDataError("Weather response must contain exactly 72 hourly timestamps")
    if any(not isinstance(hourly.get(key), list) or len(hourly[key]) != HOURS for key in expected_units):
        raise WeatherDataError("Weather response has incomplete measurements")

    records: list[TelemetryRecord] = []
    for index, stamp in enumerate(timestamps):
        try:
            local = datetime.fromisoformat(stamp)
        except (TypeError, ValueError) as error:
            raise WeatherDataError("Weather response has an invalid timestamp") from error
        if local.tzinfo is not None or local.minute or local.second or local.microsecond:
            raise WeatherDataError("Weather response has an invalid local hour")
        expected = expected_first + timedelta(hours=index)
        if local != expected.replace(tzinfo=None):
            raise WeatherDataError("Weather response does not match the requested hours")
        records.append(TelemetryRecord(
            timestamp=expected.isoformat(),
            temperature_c=_measurement(hourly["temperature_2m"][index], "temperature", -50, 60),
            relative_humidity_pct=_measurement(hourly["relative_humidity_2m"][index], "humidity", 0, 100),
            rainfall_mm_per_hour=_measurement(hourly["rain"][index], "rain", 0, 300),
            soil_moisture_pct=round(
                100 * _measurement(hourly[soil_variable][index], "soil moisture", 0, 1), 2
            ),
        ))
    return (records,
            _measurement(payload.get("latitude"), "grid latitude", -90, 90),
            _measurement(payload.get("longitude"), "grid longitude", -180, 180))


def load_historical_window(
    latitude: float,
    longitude: float,
    last_date: date,
    *,
    opener: Callable = urlopen,
    today: date | None = None,
) -> HistoricalWindow:
    """Fetch three complete calendar days ending on last_date in Uganda time.

    The date ends at least six days ago to allow delayed reanalysis products.
    Inject opener and today in tests; the default request has a 15 s timeout.
    """
    lat = _measurement(latitude, "latitude", -90, 90)
    lon = _measurement(longitude, "longitude", -180, 180)
    if isinstance(last_date, datetime) or not isinstance(last_date, date):
        raise WeatherDataError("Select a calendar date")
    today = today or datetime.now(EAT).date()
    if not date(2017, 1, 3) <= last_date <= today - timedelta(days=6):
        raise WeatherDataError("Select a date from 2017-01-03 through six days ago")
    first_date = last_date - timedelta(days=2)
    query = urlencode({
        "latitude": lat, "longitude": lon,
        "start_date": first_date.isoformat(), "end_date": last_date.isoformat(),
        "hourly": ",".join((*WEATHER_UNITS, HISTORICAL_SOIL)), "timezone": "Africa/Kampala",
        "temperature_unit": "celsius", "precipitation_unit": "mm",
    })
    payload = _fetch_payload(f"{ENDPOINT}?{query}", opener)
    records, grid_lat, grid_lon = _parse_records(
        payload, datetime.combine(first_date, datetime.min.time(), EAT), HISTORICAL_SOIL
    )
    return HistoricalWindow(
        records, lat, lon,
        grid_lat, grid_lon,
        first_date, last_date,
    )


def load_weather_outlook(
    latitude: float, longitude: float, *, opener: Callable = urlopen, now: datetime | None = None
) -> ForecastWindow:
    """Fetch 72 hourly regional weather-model estimates starting at the current EAT hour.

    This forecasts weather, not future pest counts or an outbreak.
    """
    lat = _measurement(latitude, "latitude", -90, 90)
    lon = _measurement(longitude, "longitude", -180, 180)
    if now is not None and (not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None):
        raise WeatherDataError("The current time must include a timezone offset")
    first_hour = (now if now is not None else datetime.now(EAT)).astimezone(EAT).replace(minute=0, second=0, microsecond=0)
    last_hour = first_hour + timedelta(hours=HOURS - 1)
    query = urlencode({
        "latitude": lat, "longitude": lon, "hourly": ",".join((*WEATHER_UNITS, FORECAST_SOIL)),
        "timezone": "Africa/Kampala",
        "start_hour": first_hour.strftime("%Y-%m-%dT%H:%M"),
        "end_hour": last_hour.strftime("%Y-%m-%dT%H:%M"),
        "temperature_unit": "celsius", "precipitation_unit": "mm",
    })
    payload = _fetch_payload(f"{FORECAST_ENDPOINT}?{query}", opener)
    records, grid_lat, grid_lon = _parse_records(payload, first_hour, FORECAST_SOIL)
    retrieved_at = datetime.now(EAT) if now is None else now.astimezone(EAT)
    return ForecastWindow(records, lat, lon, grid_lat, grid_lon, retrieved_at)
