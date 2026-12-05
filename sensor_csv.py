"""Read a user-supplied 72-hour microclimate window from CSV."""

import csv
from datetime import datetime, timedelta, timezone
from io import StringIO

from forecasting_agent import validate_telemetry
from microclimate_sim import TelemetryRecord


SENSOR_COLUMNS = (
    "timestamp", "temperature_c", "relative_humidity_pct", "rainfall_mm_per_hour", "soil_moisture_pct"
)
MAX_SENSOR_CSV_BYTES = 64 * 1024
EAT = timezone(timedelta(hours=3))


def load_sensor_csv(payload: bytes) -> list[TelemetryRecord]:
    """Require 72 complete observed hours and normalize their timestamps to EAT."""
    if len(payload) > MAX_SENSOR_CSV_BYTES:
        raise ValueError("Use a CSV no larger than 64 KiB")
    try:
        contents = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Save the CSV using UTF-8 encoding") from error

    reader = csv.reader(StringIO(contents, newline=""), strict=True)
    records: list[TelemetryRecord] = []
    try:
        header = [column.strip() for column in next(reader, [])]
        if len(header) != len(SENSOR_COLUMNS) or set(header) != set(SENSOR_COLUMNS):
            raise ValueError(f"The CSV header must contain {', '.join(SENSOR_COLUMNS)}")
        for values in reader:
            if not values:
                continue
            if len(values) != len(header):
                raise ValueError(f"CSV line {reader.line_num} must have {len(header)} values")
            fields = dict(zip(header, values))
            measurements = {}
            for column in SENSOR_COLUMNS[1:]:
                try:
                    measurements[column] = float(fields[column])
                except ValueError as error:
                    raise ValueError(f"CSV line {reader.line_num} requires a number for {column}") from error
            records.append(TelemetryRecord(
                timestamp=fields["timestamp"].strip(),
                temperature_c=measurements["temperature_c"],
                relative_humidity_pct=measurements["relative_humidity_pct"],
                rainfall_mm_per_hour=measurements["rainfall_mm_per_hour"],
                soil_moisture_pct=measurements["soil_moisture_pct"],
            ))
    except csv.Error as error:
        raise ValueError(f"Could not read CSV near line {reader.line_num}") from error

    instants = validate_telemetry(records)
    if instants[-1] > datetime.now(timezone.utc):
        raise ValueError("Sensor readings must end at or before the current hour")
    for row, instant in zip(records, instants):
        row["timestamp"] = instant.astimezone(EAT).isoformat()
    return records
