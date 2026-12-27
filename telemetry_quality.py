"""Classify the freshness of a complete microclimate observation window.

Freshness is operational metadata, not a pest-risk score. Historical windows
remain valid for research; callers should use this result before presenting
them as current field conditions.
"""

from datetime import datetime, timedelta, timezone
from typing import Literal

from forecasting_agent import validate_telemetry
from microclimate_sim import TelemetryRecord


FRESH_MAX_AGE = timedelta(hours=6)
DELAYED_MAX_AGE = timedelta(hours=24)

TelemetryFreshness = Literal["fresh", "delayed", "stale"]


def classify_telemetry_freshness(
    records: list[TelemetryRecord],
    *,
    now: datetime,
) -> TelemetryFreshness:
    """Classify a validated 72-hour window by its newest reading age.

    The supplied clock must be timezone-aware for deterministic operation.
    The newest reading must not be in the future. Exactly six hours old is
    fresh; exactly 24 hours old is delayed.
    """
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise ValueError("now must be a timezone-aware datetime")

    instants = validate_telemetry(records)
    current = now.astimezone(timezone.utc)
    age = current - instants[-1]
    if age < timedelta(0):
        raise ValueError("Latest telemetry reading cannot be in the future")
    if age <= FRESH_MAX_AGE:
        return "fresh"
    if age <= DELAYED_MAX_AGE:
        return "delayed"
    return "stale"
