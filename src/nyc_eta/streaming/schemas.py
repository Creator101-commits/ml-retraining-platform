"""Pydantic v2 streaming event contracts with strict request-time leakage guards."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from nyc_eta import config

FORBIDDEN_POST_TRIP_FIELDS = frozenset(
    {
        "tpep_dropoff_datetime",
        "dropoff_datetime",
        "trip_distance",
        "fare_amount",
        "tip_amount",
        "tolls_amount",
        "total_amount",
        "duration_minutes",
    }
)


class TripRequestEvent(BaseModel):
    """Booking-time trip request; hard-rejects any post-trip leakage field."""

    model_config = ConfigDict(extra="forbid")

    trip_id: str = Field(..., min_length=1)
    pickup_zone: int = Field(..., ge=config.VALID_ZONE_MIN, le=config.VALID_ZONE_MAX)
    dropoff_zone: int = Field(..., ge=config.VALID_ZONE_MIN, le=config.VALID_ZONE_MAX)
    pickup_datetime: datetime
    passenger_count: int = Field(1, ge=1, le=6)

    @model_validator(mode="before")
    @classmethod
    def _reject_post_trip_fields(cls, data: object) -> object:
        if isinstance(data, dict):
            leaked = FORBIDDEN_POST_TRIP_FIELDS & set(data.keys())
            if leaked:
                raise ValueError(f"Forbidden post-trip fields rejected: {sorted(leaked)}")
        return data


class TripCompletedEvent(BaseModel):
    """Delayed ground-truth dropoff event arriving after trip completion."""

    trip_id: str = Field(..., min_length=1)
    pickup_zone: int = Field(..., ge=config.VALID_ZONE_MIN, le=config.VALID_ZONE_MAX)
    dropoff_zone: int = Field(..., ge=config.VALID_ZONE_MIN, le=config.VALID_ZONE_MAX)
    pickup_datetime: datetime
    dropoff_datetime: datetime
    actual_minutes: float = Field(..., gt=0.0, le=300.0)


class PredictionEvent(BaseModel):
    """Scored ETA prediction emitted by the stream replayer."""

    trip_id: str
    model_version: str
    role: str  # "champion" or "challenger"
    pred_minutes: float
    lower_minutes: float
    upper_minutes: float
    latency_ms: float
    scored_at: datetime


class DriftAlertEvent(BaseModel):
    """Drift alarm emitted when a monitored deployment window breaches thresholds."""

    window_id: str
    trigger_type: str
    severity: str
    metric_value: float
    threshold: float
    emitted_at: datetime


def validate_request_batch(
    raw_messages: Iterable[dict[str, Any]],
) -> tuple[list[TripRequestEvent], list[dict[str, Any]]]:
    """Validate booking-time trip requests; quarantine malformed or leaky payloads."""
    valid: list[TripRequestEvent] = []
    quarantined: list[dict[str, Any]] = []
    for msg in raw_messages:
        try:
            ev = TripRequestEvent.model_validate(msg)
            valid.append(ev)
        except ValidationError as exc:
            quarantined.append({"raw": dict(msg), "error": str(exc.errors()[0]["msg"])})
    return valid, quarantined
