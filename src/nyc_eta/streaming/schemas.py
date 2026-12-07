"""Pydantic v2 streaming event contracts with strict request-time leakage guards."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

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
    pickup_zone: int = Field(..., ge=1, le=265)
    dropoff_zone: int = Field(..., ge=1, le=265)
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
    """Delayed ground-truth dropoff event arriving on taxi.trips.completed."""

    trip_id: str = Field(..., min_length=1)
    pickup_zone: int = Field(..., ge=1, le=265)
    dropoff_zone: int = Field(..., ge=1, le=265)
    pickup_datetime: datetime
    dropoff_datetime: datetime
    actual_minutes: float = Field(..., gt=0.0, le=300.0)


class PredictionEvent(BaseModel):
    """Scored prediction emitted on taxi.predictions.scored."""

    trip_id: str
    model_version: str
    role: str  # "champion" or "canary"
    pred_minutes: float
    lower_minutes: float
    upper_minutes: float
    latency_ms: float
    scored_at: datetime


class DriftAlertEvent(BaseModel):
    """Drift alarm emitted on taxi.alerts.drift."""

    window_id: str
    trigger_type: str  # "two_sided_volume", "covariate_psi", "concept_page_hinkley", "aci_coverage"
    severity: str
    metric_value: float
    threshold: float
    emitted_at: datetime
