"""FastAPI prediction service with real Prometheus observability.

Loads a served model bundle (LightGBM booster + zone metadata + road
distances + conformal interval + metadata) and exposes:

  GET  /health
  GET  /ready
  GET  /zones
  GET  /model-info
  GET  /metrics       (Prometheus exposition format)
  POST /predict       {pickup_zone_id, dropoff_zone_id, pickup_datetime}
                      -> {minutes, interval_80, model_version, route?}

and serves the built website at / when present.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    multiprocess,
)
from pydantic import BaseModel, ConfigDict, Field

from nyc_eta import config
from nyc_eta.conformal import ConformalInterval, predict_interval
from nyc_eta.features import (
    FeatureBuilder,
    assert_no_leakage,
    categorical_columns,
)
from nyc_eta.models import expm1_pred, load_booster
from nyc_eta.routing import distance_dict, load_distance_table
from nyc_eta.zones import ZoneInfo, build_zone_table


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pickup_zone_id: int = Field(ge=1, le=config.N_ZONES)
    dropoff_zone_id: int = Field(ge=1, le=config.N_ZONES)
    pickup_datetime: str


class PredictResponse(BaseModel):
    minutes: float
    interval_80: dict[str, float]
    model_version: str
    route: dict[str, Any] | None = None


@dataclass
class ServedModel:
    booster: lgb.Booster
    best_iteration: int
    builder: FeatureBuilder
    interval: ConformalInterval
    metadata: dict[str, Any]
    model_alias: str = "champion"


class ServiceMetrics:
    """Prometheus metrics collector wired directly into the FastAPI service."""

    def __init__(
        self,
        *,
        model_version: str,
        model_alias: str,
        trained_through: str,
        val_mae: float | None = None,
        registry: CollectorRegistry | None = None,
    ) -> None:
        self._explicit_registry = registry is not None
        self.registry = registry or CollectorRegistry()
        self.model_alias = model_alias

        self.requests_total = Counter(
            "nyc_eta_http_requests_total",
            "Total HTTP requests served by the NYC ETA API",
            ["endpoint", "method", "status_code"],
            registry=self.registry,
        )
        self.errors_total = Counter(
            "nyc_eta_http_errors_total",
            "Total HTTP 4xx/5xx responses returned by the NYC ETA API",
            ["endpoint", "status_code"],
            registry=self.registry,
        )
        self.request_latency_seconds = Histogram(
            "nyc_eta_request_latency_seconds",
            "End-to-end HTTP request latency in seconds",
            ["endpoint"],
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
            registry=self.registry,
        )
        self.prediction_minutes = Histogram(
            "nyc_eta_prediction_minutes",
            "Distribution of predicted trip durations in minutes",
            ["model_alias"],
            buckets=(2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0),
            registry=self.registry,
        )
        self.prediction_interval_width_minutes = Histogram(
            "nyc_eta_prediction_interval_width_minutes",
            "Distribution of 80% conformal prediction interval widths in minutes",
            ["model_alias"],
            buckets=(2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0),
            registry=self.registry,
        )
        self.error_rate = Gauge(
            "nyc_eta_http_error_rate",
            "Cumulative HTTP error fraction (4xx+5xx / total) per endpoint",
            ["endpoint"],
            registry=self.registry,
        )
        self.model_info = Gauge(
            "nyc_eta_model_info",
            "Active served model metadata (always 1.0)",
            ["model_version", "model_alias", "trained_through"],
            registry=self.registry,
        )
        self.model_info.labels(
            model_version=model_version,
            model_alias=model_alias,
            trained_through=trained_through,
        ).set(1.0)

        self.model_val_mae = Gauge(
            "nyc_eta_model_val_mae_minutes",
            "Validation MAE of the active served model in minutes",
            ["model_alias"],
            registry=self.registry,
        )
        if val_mae is not None and np.isfinite(val_mae):
            self.model_val_mae.labels(model_alias=model_alias).set(float(val_mae))

        self._endpoint_totals: dict[str, int] = {}
        self._endpoint_errors: dict[str, int] = {}

    def observe_http(
        self, endpoint: str, method: str, status_code: int, latency_s: float
    ) -> None:
        self.requests_total.labels(
            endpoint=endpoint, method=method, status_code=str(status_code)
        ).inc()
        self.request_latency_seconds.labels(endpoint=endpoint).observe(float(latency_s))
        self._endpoint_totals[endpoint] = self._endpoint_totals.get(endpoint, 0) + 1
        if status_code >= 400:
            self.errors_total.labels(
                endpoint=endpoint, status_code=str(status_code)
            ).inc()
            self._endpoint_errors[endpoint] = self._endpoint_errors.get(endpoint, 0) + 1
        total = self._endpoint_totals[endpoint]
        errs = self._endpoint_errors.get(endpoint, 0)
        self.error_rate.labels(endpoint=endpoint).set(errs / max(total, 1))

    def observe_prediction(self, pred_minutes: float, interval_width: float) -> None:
        self.prediction_minutes.labels(model_alias=self.model_alias).observe(float(pred_minutes))
        self.prediction_interval_width_minutes.labels(model_alias=self.model_alias).observe(
            float(interval_width)
        )

    def render_prometheus(self) -> bytes:
        mp_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
        if (
            not self._explicit_registry
            and mp_dir
            and Path(mp_dir).is_dir()
            and any(Path(mp_dir).glob("*.db"))
        ):
            mp_reg = CollectorRegistry()
            multiprocess.MultiProcessCollector(mp_reg)  # type: ignore[no-untyped-call]
            return bytes(generate_latest(mp_reg))
        return bytes(generate_latest(self.registry))


def resolve_bundle_dir(bundle_dir: Path | None = None) -> Path:
    """Resolve the model bundle directory from explicit arg or environment."""
    if bundle_dir is not None:
        return bundle_dir
    env_dir = os.environ.get("NYC_ETA_MODEL_DIR") or os.environ.get("NYC_ETA_BUNDLE")
    return Path(env_dir or "results/model_bundle")


def load_served_model(bundle_dir: Path, *, model_alias: str | None = None) -> ServedModel:
    """Load the served-model bundle produced by the training pipeline."""
    meta = json.loads((bundle_dir / "model_meta.json").read_text())
    _, infos, _ = build_zone_table(
        bundle_dir / meta["zone_lookup_file"],
        bundle_dir / meta["zone_shapefile_zip"],
    )
    zone_ids, matrix = load_distance_table(bundle_dir / meta["distance_table"])
    road = distance_dict(zone_ids, matrix)
    builder = FeatureBuilder(infos, road)
    booster = load_booster(
        str(bundle_dir / meta["booster_file"]),
        int(meta["best_iteration"]),
    )
    interval = ConformalInterval(
        q=float(meta["conformal_q"]),
        alpha=float(meta.get("alpha", 0.2)),
    )
    alias = model_alias or os.environ.get("NYC_ETA_MODEL_ALIAS", "champion")
    return ServedModel(
        booster=booster,
        best_iteration=int(meta["best_iteration"]),
        builder=builder,
        interval=interval,
        metadata=meta,
        model_alias=alias,
    )


def _zone_json(info: ZoneInfo) -> dict[str, Any]:
    return {
        "location_id": info.location_id,
        "zone": info.zone,
        "borough": info.borough,
        "lat": info.lat,
        "lon": info.lon,
    }


def _normalize_endpoint(path: str) -> str:
    known = {"/health", "/ready", "/zones", "/model-info", "/predict", "/metrics", "/"}
    return path if path in known else "/other"


def create_app(
    bundle_dir: Path | None = None,
    web_dist: Path | None = None,
    *,
    registry: CollectorRegistry | None = None,
    model_alias: str | None = None,
) -> FastAPI:
    bundle = resolve_bundle_dir(bundle_dir)
    dist = web_dist or Path(os.environ.get("NYC_ETA_WEB", "web/dist"))
    served = load_served_model(bundle, model_alias=model_alias)

    model_version = str(served.metadata.get("git_sha", "unknown"))
    trained_through = str(served.metadata.get("trained_through", "unknown"))
    raw_val_mae = served.metadata.get("val_mae")
    val_mae = float(raw_val_mae) if raw_val_mae is not None else None
    prom = ServiceMetrics(
        model_version=model_version,
        model_alias=served.model_alias,
        trained_through=trained_through,
        val_mae=val_mae,
        registry=registry,
    )

    app = FastAPI(title="NYC Taxi Trip-Time Service", version="0.2.0")
    app.state.served_model = served
    app.state.metrics = prom

    @app.middleware("http")
    async def prometheus_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        endpoint = _normalize_endpoint(request.url.path)
        t0 = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            if endpoint != "/metrics":
                prom.observe_http(
                    endpoint=endpoint,
                    method=request.method,
                    status_code=status_code,
                    latency_s=time.perf_counter() - t0,
                )

    modeled = [info for zone, info in served.builder.zone_infos.items()
               if config.VALID_ZONE_MIN <= zone <= config.VALID_ZONE_MAX]

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_version": model_version,
            "model_alias": served.model_alias,
            "trained_through": served.metadata.get("trained_through"),
            "n_zones": len(modeled),
        }

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        return {
            "ready": True,
            "model_version": model_version,
            "model_alias": served.model_alias,
        }

    @app.get("/metrics")
    def metrics_endpoint() -> Response:
        return Response(content=prom.render_prometheus(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/zones")
    def zones() -> dict[str, Any]:
        return {
            "zones": [_zone_json(info) for info in modeled]
        }

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        meta = served.metadata
        return {
            "model_version": model_version,
            "model_alias": served.model_alias,
            "trained_through": meta.get("trained_through"),
            "trained_months": meta.get("trained_months"),
            "validation_months": meta.get("validation_months"),
            "val_mae": meta.get("val_mae"),
            "best_iteration": served.best_iteration,
            "conformal_alpha": served.interval.alpha,
            "conformal_q": served.interval.q,
            "n_zones": len(modeled),
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        infos = served.builder.zone_infos
        if req.pickup_zone_id not in infos or req.dropoff_zone_id not in infos:
            raise HTTPException(
                422, "unknown zone id; valid LocationIDs are 1..263"
            )
        try:
            pickup = pd.Timestamp(req.pickup_datetime)
        except Exception as exc:
            raise HTTPException(422, f"bad pickup_datetime: {exc}") from exc
        if pickup.tzinfo is None:
            pickup = pickup.tz_localize(
                "America/New_York", nonexistent="shift_forward", ambiguous=True
            )
        else:
            pickup = pickup.tz_convert("America/New_York")

        feats = served.builder.features_for_zones(
            req.pickup_zone_id, req.dropoff_zone_id, pickup
        )
        assert_no_leakage(list(feats.keys()))
        row = pd.DataFrame([feats])
        categorical_columns(row)
        log_pred = served.booster.predict(
            row[config.FEATURE_COLUMNS],
            num_iteration=served.best_iteration,
        )
        pred_min = float(expm1_pred(np.asarray(log_pred))[0])
        lo, hi = predict_interval(np.asarray(log_pred), served.interval)
        lo_f = float(lo[0])
        hi_f = float(hi[0])
        prom.observe_prediction(pred_min, max(0.0, hi_f - lo_f))
        return PredictResponse(
            minutes=round(pred_min, 2),
            interval_80={
                "low": round(lo_f, 2),
                "high": round(hi_f, 2),
            },
            model_version=model_version,
            route=None,
        )

    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="web")
    else:

        @app.get("/")
        def root() -> dict[str, Any]:
            return {"service": "nyc-eta", "web": "not built"}

    return app


class _LazyASGIApp:
    """Module-level ASGI wrapper so ``uvicorn nyc_eta.service:app`` works safely."""

    def __init__(self) -> None:
        self._app: FastAPI | None = None

    def _get_app(self) -> FastAPI:
        if self._app is None:
            self._app = create_app()
        return self._app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        await self._get_app()(scope, receive, send)


app = _LazyASGIApp()
