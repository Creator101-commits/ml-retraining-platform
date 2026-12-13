"""Service endpoint tests against a tiny fixture model bundle."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapefile
from fastapi.testclient import TestClient

from nyc_eta import config, models
from nyc_eta.features import holiday_dates
from nyc_eta.routing import save_distance_table
from nyc_eta.service import create_app


def _write_zones_zip(path: Path, n: int = 10, strict=False) -> None:
    """Minimal valid shapefile zip: one square polygon per LocationID."""
    shp_path = path.with_suffix(".shp")
    w = shapefile.Writer(str(shp_path))
    w.field("LocationID", "N", size=10)
    for i in range(1, n + 1):
        lat = 40.70 + 0.01 * i
        lon = -74.00 - 0.01 * i
        # ~0.005-degree square around the centroid
        ring = [
            [lon - 0.005, lat - 0.005],
            [lon + 0.005, lat - 0.005],
            [lon + 0.005, lat + 0.005],
            [lon - 0.005, lat + 0.005],
            [lon - 0.005, lat - 0.005],
        ]
        w.poly([ring])
        w.record(i)
    w.close()
    with zipfile.ZipFile(path, "w") as zf:
        for ext in ("shp", "shx", "dbf"):
            p = path.with_suffix(f".{ext}")
            if p.exists():
                zf.write(p, p.name)
                p.unlink()


def _write_lookup_csv(path: Path, n: int = 10) -> None:
    boroughs = ["Manhattan", "Brooklyn", "Queens"]
    lines = ["LocationID,BoroughID,Borough,Zone,service_zone"]
    for i in range(1, n + 1):
        lines.append(
            f"{i},{i % 4 + 1},{boroughs[i % 3]},Zone{i},Yellow"
        )
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def bundle(tmp_path: Path, feature_frame) -> Path:
    """A real (tiny) served-model bundle in tmp_path."""
    b = tmp_path / "bundle"
    b.mkdir()

    train = feature_frame.iloc[:150]
    cfg = models.LGBMConfig(num_leaves=15, min_data_in_leaf=10)
    model = models.train_lgbm_fixed(train, cfg, iterations=5)
    models.save_booster(model, str(b / "model.txt"))

    _write_lookup_csv(b / "taxi_zone_lookup.csv")
    _write_zones_zip(b / "taxi_zones.zip", strict=False)

    zone_ids = list(range(1, 11))
    mat = np.full((10, 10), np.nan)
    for i in range(10):
        for j in range(10):
            mat[i, j] = 0.5 + 0.1 * abs(i - j)
    save_distance_table({}, zone_ids, b / "_tmp.npz")  # placeholder shape
    # rewrite with real matrix via npz directly
    np.savez_compressed(
        b / "distances.npz",
        zone_ids=np.array(zone_ids),
        matrix=mat,
    )
    (b / "_tmp.npz").unlink(missing_ok=True)

    meta = {
        "booster_file": "model.txt",
        "best_iteration": 5,
        "conformal_q": 0.4,
        "alpha": 0.2,
        "zone_lookup_file": "taxi_zone_lookup.csv",
        "zone_shapefile_zip": "taxi_zones.zip",
        "distance_table": "distances.npz",
        "trained_through": "2021-12",
        "trained_months": ["2019-01"],
        "validation_months": ["2019-05"],
        "val_mae": 4.0,
        "git_sha": "fixture-sha",
        "model_note": "fixture bundle",
        "confidence": 0.8,
    }
    (b / "model_meta.json").write_text(json.dumps(meta))
    return b


@pytest.fixture
def client(bundle, tmp_path) -> TestClient:
    web = tmp_path / "webdist"
    web.mkdir()
    (web / "index.html").write_text("<html>fixture</html>")
    app = create_app(bundle_dir=bundle, web_dist=web)
    return TestClient(app)


def test_future_federal_holiday() -> None:
    assert pd.Timestamp("2027-01-01") in holiday_dates(2027)
    assert pd.Timestamp("2027-01-04") not in holiday_dates(2027)


class TestService:
    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_ready(self, client):
        r = client.get("/ready")
        assert r.status_code == 200
        assert r.json()["ready"] is True

    def test_zones(self, client):
        r = client.get("/zones")
        assert r.status_code == 200
        zones = r.json()["zones"]
        assert len(zones) == 10
        assert zones[0]["location_id"] == 1

    def test_model_info(self, client):
        r = client.get("/model-info")
        assert r.status_code == 200
        body = r.json()
        assert body["model_version"] == "fixture-sha"
        assert body["val_mae"] == 4.0
        assert body["trained_through"] == "2021-12"

    @pytest.mark.parametrize("extra", ["trip_distance", "fare_amount", "dropoff_datetime"])
    def test_post_trip_fields_are_rejected(self, client, extra):
        response = client.post("/predict", json={
            "pickup_zone_id": 1, "dropoff_zone_id": 2,
            "pickup_datetime": "2019-07-04T08:30:00", extra: 1,
        })
        assert response.status_code == 422
        assert response.json()["detail"][0]["type"] == "extra_forbidden"

    def test_predict_ok(self, client):
        r = client.post("/predict", json={
            "pickup_zone_id": 1, "dropoff_zone_id": 2,
            "pickup_datetime": "2019-07-04T08:30:00",
        })
        assert r.status_code == 200
        body = r.json()
        assert body["minutes"] > 0
        assert body["interval_80"]["low"] <= body["minutes"]
        assert body["interval_80"]["high"] >= body["minutes"]
        assert body["model_version"] == "fixture-sha"
        assert body["route"] is None

    def test_predict_rejects_out_of_range_zone(self, client):
        r = client.post("/predict", json={
            "pickup_zone_id": 999, "dropoff_zone_id": 2,
            "pickup_datetime": "2019-07-04T08:30:00",
        })
        assert r.status_code == 422

    def test_predict_rejects_zone_264(self, client):
        # 264/265 are external zones outside the valid 1..263 range.
        r = client.post("/predict", json={
            "pickup_zone_id": 264, "dropoff_zone_id": 2,
            "pickup_datetime": "2019-07-04T08:30:00",
        })
        assert r.status_code == 422

    def test_predict_rejects_bad_datetime(self, client):
        r = client.post("/predict", json={
            "pickup_zone_id": 1, "dropoff_zone_id": 2,
            "pickup_datetime": "not-a-date",
        })
        assert r.status_code == 422

    def test_web_index_served(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "fixture" in r.text

    def test_no_forbidden_fields_in_request_model(self):
        # the request schema must not accept post-trip fields
        from nyc_eta.service import PredictRequest

        fields = set(PredictRequest.model_fields)
        assert fields == {
            "pickup_zone_id", "dropoff_zone_id", "pickup_datetime"
        }
        assert not (fields & config.FORBIDDEN_FEATURES)

    def test_prometheus_metrics_endpoint_tracks_requests_latency_preds_and_errors(
        self, client
    ):
        from nyc_eta.serving.http_bench import parse_prometheus_metrics

        ok = client.post(
            "/predict",
            json={
                "pickup_zone_id": 1,
                "dropoff_zone_id": 2,
                "pickup_datetime": "2019-07-04T08:30:00",
            },
        )
        assert ok.status_code == 200
        bad = client.post(
            "/predict",
            json={
                "pickup_zone_id": 264,
                "dropoff_zone_id": 2,
                "pickup_datetime": "2019-07-04T08:30:00",
            },
        )
        assert bad.status_code == 422

        m = client.get("/metrics")
        assert m.status_code == 200
        assert "text/plain" in m.headers["content-type"]
        body = m.text
        assert "nyc_eta_http_requests_total" in body
        assert "nyc_eta_request_latency_seconds" in body
        assert "nyc_eta_prediction_minutes" in body
        assert "nyc_eta_prediction_interval_width_minutes" in body
        assert "nyc_eta_model_info" in body
        assert "nyc_eta_http_error_rate" in body

        parsed = parse_prometheus_metrics(body)
        assert parsed["predict_requests_200"] == pytest.approx(1.0)
        assert parsed["predict_http_errors"] == pytest.approx(1.0)
        assert parsed["prediction_observations"] == pytest.approx(1.0)
        assert parsed["interval_width_observations"] == pytest.approx(1.0)
        assert parsed["model_info_labels"]["model_version"] == "fixture-sha"
        assert parsed["model_info_labels"]["model_alias"] == "champion"

    def test_resolve_bundle_dir_reads_nyc_eta_model_dir(self, monkeypatch, bundle):
        from nyc_eta.service import resolve_bundle_dir

        monkeypatch.setenv("NYC_ETA_MODEL_DIR", str(bundle))
        assert resolve_bundle_dir() == bundle

    def test_live_tcp_http_benchmark_and_metrics_scrape(self, bundle, tmp_path):
        from nyc_eta.serving.http_bench import run_http_benchmark

        out_json = tmp_path / "serving_bench.json"
        res = run_http_benchmark(
            bundle,
            out_path=out_json,
            n_requests=20,
            warmup_requests=4,
            concurrency=4,
            seed=7,
        )
        assert out_json.exists()
        assert res["transport"] == "tcp_http"
        assert res["errors"]["count"] == 0
        assert res["errors"]["error_rate"] == 0.0
        assert res["throughput"]["qps"] > 0.0
        assert res["latency_ms"]["p50"] > 0.0
        assert res["latency_ms"]["p99"] >= res["latency_ms"]["p50"]
        assert res["prometheus_scrape"]["status_code"] == 200
        assert res["prometheus_scrape"]["predict_requests_200"] == pytest.approx(24.0)
        assert res["prometheus_scrape"]["predict_http_errors"] == pytest.approx(0.0)
        assert res["prometheus_scrape"]["prediction_observations"] == pytest.approx(24.0)
