"""Real TCP HTTP serving benchmark against a live uvicorn FastAPI process.

Spawns an actual ``uvicorn`` server process serving a real model bundle,
sends concurrent HTTP ``POST /predict`` requests over TCP using
``httpx.AsyncClient``, scrapes real ``GET /metrics`` in Prometheus
exposition format, and writes verified latency, throughput, error-rate,
and metric-count results to JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from prometheus_client.parser import text_string_to_metric_families

from nyc_eta import config


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def parse_prometheus_metrics(exposition: str) -> dict[str, Any]:
    """Parse real Prometheus exposition text into structured metric summaries."""
    parsed: dict[str, Any] = {
        "predict_requests_200": 0.0,
        "predict_http_errors": 0.0,
        "total_http_requests": 0.0,
        "total_http_errors": 0.0,
        "latency_observations_predict": 0.0,
        "prediction_observations": 0.0,
        "interval_width_observations": 0.0,
        "model_info_labels": {},
        "metric_families_present": [],
    }
    for family in text_string_to_metric_families(exposition):
        parsed["metric_families_present"].append(family.name)
        for sample in family.samples:
            if sample.name == "nyc_eta_http_requests_total":
                parsed["total_http_requests"] += float(sample.value)
                if (
                    sample.labels.get("endpoint") == "/predict"
                    and sample.labels.get("status_code") == "200"
                ):
                    parsed["predict_requests_200"] += float(sample.value)
            elif sample.name == "nyc_eta_http_errors_total":
                parsed["total_http_errors"] += float(sample.value)
                if sample.labels.get("endpoint") == "/predict":
                    parsed["predict_http_errors"] += float(sample.value)
            elif (
                sample.name == "nyc_eta_request_latency_seconds_count"
                and sample.labels.get("endpoint") == "/predict"
            ):
                parsed["latency_observations_predict"] += float(sample.value)
            elif sample.name == "nyc_eta_prediction_minutes_count":
                parsed["prediction_observations"] += float(sample.value)
            elif sample.name == "nyc_eta_prediction_interval_width_minutes_count":
                parsed["interval_width_observations"] += float(sample.value)
            elif sample.name == "nyc_eta_model_info" and float(sample.value) == 1.0:
                parsed["model_info_labels"] = dict(sample.labels)
    parsed["metric_families_present"] = sorted(set(parsed["metric_families_present"]))
    return parsed


def _build_payloads(
    zone_ids: list[int], n_requests: int, *, seed: int = 42
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    pu_choices = rng.choice(zone_ids, size=n_requests, replace=True)
    do_choices = rng.choice(zone_ids, size=n_requests, replace=True)
    hours = rng.integers(0, 24, size=n_requests)
    days = rng.integers(1, 29, size=n_requests)
    months = rng.integers(1, 13, size=n_requests)
    payloads: list[dict[str, Any]] = []
    for pu, do, mo, day, hr in zip(
        pu_choices, do_choices, months, days, hours, strict=True
    ):
        payloads.append(
            {
                "pickup_zone_id": int(pu),
                "dropoff_zone_id": int(do),
                "pickup_datetime": f"2021-{int(mo):02d}-{int(day):02d}T{int(hr):02d}:15:00",
            }
        )
    return payloads


async def _wait_until_ready(
    client: httpx.AsyncClient, base_url: str, timeout_s: float
) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    last_err = ""
    while time.perf_counter() < deadline:
        try:
            resp = await client.get(f"{base_url}/health")
            if resp.status_code == 200:
                ready = await client.get(f"{base_url}/ready")
                if ready.status_code == 200 and ready.json().get("ready") is True:
                    return dict(resp.json())
        except Exception as exc:
            last_err = str(exc)
        await asyncio.sleep(0.1)
    raise RuntimeError(
        f"uvicorn server at {base_url} did not become ready within {timeout_s}s: {last_err}"
    )


async def _run_client_load(
    base_url: str,
    *,
    n_requests: int,
    warmup_requests: int,
    concurrency: int,
    startup_timeout_s: float,
    seed: int,
) -> dict[str, Any]:
    timeout = httpx.Timeout(30.0, connect=5.0)
    limits = httpx.Limits(
        max_connections=max(concurrency * 2, 20),
        max_keepalive_connections=max(concurrency * 2, 20),
    )
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        health_payload = await _wait_until_ready(client, base_url, startup_timeout_s)
        zones_resp = await client.get(f"{base_url}/zones")
        zones_resp.raise_for_status()
        zone_ids = [
            int(z["location_id"])
            for z in zones_resp.json()["zones"]
            if 1 <= int(z["location_id"]) <= config.N_ZONES
        ]
        if not zone_ids:
            raise RuntimeError("GET /zones returned empty zone list")

        warmup_payloads = _build_payloads(zone_ids, warmup_requests, seed=seed + 1)
        for p in warmup_payloads:
            r = await client.post(f"{base_url}/predict", json=p)
            r.raise_for_status()

        payloads = _build_payloads(zone_ids, n_requests, seed=seed)
        sem = asyncio.Semaphore(max(1, concurrency))
        latencies_ms: list[float] = []
        status_counts: dict[str, int] = {}
        preds_min: list[float] = []
        widths_min: list[float] = []
        errors = 0

        async def _one_request(body: dict[str, Any]) -> None:
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                try:
                    resp = await client.post(f"{base_url}/predict", json=body)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    latencies_ms.append(dt_ms)
                    code_s = str(resp.status_code)
                    status_counts[code_s] = status_counts.get(code_s, 0) + 1
                    if resp.status_code == 200:
                        data = resp.json()
                        preds_min.append(float(data["minutes"]))
                        iv = data["interval_80"]
                        widths_min.append(float(iv["high"]) - float(iv["low"]))
                    else:
                        errors += 1
                except Exception:
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    latencies_ms.append(dt_ms)
                    status_counts["exception"] = status_counts.get("exception", 0) + 1
                    errors += 1

        t_bench_start = time.perf_counter()
        await asyncio.gather(*(_one_request(p) for p in payloads))
        total_elapsed_s = time.perf_counter() - t_bench_start

        metrics_resp = await client.get(f"{base_url}/metrics")
        metrics_resp.raise_for_status()
        prom_summary = parse_prometheus_metrics(metrics_resp.text)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    pred_arr = np.asarray(preds_min, dtype=np.float64)
    width_arr = np.asarray(widths_min, dtype=np.float64)
    return {
        "transport": "tcp_http",
        "server": "uvicorn",
        "base_url": base_url,
        "health": health_payload,
        "config": {
            "n_requests": int(n_requests),
            "warmup_requests": int(warmup_requests),
            "concurrency": int(concurrency),
            "seed": int(seed),
        },
        "throughput": {
            "total_elapsed_s": round(float(total_elapsed_s), 4),
            "qps": round(float(n_requests / max(total_elapsed_s, 1e-9)), 2),
        },
        "latency_ms": {
            "mean": round(float(np.mean(lat_arr)), 3) if len(lat_arr) else float("nan"),
            "p50": round(float(np.percentile(lat_arr, 50)), 3) if len(lat_arr) else float("nan"),
            "p95": round(float(np.percentile(lat_arr, 95)), 3) if len(lat_arr) else float("nan"),
            "p99": round(float(np.percentile(lat_arr, 99)), 3) if len(lat_arr) else float("nan"),
            "max": round(float(np.max(lat_arr)), 3) if len(lat_arr) else float("nan"),
        },
        "errors": {
            "count": int(errors),
            "error_rate": round(float(errors / max(n_requests, 1)), 6),
            "status_counts": status_counts,
        },
        "predictions": {
            "n_scored": int(len(pred_arr)),
            "mean_minutes": round(float(np.mean(pred_arr)), 3) if len(pred_arr) else float("nan"),
            "p50_minutes": round(float(np.percentile(pred_arr, 50)), 3)
            if len(pred_arr)
            else float("nan"),
            "p95_minutes": round(float(np.percentile(pred_arr, 95)), 3)
            if len(pred_arr)
            else float("nan"),
            "mean_interval_80_width_minutes": round(float(np.mean(width_arr)), 3)
            if len(width_arr)
            else float("nan"),
        },
        "prometheus_scrape": {
            "status_code": 200,
            "content_type": metrics_resp.headers.get("content-type", ""),
            **prom_summary,
        },
    }


def run_http_benchmark(
    bundle_dir: Path = Path("results/model_bundle"),
    *,
    out_path: Path | None = None,
    n_requests: int = 300,
    warmup_requests: int = 20,
    concurrency: int = 10,
    startup_timeout_s: float = 25.0,
    seed: int = 42,
    model_alias: str = "champion",
) -> dict[str, Any]:
    """Spawn a real uvicorn process, run concurrent TCP HTTP requests, scrape /metrics."""
    bundle = Path(bundle_dir).resolve()
    if not (bundle / "model_meta.json").exists():
        raise FileNotFoundError(f"Model bundle not found at {bundle}")

    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["NYC_ETA_MODEL_DIR"] = str(bundle)
    env["NYC_ETA_BUNDLE"] = str(bundle)
    env["NYC_ETA_MODEL_ALIAS"] = model_alias
    env.pop("PROMETHEUS_MULTIPROC_DIR", None)

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "nyc_eta.service:create_app",
        "--factory",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        result = asyncio.run(
            _run_client_load(
                base_url,
                n_requests=n_requests,
                warmup_requests=warmup_requests,
                concurrency=concurrency,
                startup_timeout_s=startup_timeout_s,
                seed=seed,
            )
        )
        result["bundle_dir"] = str(bundle_dir)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark the live FastAPI + Prometheus NYC ETA service over real TCP HTTP."
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("results/model_bundle"),
        help="Path to model bundle directory.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/serving_http_bench.json"),
        help="Path to write JSON benchmark output.",
    )
    parser.add_argument("--n-requests", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    result = run_http_benchmark(
        args.bundle,
        out_path=args.out,
        n_requests=args.n_requests,
        warmup_requests=args.warmup,
        concurrency=args.concurrency,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
