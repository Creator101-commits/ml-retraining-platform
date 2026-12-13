# Adaptive ML Retraining Platform

The supplied containers run one Uvicorn worker per instance. The HTTP error-rate gauge is local to that worker. To aggregate across replicas, sum the error and request counters separately by endpoint before dividing. Do not sum the gauges.

> End-to-end NYC Yellow Taxi ETA deployment system with historical stream replay, real drift detection, automated champion-challenger retraining, Adaptive Conformal Inference, FastAPI, MLflow, and Prometheus

The 36-month NYC Yellow Taxi study (2019-01 to 2021-12) is offline batch replay with a separate booking-schema audit. It scores monthly frames in process, not over HTTP. MLflow tracks experiments, not model registration. A separate live HTTP benchmark tests a file-backed serving bundle. Historical results predate the corrected refit, PSI, validation and interval comparisons.

![NYC taxi ETA adaptive retraining platform results: monthly MAE by retraining policy through COVID, paired day-cluster bootstrap differences, drift-signal lead/lag correlations, Static vs ACI 80% coverage through COVID, two-sided log-volume shock, and 30-month TCO and retraining frequency](image.png)

All figures and tables are generated directly from verified 36-month Kaggle CPU outputs ([`results/manifest.json`](results/manifest.json), [`results/v2_platform_metrics.json`](results/v2_platform_metrics.json)) and live TCP HTTP serving benchmarks ([`results/serving_http_bench.json`](results/serving_http_bench.json)).

## Verified 36-Month Retraining & Champion-Challenger Results (`results/`)

Evaluated over the 30 deployment months (`2019-07` to `2021-12`) with strict causal ordering (`ordering_ok: true`):

| Policy | Retrains Triggered | Promoted / Rejected | Mean Monthly MAE (min) | Measured Retrain Compute | 30-Month Cost (USD) |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `static` (frozen 2019-06 model) | 0 | — | 3.701 | 0.0 s | \$12,239.91 |
| **`monthly` (unconditional schedule)** | **30** | — | **3.262** | — | **\$9,427.84** |
| `drift` (v1 heuristic trigger) | 22 | — | 3.295 | — | \$10,047.61 |
| **`drift_v2` (drift -> challenger -> gate)** | **15** | **12 promoted / 3 rejected** | **3.386** | **326.6 s** | **\$10,370.58** |

Key empirical findings:
- **Real drift-to-retraining loop (`drift_v2`):** Combining two-sided log-volume shock (`|log(V_t / V_ref)| > 0.40`, catching April 2020 immediately at `2.55`), covariate PSI, prediction Wasserstein distance, and Page-Hinkley / ADWIN concept drift triggered **15 retrains** across 30 months (half the frequency of monthly retraining). Each alarm trained a fresh LightGBM challenger on the rolling window and evaluated it on held-out validation data against the incumbent champion: **12 challengers were promoted** (resetting the drift reference distribution) and **3 challengers were rejected** when they failed to beat the champion.
- **Honest cost/accuracy tradeoff:** Under the modeled SLA-penalty ledger (`$275/mo` serving + `$4.50/retrain` + MAE SLA penalty), unconditional `monthly` retraining achieves the lowest MAE (`3.262 min`) and total cost (`$9,427.84`), while `drift_v2` cuts retraining compute by `50%` (`15` vs `30` runs, `326.6 s` total wall time) and reduces MAE by `0.315 min` vs the frozen static model (`3.386` vs `3.701 min`).

### Adaptive Conformal Inference (ACI) vs Static 80% Prediction Intervals

| Period | Static Conformal Coverage (Width) | ACI Coverage (Width) | Target |
| :--- | ---: | ---: | ---: |
| 30-month deployment mean | 76.40% (`12.42 min`) | **80.00%** (`11.76 min`) | 80.0% |
| Worst single month | 52.44% | **79.85%** | 80.0% |
| April 2020 COVID shock (`2020-04`) | 52.44% (`12.40 min`) | **80.13%** (`20.51 min`) | 80.0% |
| May 2020 (`2020-05`) | 61.04% (`13.67 min`) | **79.93%** (`16.73 min`) | 80.0% |
| June 2020 (`2020-06`) | 67.12% (`13.24 min`) | **79.98%** (`10.59 min`) | 80.0% |

This is a system comparison, not an isolated ACI effect: static intervals use a frozen predictor on all trips; ACI uses changing champions and sampled trips, assuming immediate labels in pickup order. Retraining receives labels at month end. New runs also record fixed-width-rule intervals on the same champion and sample (`matched_static_*`). The historical bundle reports the initial selection MAE and mislabels alpha as confidence; new exports use their own 20% holdout.

## Live HTTP Serving & Prometheus Telemetry (`results/serving_http_bench.json`)

Benchmarked against the real running `uvicorn` FastAPI server serving the trained 36-month LightGBM champion bundle (`results/model_bundle/`, `600` real TCP HTTP `POST /predict` requests after `20` warmups at concurrency `8`):

- **Throughput:** **`367.42 QPS`** (`1.633 s` total, `0 / 600` HTTP errors)
- **End-to-end TCP HTTP latency:** `p50 = 21.94 ms`, `p95 = 26.10 ms`, `p99 = 29.09 ms`, `max = 33.32 ms`
- **Live Prometheus `/metrics` scrape verified (`200 OK`):** exports real request counters (`nyc_eta_http_requests_total`), error rates (`nyc_eta_http_error_rate`), latency histograms (`nyc_eta_request_latency_seconds`), prediction & interval-width distributions (`nyc_eta_prediction_minutes`, `nyc_eta_prediction_interval_width_minutes`), and active champion metadata (`nyc_eta_model_info`).
- **Separate one-shot schema audit:** quarantined `20/20` (`100%`) injected post-trip leakage and corrupt events while ingesting `200/200` valid trips cleanly.

## Architecture

```text
Offline: TLC frames -> champion -> drift monitors -> challenger gate -> promotion
Serving: model bundle -> FastAPI /predict and Prometheus /metrics
```

## Run It

`docker compose up --build` runs the API and Prometheus. `docker build -t nyc-eta-service .` builds the web-inclusive image. For the interactive map and drift explorer, run `npm ci`, `npm test`, `npm run dev` or `npm run build` in `web/`. The checked-in explorer shows the original replay policies.

```bash
uv sync
uv run ruff check .
uv run mypy src
uv run pytest -q
uv run python -m nyc_eta.serving.http_bench --bundle results/model_bundle --out results/serving_http_bench.json
uv run --with matplotlib python scripts/render_figure.py
docker compose up --build
```
