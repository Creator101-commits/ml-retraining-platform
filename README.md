# Adaptive ML Retraining Platform

The supplied containers run one Uvicorn worker per instance. The HTTP error-rate gauge is local to that worker. To aggregate across replicas, sum the error and request counters separately by endpoint before dividing. Do not sum the gauges.

> End-to-end NYC Yellow Taxi ETA deployment system with historical stream replay, real drift detection, automated champion-challenger retraining, Adaptive Conformal Inference, FastAPI, MLflow, and Prometheus

The 36-month NYC Yellow Taxi study (2019-01 to 2021-12) is offline batch replay with a separate booking-schema audit. It scores monthly frames in process, not over HTTP. MLflow tracks experiments, not model registration. A separate live HTTP benchmark tests a file-backed serving bundle.

![NYC taxi ETA adaptive retraining platform results: monthly MAE by retraining policy through COVID, paired day-cluster bootstrap differences, drift-signal lead/lag correlations, Static vs ACI 80% coverage through COVID, two-sided log-volume shock, and 30-month TCO and retraining frequency](image.png)

## Kaggle CPU replay

[Manifest](results/manifest.json) | [Replay metrics](results/v2_platform_metrics.json) | Source `da21ce7d34ff`

| Policy | MAE (minutes) | Fits triggered | Fit time (s) | Modeled total cost (USD) |
|---|---:|---:|---:|---:|
| static | 3.7013 | 0 | 0.0 | 12239.91 |
| monthly | 3.2615 | 30 | 949.9 | 9427.84 |
| drift | 3.2950 | 22 | 698.6 | 10047.61 |
| drift_v2 | 3.3437 | 10 | 481.0 | 9915.19 |

Monthly refitting had the lowest error. Drift v2 promoted 8 challengers and spent less time fitting, but increased MAE versus monthly by 0.082 minutes (paired day-cluster bootstrap 95% CI [0.072, 0.091]). Cost estimates use a modeled penalty, not cloud invoices. The volume alarm uses a strict absolute log-ratio threshold > 0.40.

On matching rows from the same champion, average 80% interval coverage was 80.00% for adaptive and 79.83% for static intervals. The frozen-model full-population comparison in the figure measures system differences, not just calibration. The separate schema audit quarantined 20 injected events.

## Local serving

[Live HTTP and Prometheus benchmark](results/serving_http_bench.json): 600 successful responses, 0 errors, 340.0 requests/s. Median latency was 22.86 ms and p99 was 61.91 ms. This measures the local bundle, not the Kaggle replay.

## Architecture

```text
Offline: TLC frames -> champion -> drift monitors -> challenger gate -> promotion
Serving: model bundle -> FastAPI /predict and Prometheus /metrics
```

## Run It

`docker compose up --build` runs the API and Prometheus. `docker build -t nyc-eta-service .` builds the web-inclusive image. For the interactive map and drift explorer, run `npm ci`, `npm test`, `npm run dev` or `npm run build` in `web/`. The checked-in explorer includes all four replay policies (`static`, `monthly`, `drift`, and `drift_v2`).

```bash
uv sync
uv run ruff check .
uv run mypy src
uv run pytest -q
uv run python -m nyc_eta.serving.http_bench --bundle results/model_bundle --out results/serving_http_bench.json
uv run --with matplotlib python scripts/render_figure.py
docker compose up --build
```
