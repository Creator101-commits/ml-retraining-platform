# ML Retraining Platform

Predicts NYC Yellow Taxi trip times and watches for traffic changes (like COVID-19) so the model knows when to retrain itself.

Includes a 36-month historical replay (2019 to 2021), a live FastAPI prediction server with Prometheus metrics, and an [interactive web explorer](https://creator101-commits.github.io/ml-retraining-platform/).

![NYC taxi retraining results](image.png)

## Benchmarks

36-month offline replay on Kaggle CPU. [Manifest](results/manifest.json) | [Replay metrics](results/v2_platform_metrics.json)

| Retraining strategy | Avg error (minutes) | Retrains | Total train time | Modeled cost (USD) |
|---|---:|---:|---:|---:|
| `static` (never retrain) | 3.7013 | 0 | 0.0 s | 12,239.91 |
| `monthly` (retrain every month) | **3.2615** | 30 | 949.9 s | **9,427.84** |
| `drift` (retrain on alarms) | 3.2950 | 22 | 698.6 s | 10,047.61 |
| `drift_v2` (stricter alarms + check) | 3.3437 | 10 | 481.0 s | 9,915.19 |

- **Retraining trade-off:** Monthly retraining gave the lowest error. `drift_v2` cut training time nearly in half (10 retrains, 8 new models accepted), with +0.082 min higher average error than monthly (95% CI [0.072, 0.091]). Cost numbers use a simple penalty formula, not real cloud bills.
- **Uncertainty ranges:** On matching trips, adaptive 80% time ranges covered **80.00%** of actual trips vs **79.83%** for fixed ranges.
- **Bad-data filter:** A separate schema check blocked all 20 injected bad records.
- **Local web server speed** ([HTTP benchmark](results/serving_http_bench.json)): 600 requests, 0 errors, **340.0 req/s**, 22.86 ms median latency, 61.91 ms p99.

**Notes:** The 36-month replay runs offline in Python rather than over HTTP, MLflow logs runs without model registration, and the Docker server runs one worker per container.

## Run it

```bash
# Run the prebuilt API + web explorer via Docker (GitHub Packages)
docker run -p 8000:8000 ghcr.io/creator101-commits/ml-retraining-platform:latest

# Or run tests and local benchmark from source
uv sync
uv run pytest -q
uv run python -m nyc_eta.serving.http_bench --bundle results/model_bundle --out results/serving_http_bench.json
docker compose up --build
```

For the web explorer (shows all four policies), run `npm ci && npm run dev` inside `web/`.
