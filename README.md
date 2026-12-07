# Production ML Platform with Automated Retraining

> End-to-end MLOps: Kafka, Feast, Ray/W&B, MLflow, K8s canaries, and drift monitoring

How do you turn an offline taxi ETA retraining benchmark into a
production ML platform that ingests live streams, prevents
training-serving skew, detects both data and concept drift without
false-alarm fatigue, and rolls back broken models automatically? This
project implements a 36-month NYC Yellow Taxi ETA ML platform with Kafka
streaming, a Feast offline/online feature store, Ray Tune + W&B sweeps,
MLflow registry, upgraded two-sided drift + Adaptive Conformal
Inference, Docker/Kubernetes canary deployments with Prometheus
auto-rollback, and infrastructure cost modeling.

![NYC taxi ETA and v2 platform results: monthly MAE by retraining policy through COVID, paired bootstrap differences, drift-signal lead/lag correlations, Static vs ACI 80% coverage through COVID, two-sided log-volume shock, and 30-month TCO and platform gates](image.png)

The figure shows the verified full 36-month NYC TLC + v2 platform
Kaggle CPU benchmark (`results/manifest.json` and
`results/v2_platform_metrics.json`): (a) monthly MAE per policy across
the 30 deployment months (2019-07 to 2021-12), (b) paired day-cluster
bootstrap differences, (c) drift lead/lag correlations, (d) Static vs
Adaptive Conformal Inference (ACI) 80% interval coverage through the
COVID shock, (e) two-sided log-volume shock catching April 2020
(`2.55`), and (f) 30-month Total Cost of Ownership (TCO) ledger with
verified platform invariants.

## Verified full 36-month NYC TLC + v2 platform results (`results/`)

Executed on real NYC Yellow Taxi data (`2019-01` to `2021-12`, 36
months, Kaggle CPU runtime `5,056.3s`, `ordering_ok: true`, source
digest `cb3e83e1dabd`), paired with 52 passing local pytest tests, ruff
clean, and strict mypy across 30 source files:

### Retraining policy MAE and 30-month TCO (2019-07 to 2021-12)

| Policy | Mean Monthly MAE (min) | 30-Month TCO (USD) | Retrains |
| :--- | ---: | ---: | ---: |
| `static` | 3.701 | $16,589.90 | 0 |
| **`monthly`** | **3.262** | **$13,777.80** | 30 |
| `drift` | 3.295 | $14,397.60 | 22 |

### Adaptive Conformal Inference (ACI) vs Static 80% Coverage through COVID

| Metric / Month | Static Conformal | ACI (v2) | Target |
| :--- | ---: | ---: | ---: |
| Overall 30-month mean | 76.40% | **80.00%** | 80.0% |
| Worst month (min) | 52.44% | **79.83%** | 80.0% |
| April 2020 (`2020-04`) | 52.44% | **80.13%** | 80.0% |
| May 2020 (`2020-05`) | 61.04% | **80.00%** | 80.0% |
| June 2020 (`2020-06`) | 67.12% | **79.93%** | 80.0% |

- **Two-sided volume shock + delayed-label concept drift**: catches the
  April 2020 COVID collapse immediately (`april_2020_vol_alarm: true`,
  `log_volume_shock = 2.546`), fixing v1's one-sided volume blind spot.
- **Training-serving parity and streaming DLQ**: Feast offline/online
  feature parity verified across 50 real NYC zones with
  `max_abs_diff = 0.0` (`atol = 1e-6`); Kafka/Redpanda ingestion
  quarantined `20/20` (`100.0%`) injected post-trip leakage and corrupt
  events into the DLQ while passing `200/200` valid trips.
- **Kubernetes canary auto-rollback**: healthy canary progressed cleanly
  to `100%` traffic weight; chaos fault-injection triggered automated
  Prometheus SLO rollback (`chaos_rolled_back: true`).

## How it works

```text
NYC TLC Parquet (36 mos) + Kafka streams (DLQ) -> Feast (Parquet + Redis)
-> Ray Tune + W&B sweeps -> Champion/Challenger Gate -> MLflow Registry
-> K8s NGINX Canary (90/10 -> 100/0) + FastAPI + Prometheus/Grafana
-> Two-sided Data + Delayed-Label Concept Drift + ACI -> Auto-Retrain / Rollback
```

## Run it

```bash
uv sync
uv run pytest
uv run ruff check .
uv run mypy src
uv run --with matplotlib python scripts/render_figure.py
```

Full 36-month historical replay runs on Kaggle CPU or Colab Pro High-RAM:

```bash
scripts/kaggle_run.sh --smoke
scripts/kaggle_run.sh
```

## Notes

- Archived v1 Kaggle outputs live in `Creator101-commits/ml-artifacts-archive`.
