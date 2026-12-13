# Compliance & Remediation Checklist — `ml-retraining-platform`

## Local remediation status

Local pytest: 59 passed. Ruff and mypy over `src` passed. No new production benchmark was run. The original findings below describe the baseline; unchecked items still require implementation or verification. Local tests do not establish the validity of archived metrics.

Kaggle CPU: rerun the 36-month replay and compare matched intervals, drift and gate outputs. Verify served bundle, HTTP benchmark, web exports, charts and containers separately. Web: 24 tests passed, typecheck and build passed. Docker was not available.

This document enumerates every technical credibility, accuracy, architecture, methodology, provenance, testing, and repository-hygiene issue identified during a full audit of `ml-retraining-platform`. It is structured so an autonomous coding agent can work through items sequentially, checking off each `- [ ]` upon verified completion.

---

## Overview & Baseline

### Issue Summary
| Severity | Count | Issue IDs |
| :--- | ---: | :--- |
| **High** | 4 | `ISSUE-01` through `ISSUE-04` |
| **Medium** | 10 | `ISSUE-05` through `ISSUE-14` |
| **Low & Polish** | 12 | `ISSUE-15` through `ISSUE-26` |
| **Total** | **26** | `ISSUE-01` – `ISSUE-26` |

### Verified Baseline (Pre-Remediation)
- **Git HEAD:** `0a721a432c76241b96390178910d1e05d14ee010` (clean working tree)
- **Unit & Integration Tests:** `.venv/bin/pytest --no-cov -p no:cacheprovider -v` → **55 passed, 0 failed** (`8.12s`), **18,555 warnings**
- **Linter:** `.venv/bin/ruff check --no-cache .` → **All checks passed**
- **Type Checker:** `.venv/bin/mypy --no-incremental --cache-dir=/dev/null src` → **Success: no issues found in 28 source files**
- **Web Tests (`web/`):** Not run locally (`web/node_modules` not installed)

### Scope Split: Local-Only Fixes vs. Benchmark / Kaggle Re-run Required
- **Local-only fixes (no 36-month Kaggle re-run required):** `ISSUE-02`, `ISSUE-04`, `ISSUE-12`, `ISSUE-13`, `ISSUE-14` (if pruning dead schemas/aggregator), `ISSUE-15` (panel updates using existing JSON), `ISSUE-16`, `ISSUE-17` (requires only a local `http_bench` re-run, ~2–5 s), `ISSUE-18`, `ISSUE-19`, `ISSUE-20`, `ISSUE-21`, `ISSUE-22`, `ISSUE-23`, `ISSUE-24`, `ISSUE-25`, `ISSUE-26`.
- **Requires a 36-month Kaggle re-run (to regenerate `results/` artifacts cleanly) OR explicit scope reduction + disclosure in `README.md`:**
  - `ISSUE-01` (if wiring MLflow Model Registry into `replayer.py` so `results/mlflow.db` contains real registered models and `drift_v2` runs; local-only if instead removing the MLflow Registry claim from `README.md`)
  - `ISSUE-03` (local-only if aligning `README.md` wording to accurately describe offline replay + separate live HTTP serving benchmark; requires replay harness + re-run if actually streaming into FastAPI)
  - `ISSUE-05` (requires re-running `run_v2_platform_stage` to add controlled apples-to-apples ACI vs. Static conformal metrics on the same model/sample; or explicit disclosure in `README.md`)
  - `ISSUE-06` (refitting promoted challengers on the full rolling window changes `drift_v2` monthly MAE and requires a full 36-month re-run to update `results/v2_platform_metrics.json`, `results/manifest.json`, `image.png`, and `README.md`)
  - `ISSUE-07` (clean committed `git_sha` inside `results/*.json` requires committing all code fixes **before** launching the final Kaggle run and `http_bench`)
  - `ISSUE-08` (fixing `ph_max_stat` logging requires a re-run to populate non-zero values in `results/v2_platform_metrics.json`)
  - `ISSUE-09` (fixing `model_meta.json` `val_mae` and `confidence` requires regenerating the served model bundle in a full run, or explicitly documenting the split if not re-run)
  - `ISSUE-10` (fixing `hpo_and_gate` sample parity and out-of-sample conformal calibration requires a re-run to update `results/v2_platform_metrics.json`)
  - `ISSUE-11` (fixing categorical PSI / drift thresholds requires a re-run to update `results/v2_platform_metrics.json`)

> **Recommended Execution Order:** Fix all code, test, Docker, and script issues first -> commit cleanly to `git` -> run the full 36-month Kaggle benchmark from the clean `HEAD` commit (resolving `ISSUE-01`, `ISSUE-05`–`ISSUE-11` in one run) -> copy artifacts into `results/` and `web/public/data/` -> re-run `http_bench` (`ISSUE-17`) and `scripts/render_figure.py` (`ISSUE-15`) -> update `README.md` strictly from the newly generated JSON outputs -> verify all checks and commit.

---

## Guardrails for the Fixing Agent

1. **Never fabricate, estimate, or hand-edit numbers in `results/`:** Every number in `results/manifest.json`, `results/v2_platform_metrics.json`, `results/serving_http_bench.json`, `results/model_bundle/model_meta.json`, `results/mlflow.db`, and `results/web/*` must be produced directly by running the real pipeline/benchmark code.
2. **Keep `README.md`, `image.png`, and `web/public/data/` strictly synchronized with `results/`:** Any metric, table cell, chart panel, or claim in `README.md` must match committed JSON outputs to the reported precision, and `web/public/data/*` must remain byte-identical to `results/web/*`.
3. **Commit code before running Kaggle or local benchmarks:** Never launch `scripts/kaggle_run.sh` or `nyc_eta.serving.http_bench` from a dirty working tree; `git_sha` recorded in manifests and `model_meta.json` must resolve to the exact commit whose code produced those artifacts.
4. **Add regression tests for every bug fix:** Every bug fixed in `src/` must have a corresponding unit or integration test in `tests/` that fails before the fix and passes after.
5. **Keep Python, lint, and strict typing green:** Maintain `pytest` (0 failures), `ruff check .` (0 errors), and `mypy src` (`strict = true`, 0 errors) throughout.
6. **Track progress inline:** Check off `- [ ]` -> `- [x]` on each `ISSUE-XX` heading only after its verification step has passed.

---

## High-Severity Issues

### [ ] ISSUE-01: Implement real MLflow Model Registry logging for `drift_v2` or remove unsubstantiated MLflow Registry claims
- **Category:** README & Claims / Architecture & Integration
- **Requires Benchmark Re-run:** Choice: Yes (if wiring MLflow Model Registry into `replayer.py` & `service.py` to populate `results/mlflow.db`) OR No (if narrowing `README.md` to claim only MLflow experiment tracking and removing "model registry")
- **Locations:**
  - `README.md:3, 5, 53`
  - `src/nyc_eta/tracking.py:1–46`
  - `src/nyc_eta/streaming/replayer.py:386–498`
  - `src/nyc_eta/service.py:202–228`
  - `results/mlflow.db`
- **Problem:**
  - `README.md:5` claims drift detectors are *"wired directly to an automated LightGBM challenger trainer, MLflow model registry, and champion-challenger promotion gate"*, and `README.md:53` shows `+ MLflow Registry + Champion-Challenger Gate`.
  - In reality, `src/nyc_eta/tracking.py` only logs basic params/metrics (`start_run`, `log_params`, `log_metrics`, `log_text`) and makes **zero** MLflow Model Registry calls (`register_model`, `set_registered_model_alias`, `mlflow.lightgbm.log_model`).
  - `HistoricalStreamReplayer` (`src/nyc_eta/streaming/replayer.py`) does not even import `tracking` or `mlflow`; champion versions are plain in-memory strings (`f"champion-{promotion_count}@{m}"` at `replayer.py:456`).
  - Direct SQLite inspection of `results/mlflow.db` confirms: `registered_models: 0 rows`, `model_versions: 0 rows`, `registered_model_aliases: 0 rows`, and `runs: 54 rows` (strictly `1 model_selection + 30 monthly + 22 v1 drift + 1 served_model`, with **0** `drift_v2` challenger runs).
- **Required Fix:**
  - **Preferred (full implementation):**
    1. Extend `src/nyc_eta/tracking.py` with helper functions to register a trained LightGBM model version (`mlflow.lightgbm.log_model(..., registered_model_name="nyc_eta_lgbm")` or `MlflowClient.create_model_version`) and set the `@champion` / `@challenger` alias via `MlflowClient.set_registered_model_alias`.
    2. Wire `HistoricalStreamReplayer.run()` (via an optional `tracking_enabled: bool` or callback) to log every challenger training run (`retrain_wall_seconds`, `challenger_eval`, `champion_eval`, `promoted`, `trigger_reasons`) to MLflow, register each challenger version, and advance the `@champion` alias strictly when `decision.promote` is `True`.
    3. Re-run the full benchmark so `results/mlflow.db` contains the 15 `drift_v2` runs, registered model versions, and `@champion` alias history.
  - **Alternative (honest scope alignment):** If MLflow Model Registry is out of scope, remove `"MLflow model registry"` / `"MLflow Registry"` from `README.md:5, 53`, explicitly state that MLflow is used for SQLite experiment tracking (`results/mlflow.db`), and still wire `drift_v2` runs into `tracking.run_context` so `drift_v2` is actually tracked.
- **Verification:**
  - Add a test in `tests/test_platform_v2.py` using `tmp_path / "mlflow.db"` asserting that after a replay with a promotion, `MlflowClient` reports `>= 1` registered model, version(s), and `@champion` alias (if implementing Registry), or `>= 1` `drift_v2_challenger` run.
  - Inspect `results/mlflow.db`:
    ```bash
    python3 -c 'import sqlite3; c=sqlite3.connect("file:results/mlflow.db?mode=ro", uri=True); print({t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ["runs","registered_models","model_versions","registered_model_aliases"]})'
    ```

### [x] ISSUE-02: Add Grafana service with provisioned Prometheus datasource/dashboard or remove Grafana from `README.md`
- **Category:** README & Claims / Docker & Ops
- **Requires Benchmark Re-run:** No
- **Locations:**
  - `README.md:51`
  - `docker-compose.yml:1–26`
  - `monitoring/prometheus.yml`
- **Problem:**
  - `README.md:51` lists `FastAPI Prediction Service + Prometheus /metrics (Docker Compose + Grafana)`.
  - `docker-compose.yml` only defines `api` (`lines 2–17`) and `prometheus` (`lines 19–26`). No Grafana container, provisioning YAML, or dashboard JSON exists anywhere in the repository.
- **Required Fix:**
  - **Option A (implement):** Add a `grafana` service (`grafana/grafana:11.2.0` or similar pinned tag) to `docker-compose.yml` on port `3000`, mounted with a provisioned Prometheus datasource (`monitoring/grafana/provisioning/datasources/prometheus.yml`) and a real dashboard JSON (`monitoring/grafana/dashboards/nyc-eta.json`) querying the actual exported metrics (`nyc_eta_http_requests_total`, `nyc_eta_request_latency_seconds_bucket`, `nyc_eta_http_error_rate`, `nyc_eta_prediction_minutes_bucket`, `nyc_eta_prediction_interval_width_minutes_bucket`, `nyc_eta_model_info`).
  - **Option B (remove claim):** Update `README.md:51` to `(Docker Compose: FastAPI + Prometheus)` with no mention of Grafana.
- **Verification:**
  - If Option A: `docker compose config --quiet` succeeds, dashboard JSON parses cleanly, and every PromQL query references only metrics exported by `src/nyc_eta/service.py`.
  - If Option B: `grep -rn -i grafana README.md docker-compose.yml` returns no matches.

### [x] ISSUE-03: Reconcile `README.md` live stream-to-FastAPI claims with actual offline replay & one-shot schema audit
- **Category:** Architecture & Integration / README & Claims
- **Requires Benchmark Re-run:** Choice: No (if updating `README.md` and enforcing real schema validation in `replayer.py` without changing metrics) OR Yes (if re-architecting replay to actually stream through FastAPI)
- **Locations:**
  - `README.md:5, 45, 50–54`
  - `src/nyc_eta/streaming/replayer.py:148–183, 273–277, 293–366`
  - `src/nyc_eta/serving/http_bench.py:78–98`
- **Problem:**
  - `README.md:5` states: *"Historical trips are replayed as a live stream through a schema-enforced ingestion guard into a real FastAPI + Prometheus service, monitored by... detectors wired directly to an automated LightGBM challenger trainer..."* and `README.md:50–54` depicts a single continuous pipeline from `Historical Stream Replayer -> FastAPI Prediction Service + Prometheus /metrics -> Drift Detector -> Challenger Training`.
  - In reality:
    1. `HistoricalStreamReplayer.run()` (`replayer.py:293–366`) scores monthly pandas DataFrames in-memory (`models.predict_minutes(champion, df_m)` at line 299) and **never calls FastAPI or Prometheus**.
    2. `http_bench.py` is an independent standalone benchmark sending random synthetic zone pairs (`_build_payloads`, lines `78–98`) to the static late-2021 bundle (`results/model_bundle`).
    3. `_audit_booking_schema()` (`replayer.py:148–183, 273–277`) only validates `val_df.head(200)` plus `20` injected leaky dicts once before the loop, then **discards** the validated `TripRequestEvent` list; the 30-month deployment loop never routes events through `TripRequestEvent` or `validate_request_batch`.
- **Required Fix:**
  1. Rewrite `README.md:5, 45, 50–54` so the architecture diagram and prose honestly distinguish the two execution paths:
     - **Offline 36-month chronological replay & retraining benchmark (`HistoricalStreamReplayer`):** replays cleaned monthly TLC frames in-memory through drift detection, challenger retraining, promotion gating, and ACI; runs a booking-time schema/leakage quarantine audit (`200` valid + `20` injected leakage events).
     - **Live serving service & benchmark (`nyc_eta.service` + `nyc_eta.serving.http_bench`):** FastAPI + Prometheus `/metrics` server serving the exported champion bundle, benchmarked over real TCP HTTP.
  2. *(Optional upgrade)* Add a lightweight end-to-end integration script/command (and test) that genuinely replays a sample of historical trips through `validate_request_batch` -> live FastAPI `POST /predict` -> Prometheus `/metrics` scrape, and document it accurately if added.
- **Verification:**
  - Review `README.md:1–67` line-by-line against `src/nyc_eta/streaming/replayer.py` and `src/nyc_eta/service.py` to confirm zero overstated runtime arrows or implied live wiring that does not exist.

### [x] ISSUE-04: Reject forbidden post-trip leakage fields on `POST /predict` (`PredictRequest` lacks `extra="forbid"`)
- **Category:** Bug / Testing
- **Requires Benchmark Re-run:** No
- **Locations:**
  - `src/nyc_eta/service.py:55–58, 338–360`
  - `tests/test_service.py:179–187`
- **Problem:**
  - `PredictRequest` (`src/nyc_eta/service.py:55–58`) uses Pydantic v2's default `extra="ignore"`. Sending a request containing post-trip leakage columns such as `{"pickup_zone_id": 1, "dropoff_zone_id": 2, "pickup_datetime": "2019-07-04T08:30:00", "fare_amount": 50.0, "trip_distance": 12.3}` silently strips those fields and returns HTTP `200 OK` instead of HTTP `422 Unprocessable Entity`.
  - Meanwhile, `assert_no_leakage(list(feats.keys()))` (`service.py:359`) only checks the output keys of `features_for_zones`, which are hardcoded constants and can never fail.
  - `tests/test_service.py:179–187` (`test_no_forbidden_fields_in_request_model`) only checks `PredictRequest.model_fields` statically and never posts leaky JSON to `/predict`.
- **Required Fix:**
  1. Add `model_config = ConfigDict(extra="forbid")` to `PredictRequest` in `src/nyc_eta/service.py` (matching `TripRequestEvent` in `src/nyc_eta/streaming/schemas.py:28`).
  2. Add an HTTP integration test in `tests/test_service.py` posting payloads with `fare_amount`, `trip_distance`, and `tpep_dropoff_datetime` to `/predict` and asserting HTTP `422` (plus verifying Prometheus `nyc_eta_http_errors_total` increments).
- **Verification:**
  - `uv run pytest tests/test_service.py -q` passes with the new test asserting `422` on extra/leakage fields.

---

## Medium-Severity Issues

### [ ] ISSUE-05: Decouple ACI vs. Static Conformal comparison so it is not confounded by champion retraining
- **Category:** Methodology / README & Claims
- **Requires Benchmark Re-run:** Choice: Yes (to compute apples-to-apples conformal stats on the same model/sample) OR No (if explicitly disclosing the confound in `README.md` table & prose)
- **Locations:**
  - `README.md:26–36`
  - `src/nyc_eta/streaming/replayer.py:307–340, 473–477`
  - `src/nyc_eta/platform_v2_bench.py:76, 156–167`
  - `results/v2_platform_metrics.json:1512–1538`
- **Problem:**
  - In `replayer.py:307–312`, `static_coverage_80` and `static_mean_width_80` are computed on the **frozen 2019-06 `initial_champion`** across all `200,000` rows/month.
  - In `replayer.py:327–340`, `aci_coverage_80` and `aci_mean_width_80` are computed on the **actively retrained `drift_v2` champion** (`preds_champ`), on a `4,000`-row subsample/month (`aci_sample_cap=4000`), with residual buffer resets after each of the 12 promotions (`replayer.py:477`), and with **zero-delay immediate label arrival** after every trip (`predict_and_update` at line 330).
  - Presenting `ACI (80.00%, 11.76 min)` vs. `Static Conformal (76.40%, 12.42 min)` in `README.md:28–36` as an ACI-vs-Static comparison confounds model retraining (which drops June 2020 MAE from `4.40 min` to `3.18 min`) with conformal adaptation.
- **Required Fix:**
  1. In `HistoricalStreamReplayer.run()`, compute and log **both**:
     - `aci_on_static_model` (ACI applied directly to `preds_static` on the same `idx_sub` with no retraining, isolating the pure effect of ACI vs. Static Conformal on the frozen model), AND
     - `static_conformal_on_champ` (fixed split-conformal `q` recalibrated only at promotions vs. online ACI on `preds_champ`, both on the exact same `idx_sub`).
  2. Explicitly document the label-arrival delay assumption (trip-completion online update vs. monthly batch label arrival) in `replayer.py` docstrings and `README.md`.
  3. Update `README.md:26–36` to present an apples-to-apples table (same base model and same sample) alongside the combined `drift_v2 + ACI` result.
- **Verification:**
  - Add unit test in `tests/test_platform_v2.py` verifying that `aci_on_static_coverage_80`, `aci_on_static_width_80`, `static_coverage_80`, and `aci_coverage_80` are all populated on identical row slices and that ACI recovers coverage on the frozen model during a synthetic shift.

### [ ] ISSUE-06: Refit promoted `drift_v2` challengers on the full rolling window (fix 70/10/20 split dropping 90% of newest month)
- **Category:** Bug / Methodology
- **Requires Benchmark Re-run:** Yes (changes `drift_v2` MAE, promotions, and TCO in `results/v2_platform_metrics.json`)
- **Locations:**
  - `src/nyc_eta/streaming/replayer.py:375–409, 453–478`
  - `results/v2_platform_metrics.json:179–213, 910–939`
- **Problem:**
  - When drift triggers at month `m`, `replayer.py:380–384` chronologically splits `window_df` (3 months × `200k` = `600k` rows) into `70%` `fit_df` (`420k`), `10%` `cal_df` (`60k`), and `20%` `eval_df` (`120k`).
  - Because the split is chronological, `fit_df` contains `200k` of `m-2`, `200k` of `m-1`, and only `20k` (`10%`) of month `m`; `cal_df` + `eval_df` consume the remaining `180k` (`90%`) of month `m`.
  - When `decision.promote` is `True` (`replayer.py:453–457`), the challenger trained only on `fit_df` is promoted **without refitting** on the full 3-month window (`600k` rows). Thus, after April 2020 COVID (`2020-04`), `champion-3@2020-04` was trained on only `4.8%` COVID trips (`20k/420k`), causing May 2020 MAE to jump to `4.116 min` (`results/v2_platform_metrics.json:920`) vs. `3.192 min` for `monthly` and v1 `drift` (`results/manifest.json:2150, 2218`).
- **Required Fix:**
  1. Keep the strict chronological `fit_df` / `cal_df` / `eval_df` split for unbiased champion-vs-challenger gating.
  2. Once `decision.promote` is `True`, refit the winning challenger configuration on the full `window_df` (e.g., 90% train + 10% recent conformal calibration, or 100% `window_df` for the booster with out-of-fold/recent residuals for ACI) before deploying it as `champion` for month `m+1`, and include the refit wall time in `retrain_wall_s`.
  3. Also compute `new_champ_month_pred` / `new_champ_abs_res` for `drift_state.reset_reference` strictly from out-of-sample `eval_df` predictions (not partially in-sample `df_m` predictions at `replayer.py:461–470`) to avoid deflating `ref_daily_mae_mean`.
- **Verification:**
  - Add a test in `tests/test_platform_v2.py` verifying that a promoted challenger receives the full rolling-window training data (including the shock month) and beats a `fit_df`-only model on the post-shock month `m+1`.
  - After full 36-month re-run, verify `2020-05` MAE for `drift_v2` is comparable to `monthly` (`~3.19 min`) rather than `4.12 min`.

### [ ] ISSUE-07: Enforce clean-tree `git_sha` provenance in Kaggle/benchmark scripts so `results/` match a real commit
- **Category:** Provenance
- **Requires Benchmark Re-run:** Yes (to record the post-fix commit SHA in `results/manifest.json`, `results/analysis_plan.json`, `results/model_bundle/model_meta.json`, and `results/serving_http_bench.json`)
- **Locations:**
  - `scripts/kaggle_run.sh:37–41`
  - `scripts/build_graph_dataset.sh:25–29`
  - `results/manifest.json:3`
  - `results/analysis_plan.json:3`
  - `results/model_bundle/model_meta.json:22`
  - `results/serving_http_bench.json:7`
- **Problem:**
  - All four result artifacts record `git_sha = 4c43a1203918fd026c388eba9a47f11358aafbc8`.
  - Commit `4c43a12` predates commit `0a721a4` and did **not** contain `src/nyc_eta/streaming/replayer.py` or `src/nyc_eta/serving/http_bench.py`. The Kaggle run was triggered from an uncommitted dirty working tree before committing `0a721a4`, so checking out the recorded `git_sha` cannot reproduce `results/`.
  - `scripts/kaggle_run.sh:37–41` and `scripts/build_graph_dataset.sh:25–29` call `git rev-parse HEAD` without checking for uncommitted changes.
- **Required Fix:**
  1. Add a clean-working-tree guard in `scripts/kaggle_run.sh` and `scripts/build_graph_dataset.sh`: if `git status --porcelain -- src tests kaggle kaggle_smoke kaggle_graph pyproject.toml` is non-empty (unless `ALLOW_DIRTY=1` is explicitly set, in which case append `-dirty` to `GIT_SHA`), exit non-zero with a clear error instructing the operator to commit first.
  2. Commit all code changes cleanly before executing the final Kaggle run and local `http_bench` so `git_sha` in `results/*` resolves to the exact producing commit.
- **Verification:**
  - Verify `scripts/kaggle_run.sh` fails cleanly if a tracked file under `src/` is modified.
  - After re-run, verify `git cat-file -e "$(jq -r .git_sha results/manifest.json)^{commit}"` succeeds and that the commit tree contains `src/nyc_eta/streaming/replayer.py` and `src/nyc_eta/serving/http_bench.py`.

### [ ] ISSUE-08: Fix `ph_max_stat` wiped to `0.0` before telemetry logging on promoted months
- **Category:** Bug
- **Requires Benchmark Re-run:** Yes (to populate accurate `ph_max_stat` in `results/v2_platform_metrics.json`)
- **Locations:**
  - `src/nyc_eta/streaming/replayer.py:347–354, 471, 509`
  - `results/v2_platform_metrics.json:777, 867, 897, 987, 1017, 1077, 1137, 1317, 1437, 1467`
- **Problem:**
  - In `replayer.py:471`, when `decision.promote` is `True`, `ph.reset()` resets `ph.max_stat = 0.0` **before** line `509` writes `"ph_max_stat": float(ph.max_stat)` into `monthly_telemetry[m]`.
  - Consequently, in `results/v2_platform_metrics.json`, every single promoted month where `ph_fired: true` (10 of 13 fired months) records `"ph_max_stat": 0.0`, contradicting `"ph_fired": true`.
- **Required Fix:**
  1. Capture `ph_max_stat_month = float(ph.max_stat)` immediately after the Page-Hinkley loop at `replayer.py:354` (before any `ph.reset()` at line `471`), and write `"ph_max_stat": ph_max_stat_month` at line `509`.
  2. Add a regression test in `tests/test_platform_v2.py` asserting that whenever `monthly[m]["ph_fired"]` is `True` (including when `challenger_promoted` is `True`), `monthly[m]["ph_max_stat"] > cfg.ph_threshold`.
- **Verification:**
  - `uv run pytest tests/test_platform_v2.py -q` passes the new regression test.
  - After re-run, verify `all(r["ph_max_stat"] > 6.0 for r in v2["drift_v2"]["monthly"].values() if r["ph_fired"])`.

### [ ] ISSUE-09: Fix stale 2019 `val_mae` and mislabeled `"confidence": 0.2` in served `model_meta.json`
- **Category:** Bug / Provenance
- **Requires Benchmark Re-run:** Yes (to regenerate `results/model_bundle/model_meta.json`)
- **Locations:**
  - `src/nyc_eta/experiments.py:702–740`
  - `results/model_bundle/model_meta.json:10–21`
  - `src/nyc_eta/service.py:259–260, 322–336`
- **Problem:**
  - `_train_served_model()` (`src/nyc_eta/experiments.py:728–736`) trains the served model on `2021-10..2021-12` and evaluates a 20% holdout (`hold_df`, `hold_pred`), yet writes:
    - `"validation_months": ["2019-05", "2019-06"]` (from `config.VALIDATION_MONTHS`),
    - `"val_mae": float(best.val_mae)` (`3.66093...`, which is the **initial 2019-01..04 model's** validation MAE on `2019-05..06`, NOT the late-2021 served model's holdout MAE!), which is then exported by `GET /model-info` and Prometheus `nyc_eta_model_val_mae_minutes`,
    - `"confidence": config.CONFORMAL_ALPHA` (`0.2` instead of `1.0 - alpha = 0.8`, whereas `tests/test_service.py:98` and `scripts/make_fixture_bundle.py:138` use `"confidence": 0.8`).
- **Required Fix:**
  1. In `src/nyc_eta/experiments.py:_train_served_model`, compute `holdout_mae = float(metrics.mae(hold_df["minutes"].to_numpy(), hold_pred))` and store it as `"val_mae"` (or add `"holdout_mae"` and use it for `"val_mae"`, keeping `"initial_val_mae": float(best.val_mae)` separately if desired).
  2. Set `"validation_months"` to match the actual holdout split (`config.SERVED_TRAIN_MONTHS` with a `"holdout_split": "20% random holdout"` or chronological tail holdout note).
  3. Set `"confidence": round(1.0 - config.CONFORMAL_ALPHA, 6)` (`0.8`).
  4. Add a unit test in `tests/test_pipeline.py` verifying `_train_served_model` writes `confidence == 1 - alpha` and `val_mae` matching the served model's own holdout MAE.
- **Verification:**
  - `uv run pytest tests/test_pipeline.py tests/test_service.py -q` passes; `results/model_bundle/model_meta.json` shows `"confidence": 0.8` and the actual late-2021 holdout MAE.

### [ ] ISSUE-10: Fix disconnected Optuna `hpo_and_gate` stage (25k vs. 800k mismatch & in-sample conformal coverage)
- **Category:** Methodology / Bug
- **Requires Benchmark Re-run:** Yes (updates `hpo_and_gate` in `results/v2_platform_metrics.json`)
- **Locations:**
  - `src/nyc_eta/platform_v2_bench.py:91–115`
  - `src/nyc_eta/training/sweep_and_gate.py:243–284`
  - `results/v2_platform_metrics.json:1540–1588`
- **Problem:**
  - `platform_v2_bench.py:92–114` trains Optuna HPO on a `25,000`-row subsample of `train_df` (out of `800,000` rows) and evaluates on a `12,500`-row subsample of `val_df`, then passes the resulting MAE (`3.9394`) into `evaluate_champion_vs_challenger` against `best.val_mae` (`3.6609`), which was trained on **all `800,000` rows** and scored on all `400,000` validation rows. This guarantees failure (`3.9394 vs 3.6609`) and is not a valid champion-challenger comparison.
  - Inside `run_hpo_sweep` (`sweep_and_gate.py:263–269`), `interval = fit_conformal(y_val_minutes, val_pred_min, alpha=0.20)` is fit on `y_val_minutes` and immediately evaluated on the exact same `y_val_minutes`, yielding artificially tautological in-sample coverage (`val_coverage_80: 0.80008`).
  - Furthermore, `hpo_and_gate` is never used by `replayer.py` and omits `champion_rmse`/`challenger_rmse` and `champion_p90_error`/`challenger_p90_error` (all `null` in `results/v2_platform_metrics.json:1581–1584`).
- **Required Fix:**
  1. Split `X_val` into disjoint calibration (`cal`) and evaluation (`eval`) slices inside `run_hpo_sweep` (or accept explicit `X_cal, y_cal`) so `fit_conformal` is fit strictly on `cal` and `evaluate_predictions` runs strictly on `eval`.
  2. In `platform_v2_bench.py:109–114`, evaluate the champion `best` on the **exact same `eval` slice** (computing MAE, RMSE, and p90 error for both champion and challenger) and either refit the winning HPO params on full `train_df` before gating OR compare against a champion trained on the same subsample budget.
  3. Pass `champion_rmse`, `challenger_rmse`, `champion_p90_error`, and `challenger_p90_error` to `evaluate_champion_vs_challenger` so those fields are not `null`.
- **Verification:**
  - Add a test in `tests/test_platform_v2.py` verifying `run_hpo_sweep` uses disjoint calibration vs. evaluation slices and that `v2_platform_metrics.json["hpo_and_gate"]["gate_verdict"]` has non-null RMSE and p90 metrics.

### [ ] ISSUE-11: Include categorical features in covariate drift detection (PSI currently `0/30` alarms) and audit detector calibration
- **Category:** Methodology / Bug
- **Requires Benchmark Re-run:** Yes (updates `drift_v2` telemetry in `results/v2_platform_metrics.json`)
- **Locations:**
  - `src/nyc_eta/streaming/replayer.py:221, 226, 355–362`
  - `src/nyc_eta/monitoring/drift_v2.py:34–54, 313–348`
  - `results/v2_platform_metrics.json`
- **Problem:**
  - Across all 30 deployment months in `results/v2_platform_metrics.json`, `covariate_alarm` fires **`0 / 30` times** (even during April 2020 COVID, `max_feature_psi = 0.096` vs. threshold `0.20`), and `aci_alarm` fires **`0 / 30` times** (because ACI keeps coverage within `0.7985–0.8020`).
  - Root cause for PSI: `replayer.py:221, 226, 355` passes only `config.NUMERIC_FEATURES` to `DriftReferenceState`, omitting all 4 categorical features (`pu_zone`, `do_zone`, `pu_borough`, `do_borough`) where NYC geographic mix shifted sharply during COVID (e.g., airport and Midtown collapse).
- **Required Fix:**
  1. Add a `categorical_psi(ref, cur)` helper in `src/nyc_eta/monitoring/drift_v2.py` computing discrete PSI over zone/borough category frequencies, and include categorical features in `DriftReferenceState.evaluate_window()` (recording `max_numeric_psi`, `max_categorical_psi`, and `max_feature_psi`).
  2. Calibrate `psi_threshold` from validation months (with a sensible floor, e.g., `max(0.10, 1.5 * val_max_psi)`) just like `vol_log_threshold` in `DriftReferenceState.from_validation`.
  3. Add unit tests in `tests/test_platform_v2.py` proving categorical zone/borough shift triggers `covariate_alarm`.
- **Verification:**
  - `uv run pytest tests/test_platform_v2.py -q` passes with the new categorical PSI test; inspect April 2020 `max_feature_psi` after re-run.

### [ ] ISSUE-12: Unify valid zone ID contract (`1..263` vs. `1..265`) across `GET /zones`, `POST /predict`, and streaming schemas
- **Category:** Bug / Architecture & Integration
- **Requires Benchmark Re-run:** No
- **Locations:**
  - `src/nyc_eta/service.py:56–57, 294–302, 316–320, 335, 341–344`
  - `src/nyc_eta/streaming/schemas.py:31–32, 50–51`
  - `src/nyc_eta/streaming/replayer.py:163–164`
  - `src/nyc_eta/config.py:39–40, 75`
- **Problem:**
  - `config.py:39–40, 75` explicitly defines `VALID_ZONE_MIN = 1`, `VALID_ZONE_MAX = 263` (`# 264/265 are "unknown"/external and are dropped`), and `N_ZONES = 263`.
  - Yet `GET /zones` (`service.py:316–320`) returns **265** zones including `264` (`"Unknown"`, `lat: null, lon: null`) and `265` (`"Outside of NYC"`, `lat: null, lon: null`), and `/health` + `/model-info` report `n_zones: 265`. Any API client picking a zone returned by `GET /zones` and posting `264` or `265` to `POST /predict` receives HTTP `422`.
  - Meanwhile, `TripRequestEvent` and `TripCompletedEvent` (`schemas.py:31–32, 50–51`) allow `le=265`, and `replayer.py:163–164` clamps to `min(265, pu)`, contradicting `config.VALID_ZONE_MAX = 263`.
- **Required Fix:**
  1. Filter `GET /zones` (and `n_zones` in `/health` and `/model-info`) to valid modeled zones `config.VALID_ZONE_MIN <= loc_id <= config.VALID_ZONE_MAX` (i.e., `1..263`, non-NaN coordinates).
  2. Update `TripRequestEvent` and `TripCompletedEvent` (`schemas.py:31–32, 50–51`) to use `ge=config.VALID_ZONE_MIN, le=config.VALID_ZONE_MAX` (`1..263`), and update `replayer.py:163–164` to clamp to `config.VALID_ZONE_MAX`.
  3. Add tests in `tests/test_service.py` and `tests/test_platform_v2.py` verifying every zone returned by `GET /zones` is accepted by `POST /predict` and that zones `264`/`265` are rejected by `TripRequestEvent`.
- **Verification:**
  - `uv run pytest tests/test_service.py tests/test_platform_v2.py -q` passes; `GET /zones` against `results/model_bundle` returns `263` zones with finite `lat`/`lon`.

### [x] ISSUE-13: Remove hardcoded `end="2023-12-31"` holiday calendar cutoff that breaks `is_holiday` for live 2024+ predictions
- **Category:** Bug
- **Requires Benchmark Re-run:** No (study period is `2019–2021`, so historical metrics are unaffected; fixes live serving)
- **Locations:**
  - `src/nyc_eta/features.py:31–32, 52, 105, 152`
  - `web/src/main.ts:124`
- **Problem:**
  - `holiday_dates()` (`src/nyc_eta/features.py:31–32`) hardcodes `HOLIDAY_CALENDAR.holidays(start="2018-01-01", end="2023-12-31")`.
  - The live FastAPI service and web UI (`web/src/main.ts:124` sends `new Date().toISOString()`) serve predictions in 2024–2026+, causing `is_holiday` (`features.py:105`) to silently evaluate to `0` on every US federal holiday after 2023 (e.g., `2026-07-04`, `2026-12-25`).
- **Required Fix:**
  1. Replace the static `2018..2023` set with a year-cached lookup (e.g., `@functools.lru_cache` on `_holidays_for_year(year: int) -> frozenset[pd.Timestamp]` calling `HOLIDAY_CALENDAR.holidays(start=f"{year}-01-01", end=f"{year}-12-31")`), used by both `features_for_zones()` and `build_frame()`.
  2. Add a regression test in `tests/test_pipeline.py` checking `features_for_zones(..., pd.Timestamp("2026-07-04"))["is_holiday"] == 1` and `features_for_zones(..., pd.Timestamp("2030-01-01"))["is_holiday"] == 1`.
- **Verification:**
  - `uv run pytest tests/test_pipeline.py -q` passes with the new multi-year holiday test.

### [ ] ISSUE-14: Either consume `ZoneCongestionAggregator` and streaming event schemas or remove dead write-only code
- **Category:** Dead Code & Hygiene / Architecture & Integration
- **Requires Benchmark Re-run:** No (if pruning or emitting telemetry only); Yes (if adding congestion features to the LightGBM feature contract)
- **Locations:**
  - `src/nyc_eta/streaming/feature_updater.py:9–42`
  - `src/nyc_eta/streaming/replayer.py:271, 336–337`
  - `src/nyc_eta/streaming/schemas.py:46–79`
  - `src/nyc_eta/streaming/__init__.py:1–25`
- **Problem:**
  - `HistoricalStreamReplayer` instantiates `congestion = ZoneCongestionAggregator()` (`replayer.py:271`) and calls `record_pickup` / `record_completed_eta` on every sampled trip (`lines 336–337`), but **never calls `snapshot_features()`**—it burns CPU updating write-only state that affects nothing.
  - `TripCompletedEvent`, `PredictionEvent`, and `DriftAlertEvent` (`src/nyc_eta/streaming/schemas.py:46–79`) are defined and exported in `__init__.py` but never instantiated anywhere in `src/` or `tests/`.
- **Required Fix:**
  - **Option A (use cleanly):** Emit structured `DriftAlertEvent` records in `replayer.py` when drift triggers (and test them), and either log periodic congestion summaries from `congestion.snapshot_features(...)` into monthly telemetry or remove `ZoneCongestionAggregator` from the hot loop if congestion features are not part of the frozen 12-feature contract. Remove any schema classes that have no real producer/consumer.
  - **Option B (prune):** Remove unused `TripCompletedEvent`, `PredictionEvent`, `DriftAlertEvent`, and write-only `ZoneCongestionAggregator` calls from `replayer.py` (updating `streaming/__init__.py` and `tests/test_platform_v2.py` accordingly).
- **Verification:**
  - `uv run pytest -q && uv run ruff check . && uv run mypy src` pass, and every exported symbol in `src/nyc_eta/streaming/` has a real non-dead caller and test.

---

## Low-Severity & Polish Issues

### [ ] ISSUE-15: Plot `drift_v2` in `image.png` panels (a) & (b) and record measured retrain compute time for `monthly` & v1 `drift`
- **Category:** README & Claims / Methodology
- **Requires Benchmark Re-run:** Partial — plotting `drift_v2` in panel (a) works immediately from `results/v2_platform_metrics.json`; adding `drift_v2` to panel (b) bootstrap and recording `retrain_wall_seconds` for `monthly`/`drift` requires a full re-run
- **Locations:**
  - `scripts/render_figure.py:612–673`
  - `src/nyc_eta/experiments.py:489–499`
  - `src/nyc_eta/policies.py:94–122`
  - `src/nyc_eta/platform_v2_bench.py:117–131`
  - `results/v2_platform_metrics.json:1589–1633`
  - `README.md:15–20`
- **Problem:**
  - `scripts/render_figure.py:613–619` plots `static`, `monthly`, v1 `drift`, and `zone-pair baseline` in panel (a) *Monthly MAE by retraining policy*, completely omitting `drift_v2` (the platform's headline policy!). Panel (b) *Paired policy bootstrap* also omits `drift_v2`.
  - `tco_ledger` (`results/v2_platform_metrics.json:1610, 1621`) records `"retrain_wall_seconds": 0.0` for `monthly` (`30` retrains) and v1 `drift` (`22` retrains), forcing `README.md:18–19` to show `—`, even though `manifest.json:19` spent `2756.57 s` training them.
- **Required Fix:**
  1. In `scripts/render_figure.py`, plot `drift_v2` monthly MAE (from `v2["drift_v2"]["monthly"]`) in panel (a) with its retrain/promotion markers.
  2. In `src/nyc_eta/policies.py`, measure `retrain_wall_seconds` around `fit_fn(train_df)` inside `PolicyResult` and pass it into `compute_policy_tco` (`platform_v2_bench.py:120–122`).
  3. In `src/nyc_eta/experiments.py`, run `paired_day_cluster_bootstrap` *after* `run_v2_platform_stage` (or include `replay.monthly_ae` as `"drift_v2"`) so panel (b) can also display `drift_v2 - static` and `drift_v2 - monthly`.
  4. Re-render `image.png` with `uv run --with matplotlib python scripts/render_figure.py` (which enforces all overlap/bounds checks).
- **Verification:**
  - `uv run --with matplotlib python scripts/render_figure.py` exits `0` with zero check failures; inspect `image.png` to confirm `drift_v2` is visible and legible.

### [ ] ISSUE-16: Document the `web/` app in `README.md` and include `drift_v2` in web drift data
- **Category:** README & Claims / Architecture & Integration
- **Requires Benchmark Re-run:** No (for `README.md` & frontend chart support); Yes (if regenerating `results/web/drift.json` from `experiments.py`)
- **Locations:**
  - `README.md:57–67`
  - `web/index.html:43–55`
  - `web/src/main.ts:148–153`
  - `web/src/driftchart.ts:46–51`
  - `src/nyc_eta/experiments.py:859–901`
  - `.github/workflows/pages.yml`
- **Problem:**
  - The repository contains a full TypeScript/Vite/MapLibre/Deck.gl interactive web app in `web/` (with unit tests, Playwright e2e test, and GitHub Pages deployment), and `web/src/main.ts:150–151` tells users `"Live predictions need the API: run the Docker image or uvicorn; see README."`, yet `README.md` never mentions `web/`, how to build/run it, or how root `Dockerfile` serves it.
  - `web/src/driftchart.ts:46–51` and `results/web/drift.json` only plot v1 policies (`static`, `monthly`, `drift`) and omit `drift_v2`.
- **Required Fix:**
  1. Add a concise **Interactive Web Map & Drift Explorer (`web/`)** section to `README.md` with build/test/dev commands (`cd web && npm ci && npm run build`, `npm test`, `docker build -t nyc-eta-service .`).
  2. Update `experiments.py:_export_web_data` (or run web export after `v2_platform`) and `web/src/driftchart.ts` + `web/index.html` to include `drift_v2` when present in `drift.json`.
  3. Keep `web/public/data/*` byte-identical to `results/web/*`.
- **Verification:**
  - Run `cd web && npm ci && npm run typecheck && npm test && npm run build` (all passing); confirm `diff -rq results/web web/public/data` shows zero differences.

### [ ] ISSUE-17: Align `http_bench` CLI defaults with `README.md` / `results/serving_http_bench.json` and eliminate the unexplained HTTP error
- **Category:** Bug / Provenance
- **Requires Benchmark Re-run:** Local-only (`http_bench`, ~2–5 s)
- **Locations:**
  - `README.md:40–42, 64`
  - `src/nyc_eta/serving/http_bench.py:246–248, 327–329`
  - `src/nyc_eta/cli.py:58–60`
  - `results/serving_http_bench.json:12–17, 46–49`
- **Problem:**
  - `README.md:64` runs `uv run python -m nyc_eta.serving.http_bench --bundle results/model_bundle --out results/serving_http_bench.json` without `--n-requests` or `--concurrency`. The code defaults are `n_requests=300, concurrency=10` (`http_bench.py:327–329`, `cli.py:58–60`), whereas `results/serving_http_bench.json:12–17` was generated with `n_requests=600, concurrency=8`.
  - `results/serving_http_bench.json:48–49` records `"total_http_requests": 624.0` and `"total_http_errors": 1.0` even though `620` `/predict` + `3` (`/health`, `/ready`, `/zones`) = `623` requests and `predict_http_errors == 0.0` (leaving `1` unexplained non-`/predict` HTTP error).
- **Required Fix:**
  1. Either update the CLI defaults in `http_bench.py:246–248, 327–329` and `cli.py:58–60` to `n_requests=600, concurrency=8`, OR explicitly pass `--n-requests 600 --concurrency 8` in `README.md:64`.
  2. Investigate and eliminate any startup/probe HTTP 4xx/5xx during `_wait_until_ready` or static mount handling; re-run `http_bench` cleanly so `total_http_errors == 0.0` and update `README.md:40–44` with the freshly measured numbers.
- **Verification:**
  - Run `uv run python -m nyc_eta.serving.http_bench --bundle results/model_bundle --out results/serving_http_bench.json` and assert `errors.count == 0` AND `prometheus_scrape.total_http_errors == 0.0` AND `prometheus_scrape.predict_requests_200 == n_requests + warmup_requests`.

### [ ] ISSUE-18: Harmonize `Dockerfile` and `docker/Dockerfile.api` Python versions and document build modes
- **Category:** Docker & Ops
- **Requires Benchmark Re-run:** No
- **Locations:**
  - `Dockerfile:6, 30`
  - `docker/Dockerfile.api:1`
  - `docker-compose.yml:1–18`
  - `.github/workflows/ci.yml:80, 95`
- **Problem:**
  - Root `Dockerfile:6` uses `FROM python:3.13-slim` and requires pre-built `web/dist` (`COPY web/dist ./web/dist` at line `30`, which fails if a user runs `docker build .` without first building `web/`), whereas `docker/Dockerfile.api:1` (used by `docker-compose.yml`) uses `FROM python:3.12-slim` and omits `web/dist`.
- **Required Fix:**
  1. Align both Dockerfiles to the same Python base image (e.g., `python:3.13-slim`, matching `.github/workflows/ci.yml:80`) or convert root `Dockerfile` to a multi-stage build with a `node:24-slim` stage that builds `web/dist` automatically so `docker build .` works out of the box.
  2. Document both `docker compose up --build` (API + Prometheus) and `docker build -t nyc-eta-service .` (API + web UI) in `README.md`.
- **Verification:**
  - Both `docker build -f Dockerfile .` and `docker compose build` succeed cleanly from a fresh checkout without manual pre-steps.

### [x] ISSUE-19: Fix `PROMETHEUS_MULTIPROC_DIR` vs. in-process `error_rate` gauge inconsistency in `ServiceMetrics`
- **Category:** Bug / Docker & Ops
- **Requires Benchmark Re-run:** No
- **Locations:**
  - `src/nyc_eta/service.py:127–132, 154–172, 180–191`
  - `Dockerfile:37`
  - `docker/Dockerfile.api:18`
  - `docker-compose.yml:10`
- **Problem:**
  - Both Dockerfiles and `docker-compose.yml` set `PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus_multiproc` even though `uvicorn` is launched single-worker.
  - Worse, `ServiceMetrics` computes `self.error_rate` (`Gauge` with default `multiprocess_mode="all"`) using in-process dicts `self._endpoint_totals` and `self._endpoint_errors` (`service.py:154–172`). If `uvicorn --workers N` is ever enabled, each worker computes a separate per-process ratio and emits colliding `pid`-labeled gauges instead of an aggregate rate (in Prometheus, error rate is normally derived via PromQL `rate(nyc_eta_http_errors_total[5m]) / rate(nyc_eta_http_requests_total[5m])`, or `Gauge(..., multiprocess_mode="liveall")`).
- **Required Fix:**
  - Explicitly set `multiprocess_mode="liveall"` on `Gauge` metrics (`error_rate`, `model_info`, `model_val_mae`) in `src/nyc_eta/service.py` (or document single-worker deployment and remove unused `PROMETHEUS_MULTIPROC_DIR` from Docker configs if multi-worker mode is not supported), and add a test verifying `/metrics` renders cleanly when `PROMETHEUS_MULTIPROC_DIR` is set to a `tmp_path` directory.
- **Verification:**
  - `uv run pytest tests/test_service.py -q` passes with a new test exercising `PROMETHEUS_MULTIPROC_DIR` set in the environment.

### [x] ISSUE-20: Sync `nyc_eta.__version__` (`0.1.0`) with `pyproject.toml` (`0.2.0`)
- **Category:** Dead Code & Hygiene
- **Requires Benchmark Re-run:** No
- **Locations:**
  - `src/nyc_eta/__init__.py:3`
  - `pyproject.toml:3`
  - `src/nyc_eta/service.py:269`
- **Problem:**
  - `src/nyc_eta/__init__.py:3` hardcodes `__version__ = "0.1.0"`, whereas `pyproject.toml:3` and `src/nyc_eta/service.py:269` declare `"0.2.0"`.
- **Required Fix:**
  - Update `src/nyc_eta/__init__.py` to `"0.2.0"` (or derive it via `importlib.metadata.version("ml-retraining-platform")` with fallback `"0.2.0"`) and reference `nyc_eta.__version__` in `service.py:269`.
- **Verification:**
  - `uv run python -c "import nyc_eta; assert nyc_eta.__version__ == '0.2.0'"` exits `0`.

### [ ] ISSUE-21: Fix multi-part taxi zone geometries serialized as single GeoJSON `Polygon` instead of `MultiPolygon`
- **Category:** Bug
- **Requires Benchmark Re-run:** No (only updates `zones.geojson` on next full export)
- **Locations:**
  - `src/nyc_eta/zones.py:168–176`
  - `src/nyc_eta/experiments.py:780–813`
- **Problem:**
  - `src/nyc_eta/zones.py:168–176` emits every shapefile record as `"type": "Polygon"` with `"coordinates": [[[x,y] for x,y in ring] for ring in rings[:1]] + [[[x,y] for x,y in ring] for ring in rings[1:]]` (which is also algebraically redundant for `rings`).
  - For multi-island NYC taxi zones (e.g., Liberty/Ellis Island, Queens/Staten Island islands), separate exterior parts are incorrectly encoded as interior holes of a single `Polygon`, violating RFC 7946 GeoJSON and leaving `experiments.py:811–812`'s `MultiPolygon` branch unreachable for shapefile outputs.
- **Required Fix:**
  - Use ring orientation (signed shoelace area: clockwise = exterior ring in ESRI shapefiles, counter-clockwise = hole) or `shapely` polygonization in `src/nyc_eta/zones.py` to emit `"Polygon"` for single-exterior shapes and `"MultiPolygon"` for multi-exterior shapes. Update `web/src/data.ts:6–9` (`ZoneFeature.geometry`) to allow `"Polygon" | "MultiPolygon"`.
- **Verification:**
  - Add a unit test in `tests/test_pipeline.py` with a 2-part non-overlapping shapefile zone verifying `build_zone_table` emits `"type": "MultiPolygon"` and passes `_simplify_zones_geojson`.

### [x] ISSUE-22: Remove conflicting `mlflow==3.18.0` downgrade in `kaggle/run_kaggle.py`
- **Category:** Docker & Ops / Dead Code & Hygiene
- **Requires Benchmark Re-run:** No
- **Locations:**
  - `kaggle/run_kaggle.py:32–37`
  - `pyproject.toml:25`
  - `artifacts/kaggle/v4/nyc-taxi-eta-benchmark.log:31, 207, 383–395`
- **Problem:**
  - `pyproject.toml:25` specifies `"mlflow>=2.16"` (which installs `mlflow==3.18.1` during `pip install -e .`), and then `kaggle/run_kaggle.py:35` installs `KERNEL_DEPS = [..., "mlflow==3.18.0", ...]`, forcing pip to uninstall `mlflow 3.18.1`, `mlflow-skinny 3.18.1`, and `mlflow-tracing 3.18.1` and reinstall `3.18.0` on every Kaggle run (`nyc-taxi-eta-benchmark.log:383–395`).
- **Required Fix:**
  - Remove `"mlflow==3.18.0"` from `KERNEL_DEPS` in `kaggle/run_kaggle.py:35` (since `mlflow` is already a core dependency in `pyproject.toml:25`), or pin the exact same version in `pyproject.toml` and `uv.lock`.
- **Verification:**
  - Confirm `kaggle/run_kaggle.py` does not duplicate/downgrade packages already declared in `pyproject.toml`.

### [ ] ISSUE-23: Parameterize hardcoded personal Kaggle username (`sreeharshak101`)
- **Category:** Dead Code & Hygiene / Provenance
- **Requires Benchmark Re-run:** No
- **Locations:**
  - `src/nyc_eta/config.py:123`
  - `kaggle/run_kaggle.py:39`
  - `kaggle/kernel-metadata.json:2, 11–12`
  - `kaggle_smoke/kernel-metadata.json:2, 11–12`
  - `kaggle_graph/kernel-metadata.json:2, 11–12`
  - `scripts/build_graph_dataset.sh:17`
- **Problem:**
  - Personal Kaggle namespace `sreeharshak101/...` is hardcoded in Python config (`config.py:123`, `kaggle/run_kaggle.py:39`) and shell script (`scripts/build_graph_dataset.sh:17`), making it harder for external contributors/reviewers to fork and reproduce the Kaggle pipeline under their own Kaggle account.
- **Required Fix:**
  - Read `NYC_ETA_OSM_GRAPH_DATASET` from `os.environ` with a default fallback in `config.py:123` and `kaggle/run_kaggle.py:39`, and read `KAGGLE_OSM_DATASET_ID` from env in `scripts/build_graph_dataset.sh:17`. Document how to override the Kaggle namespace in `README.md` or script comments.
- **Verification:**
  - `NYC_ETA_OSM_GRAPH_DATASET=myuser/my-graph uv run python -c "import nyc_eta.config as c; assert c.OSM_GRAPH_DATASET_ID == 'myuser/my-graph'"` passes.

### [ ] ISSUE-24: Eliminate `18,555` pytest `DeprecationWarning`s
- **Category:** Testing
- **Requires Benchmark Re-run:** No
- **Locations:**
  - `tests/conftest.py:46, 51, 73, 75`
  - `tests/test_pipeline.py:145, 152`
  - `tests/test_platform_v2.py:56, 132`
  - `scripts/make_fixture_bundle.py:81, 91`
  - `pyproject.toml:24, 47–49`
- **Problem:**
  - Running `pytest` emits **18,555 warnings**, almost all `DeprecationWarning: The 'generic' unit for NumPy timedelta is deprecated` from adding `pd.Timestamp + pd.Timedelta(...)` in tight list comprehensions across test helpers, plus `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead`.
- **Required Fix:**
  1. Replace elementwise `pd.Timestamp + pd.Timedelta(...)` loops in `tests/conftest.py`, `tests/test_pipeline.py`, `tests/test_platform_v2.py`, and `scripts/make_fixture_bundle.py` with vectorized `pd.to_datetime(base) + pd.to_timedelta(..., unit="m")` / `unit="D"` (also faster!).
  2. Filter the upstream Starlette/httpx transition warning (or upgrade dev test client if compatible with `fastapi==0.163.0`) in `pyproject.toml` `[tool.pytest.ini_options] filterwarnings` only for third-party Starlette internals—never silence project warnings.
- **Verification:**
  - `uv run pytest -q` reports `0` warnings from `tests/` and `src/`.

### [ ] ISSUE-25: Remove dead code, unused parameters/fields, stale `.gitignore` rule, and leftover `.pyc` files
- **Category:** Dead Code & Hygiene
- **Requires Benchmark Re-run:** No
- **Locations:**
  - `src/nyc_eta/service.py:65, 378` (`PredictResponse.route` always hardcoded `None`)
  - `src/nyc_eta/models.py:18, 227–229` (unused `LOG_EPS = 1e-6`; unused `best_iteration` param in `load_booster`)
  - `src/nyc_eta/config.py:107` (unused `LABEL = "log1p_minutes"`)
  - `src/nyc_eta/tracking.py:43–46` (unused `log_training_frame`)
  - `src/nyc_eta/policies.py:34, 48–52` (unused `MonthData.alarm_fired_prev` and `_window_months`)
  - `src/nyc_eta/metrics.py:30–40` (unused `point_metrics`)
  - `src/nyc_eta/data.py:66–68, 128` (`month_seed` defined but duplicated inline in `sample_trips`)
  - `scripts/make_fixture_bundle.py:119–122` & `tests/test_service.py:75–82` (writes useless `_tmp.npz` via `save_distance_table({}, ...)` then overwrites and unlinks it)
  - `.gitignore:32` (stale `!src/nyc_eta/service/fixtures/` path; `service.py` is a module, not a package)
  - Local untracked stale bytecode: `src/nyc_eta/serving/__pycache__/canary.cpython-313.pyc`, `src/nyc_eta/streaming/__pycache__/kafka_io.cpython-313.pyc`
- **Required Fix:**
  1. Remove unused symbols (`LOG_EPS`, `config.LABEL`, `log_training_frame`, `MonthData.alarm_fired_prev`, `_window_months`, `point_metrics`) or wire them if genuinely needed (e.g., call `month_seed(month)` inside `sample_trips` when `seed_base is None`).
  2. Remove unused `best_iteration` parameter from `load_booster` (updating callers in `service.py:212–215`) and remove the dead `_tmp.npz` calls in `scripts/make_fixture_bundle.py:119–122` and `tests/test_service.py:75–82` (use `save_distance_table` directly with the real distance dict).
  3. Either remove `route: dict[str, Any] | None = None` from `PredictResponse` (updating `tests/test_service.py:150`) or document it as reserved.
  4. Remove the stale `!src/nyc_eta/service/fixtures/` line from `.gitignore:32`, and clean stale `__pycache__/*.pyc` files locally.
- **Verification:**
  - `uv run pytest -q && uv run ruff check . && uv run mypy src` all pass cleanly.

### [x] ISSUE-26: Fix minor `README.md` threshold inequality typo (`>= 0.40` vs. `> 0.40`)
- **Category:** README & Claims
- **Requires Benchmark Re-run:** No
- **Locations:**
  - `README.md:23`
  - `src/nyc_eta/monitoring/drift_v2.py:332`
- **Problem:**
  - `README.md:23` writes `|log(V_t / V_ref)| >= 0.40`, whereas `src/nyc_eta/monitoring/drift_v2.py:332` implements a strict inequality `vol_alarm = vol_shock > self.vol_log_threshold`.
- **Required Fix:**
  - Change `>= 0.40` to `> 0.40` in `README.md:23` (or align `drift_v2.py:332` if `>=` is preferred).
- **Verification:**
  - `README.md:23` matches `src/nyc_eta/monitoring/drift_v2.py:332`.

---

## Final Sign-Off Checklist

Run and verify every item below before marking remediation complete:

- [ ] **Python unit & integration tests:** `uv run pytest -q` → all tests pass, `0` failures, `0` project warnings.
- [x] **Linter:** `uv run ruff check .` → `All checks passed!`
- [x] **Strict type checking:** `uv run mypy src` → `Success: no issues found`
- [x] **Web checks (if `web/` touched):** `cd web && npm ci && npm run typecheck && npm test && npm run build` → all pass; `diff -rq results/web web/public/data` shows no diff.
- [ ] **Live HTTP & Prometheus benchmark:** `uv run python -m nyc_eta.serving.http_bench --bundle results/model_bundle --out results/serving_http_bench.json` → `errors.count == 0` AND `prometheus_scrape.total_http_errors == 0.0`.
- [ ] **Figure regeneration & visual checks:** `uv run --with matplotlib python scripts/render_figure.py` → exits `0` with zero overlap/clipping check failures.
- [ ] **Docker & Compose validation:** `docker compose config --quiet` and `docker compose build` succeed; root `Dockerfile` builds and passes `/health`, `/ready`, `/zones`, `/model-info`, `/metrics`, and `/predict` smoke checks.
- [ ] **Artifact & provenance integrity:**
  - [ ] Every number in `README.md` matches `results/manifest.json`, `results/v2_platform_metrics.json`, and `results/serving_http_bench.json`.
  - [ ] `git_sha` in `results/manifest.json`, `results/analysis_plan.json`, `results/model_bundle/model_meta.json`, and `results/serving_http_bench.json` resolves to a real committed `HEAD`/ancestor whose code matches the run.
  - [ ] `results/manifest.json` has `"ordering_ok": true`.
  - [ ] `results/v2_platform_metrics.json` has non-zero `ph_max_stat` for every `ph_fired: true` month.
  - [ ] `results/mlflow.db` reflects whatever MLflow claims remain in `README.md`.
- [ ] **Clean git status:** `git status` shows only intended tracked changes, with no secrets, leftover temp files, or uncommitted artifacts.
