"""Real-data v2 MLOps platform benchmark stage for the NYC Taxi ETA service.

Runs over the exact historical train/val/deploy TLC feature frames inside
``run_experiment`` to evaluate:
1. Kafka/Redpanda booking-time schema guard & post-trip DLQ quarantine.
2. Feast offline/online point-in-time feature parity (< 1e-6 skew).
3. Upgraded v2 drift: two-sided log-volume shock (catching COVID's 97%
   collapse), reference-window reset after retrain, and delayed-label
   Page-Hinkley / ADWIN concept drift across all deployment months.
4. Adaptive Conformal Inference (Gibbs & Candes 2021) vs static split
   conformal coverage through the 2020 COVID distribution shift.
5. Optuna TPE HPO sweep + Champion-vs-Challenger promotion gate.
6. Prometheus Canary Controller (10->25->50->100%) + chaos SLO rollback.
7. Full deployment-horizon Cloud TCO accounting across policies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nyc_eta import config, models
from nyc_eta.feature_store import UnifiedFeatureStore, verify_training_serving_parity
from nyc_eta.monitoring import (
    ADWINResidualDetector,
    DriftReferenceState,
    PageHinkleyDetector,
    compute_policy_tco,
)
from nyc_eta.policies import PolicyResult
from nyc_eta.serving import (
    CanaryController,
    CanaryMetricsSnapshot,
    PlatformMetricsExporter,
    route_traffic,
)
from nyc_eta.streaming import (
    TOPIC_DLQ,
    TOPIC_RAW,
    InMemoryKafkaBus,
    ingest_raw_trip_batch,
)
from nyc_eta.training import (
    AdaptiveConformalPredictor,
    evaluate_champion_vs_challenger,
    run_hpo_sweep,
)


def run_v2_platform_stage(
    *,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    val_pred_min: np.ndarray,
    ref_monthly_mean: float,
    feats: dict[str, pd.DataFrame],
    deploy_months: list[str],
    best: models.TrainedModel,
    clean_counts: dict[str, dict[str, int]],
    monthly_records: dict[str, dict[str, Any]],
    pol_results: dict[str, PolicyResult],
    out_dir: Path,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run all v2 production platform evaluations on real TLC frames."""
    # 1. Kafka/Redpanda ingestion + post-trip leakage DLQ quarantine.
    bus = InMemoryKafkaBus()
    sample_val = val_df.head(min(200, len(val_df)))
    raw_events: list[dict[str, Any]] = []
    for i, row in enumerate(sample_val.itertuples(index=False)):
        pu = int(getattr(row, "pu_zone", 1))
        do = int(getattr(row, "do_zone", 1))
        ts = pd.Timestamp(getattr(row, "pickup", "2019-05-01T08:00:00Z"))
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        raw_events.append(
            {
                "trip_id": f"tlc-{i}",
                "pickup_zone": max(1, min(265, pu)),
                "dropoff_zone": max(1, min(265, do)),
                "pickup_datetime": ts.to_pydatetime(),
            }
        )
    # Inject 20 post-trip leakage payloads to verify 100% DLQ quarantine.
    leaked_fields = ("fare_amount", "tpep_dropoff_datetime", "total_amount", "trip_distance")
    for j in range(20):
        base_ev = dict(raw_events[j % max(len(raw_events), 1)])
        base_ev["trip_id"] = f"leak-{j}"
        base_ev[leaked_fields[j % len(leaked_fields)]] = 42.0
        raw_events.append(base_ev)
    valid_evs, dlq_n = ingest_raw_trip_batch(raw_events, bus)
    streaming_audit = {
        "valid_ingested": len(valid_evs),
        "dlq_quarantined": dlq_n,
        "topic_raw_depth": bus.topic_depth(TOPIC_RAW),
        "topic_dlq_depth": bus.topic_depth(TOPIC_DLQ),
        "leakage_quarantine_rate": float(dlq_n / 20.0),
    }

    # 2. Feast offline/online point-in-time feature parity (< 1e-6).
    store = UnifiedFeatureStore(use_fakeredis=True)
    val_zones = val_df["pu_zone"].astype(int).value_counts().head(50)
    t_past = pd.Timestamp("2019-06-01T10:00:00Z")
    t_as_of = pd.Timestamp("2019-06-01T11:00:00Z")
    t_future = pd.Timestamp("2019-06-01T12:00:00Z")
    zone_means = val_df.groupby(val_df["pu_zone"].astype(int))["minutes"].mean().to_dict()
    off_rows: list[dict[str, Any]] = []
    for z, cnt in val_zones.items():
        z_int = int(z)
        c_f = float(cnt)
        m_eta = float(zone_means.get(z_int, 15.0))
        off_rows.append(
            {
                "pickup_zone": z_int,
                "event_timestamp": t_past,
                "zone_pickups_15m": c_f / 96.0,
                "zone_pickups_1h": c_f / 24.0,
                "zone_pickups_24h": c_f,
                "zone_mean_eta_1h": m_eta,
            }
        )
        # Future row must never leak into t_as_of historical join.
        off_rows.append(
            {
                "pickup_zone": z_int,
                "event_timestamp": t_future,
                "zone_pickups_15m": 99999.0,
                "zone_pickups_1h": 99999.0,
                "zone_pickups_24h": 99999.0,
                "zone_mean_eta_1h": 999.0,
            }
        )
    store.ingest_offline_features(pd.DataFrame(off_rows))
    entity_df = pd.DataFrame(
        {"pickup_zone": [int(z) for z in val_zones.index], "event_timestamp": t_as_of}
    )
    feast_parity = verify_training_serving_parity(store, entity_df, as_of=t_as_of, atol=1e-6)
    feast_parity["n_zones_checked"] = int(len(entity_df))

    # 3. v2 Drift (two-sided volume + ref reset + Page-Hinkley/ADWIN) & ACI across deploy_months.
    num_cols = list(config.NUMERIC_FEATURES)
    val_num = val_df[num_cols].to_numpy(dtype=np.float64)
    drift_state = DriftReferenceState(
        ref_preds=np.asarray(val_pred_min, dtype=np.float64),
        ref_monthly_volume=float(ref_monthly_mean),
        ref_feature_matrix=val_num,
        vol_log_threshold=0.35,
        psi_threshold=0.20,
        wasserstein_threshold=1.0,
    )
    ph = PageHinkleyDetector(delta=0.10, threshold=25.0, min_obs=40)
    adwin = ADWINResidualDetector(max_window=400, delta=0.01, min_split=40)

    val_log_res = np.abs(
        models.log1p_target(val_df["minutes"].to_numpy(dtype=np.float64))
        - models.log1p_target(np.clip(val_pred_min, 0.0, None))
    )
    aci = AdaptiveConformalPredictor(
        val_log_res[-500:], alpha_target=config.CONFORMAL_ALPHA, gamma=0.02, window_size=500
    )

    aci_sample_cap = 1500 if smoke else 4000
    drift_v2_monthly: dict[str, dict[str, Any]] = {}
    aci_monthly_cov: dict[str, float] = {}
    static_monthly_cov: dict[str, float] = {}
    n_retrains_v2 = 0
    for m in deploy_months:
        df_m = feats[m]
        preds_m = models.predict_minutes(best, df_m)
        y_m = df_m["minutes"].to_numpy(dtype=np.float64)
        cleaned_n = int(clean_counts[m].get("dropoff_after_pickup", len(df_m)))

        # Stream chronologically sorted subsample through ACI & concept-drift detectors.
        if "pickup" in df_m.columns:
            order = np.argsort(df_m["pickup"].to_numpy())
        else:
            order = np.arange(len(df_m))
        step = max(1, len(order) // aci_sample_cap)
        idx_sub = order[::step][:aci_sample_cap]

        ph_fired = False
        adwin_fired = False
        cov_flags: list[bool] = []
        for idx in idx_sub:
            p_i = float(preds_m[idx])
            y_i = float(y_m[idx])
            abs_res = abs(y_i - p_i)
            ph_fired = ph_fired or ph.update(abs_res)
            adwin_fired = adwin_fired or adwin.update(abs_res)
            _lo, _hi, cov = aci.predict_and_update(p_i, y_i)
            cov_flags.append(cov)

        aci_cov = float(np.mean(cov_flags)) if cov_flags else float("nan")
        aci_monthly_cov[m] = aci_cov
        static_monthly_cov[m] = float(monthly_records[m]["coverage"])

        cur_num = df_m[num_cols].to_numpy(dtype=np.float64)
        ev = drift_state.evaluate_window(
            preds_m,
            cur_volume=cleaned_n,
            cur_features=cur_num,
            concept_drift_fired=bool(ph_fired or adwin_fired),
            aci_coverage=aci_cov,
            min_coverage=0.75,
        )
        ev["ph_fired"] = bool(ph_fired)
        ev["adwin_fired"] = bool(adwin_fired)
        ev["aci_coverage_80"] = aci_cov
        ev["static_coverage_80"] = static_monthly_cov[m]
        drift_v2_monthly[m] = ev
        if ev["retrain_triggered"]:
            n_retrains_v2 += 1
            # Reset reference regime after validated retrain to prevent stuck alarms.
            drift_state.reset_reference(preds_m, float(cleaned_n), cur_num)
            ph.reset()

    covid_months = [m for m in ("2020-04", "2020-05", "2020-06") if m in aci_monthly_cov]
    aci_summary: dict[str, Any] = {
        "mean_aci_coverage_80": float(np.mean(list(aci_monthly_cov.values())))
        if aci_monthly_cov
        else float("nan"),
        "mean_static_coverage_80": float(np.mean(list(static_monthly_cov.values())))
        if static_monthly_cov
        else float("nan"),
        "min_aci_coverage_80": float(min(aci_monthly_cov.values()))
        if aci_monthly_cov
        else float("nan"),
        "min_static_coverage_80": float(min(static_monthly_cov.values()))
        if static_monthly_cov
        else float("nan"),
        "covid_shock_aci_coverage_80": {m: aci_monthly_cov[m] for m in covid_months},
        "covid_shock_static_coverage_80": {m: static_monthly_cov[m] for m in covid_months},
    }

    # 4. Optuna TPE HPO sweep + Champion-vs-Challenger promotion gate on real TLC frames.
    hpo_cap = 4000 if smoke else 25_000
    rng = np.random.default_rng(42)
    tr_idx = rng.choice(len(train_df), size=min(hpo_cap, len(train_df)), replace=False)
    va_idx = rng.choice(len(val_df), size=min(hpo_cap // 2, len(val_df)), replace=False)
    tr_sub = train_df.iloc[tr_idx]
    va_sub = val_df.iloc[va_idx]
    X_tr_hpo = tr_sub[num_cols].astype(float)
    X_va_hpo = va_sub[num_cols].astype(float)
    hpo_res = run_hpo_sweep(
        X_tr_hpo,
        tr_sub["minutes"].to_numpy(dtype=np.float64),
        X_va_hpo,
        va_sub["minutes"].to_numpy(dtype=np.float64),
        n_trials=3 if smoke else 10,
        seed=42,
    )
    gate_verdict = evaluate_champion_vs_challenger(
        champion_mae=float(best.val_mae),
        challenger_mae=float(hpo_res["best_val_mae"]),
        challenger_coverage_80=float(hpo_res["val_coverage_80"]),
        challenger_p99_ms=12.0,
    ).to_dict()

    # 5. Prometheus Canary Controller (10->25->50->100%) + Chaos Fault-Injection Rollback.
    exporter = PlatformMetricsExporter()
    healthy_ctrl = CanaryController(exporter=exporter)
    healthy_steps: list[dict[str, Any]] = []
    for _ in range(3):
        exporter.observe_request("canary", 200, 9.5)
        act = healthy_ctrl.evaluate_step(
            CanaryMetricsSnapshot(
                canary_p99_ms=18.0,
                canary_5xx_rate=0.001,
                canary_mae=float(best.val_mae) - 0.05,
                champion_mae=float(best.val_mae),
                pred_wasserstein=0.25,
            )
        )
        healthy_steps.append(act.to_dict())

    chaos_ctrl = CanaryController(exporter=PlatformMetricsExporter())
    chaos_step1 = chaos_ctrl.evaluate_step(
        CanaryMetricsSnapshot(
            canary_p99_ms=16.0,
            canary_5xx_rate=0.0,
            canary_mae=float(best.val_mae) - 0.02,
            champion_mae=float(best.val_mae),
            pred_wasserstein=0.18,
        )
    )
    chaos_fault = chaos_ctrl.evaluate_step(
        CanaryMetricsSnapshot(
            canary_p99_ms=95.0,
            canary_5xx_rate=0.035,
            canary_mae=float(best.val_mae) + 0.85,
            champion_mae=float(best.val_mae),
            pred_wasserstein=2.10,
        )
    )
    n_champ, n_can = route_traffic(10_000, canary_weight_pct=10, seed=0)
    canary_audit = {
        "healthy_final_weight_pct": healthy_ctrl.current_weight_pct,
        "healthy_steps": healthy_steps,
        "chaos_promoted_weight_pct": chaos_step1.new_weight_pct,
        "chaos_rollback_action": chaos_fault.to_dict(),
        "chaos_rolled_back": chaos_ctrl.rolled_back,
        "weighted_10pct_routing_split": {"champion": n_champ, "canary": n_can},
    }

    # 6. Full deployment-horizon Cloud TCO accounting across real policies.
    tco_by_policy: dict[str, dict[str, Any]] = {}
    for pname, pres in pol_results.items():
        maes_p = [float(pres.monthly_mae[m]) for m in deploy_months if m in pres.monthly_mae]
        tco_by_policy[pname] = compute_policy_tco(
            pname, maes_p, n_retrains=pres.n_retrains
        ).to_dict()

    v2_payload: dict[str, Any] = {
        "protocol": "ml-retraining-platform-v2",
        "smoke": smoke,
        "streaming_dlq": streaming_audit,
        "feast_parity": feast_parity,
        "drift_v2": {
            "n_deploy_months": len(deploy_months),
            "n_retrains_triggered": n_retrains_v2,
            "april_2020_vol_alarm": bool(
                drift_v2_monthly.get("2020-04", {}).get("vol_alarm", False)
            ),
            "april_2020_log_vol_shock": float(
                drift_v2_monthly.get("2020-04", {}).get("log_volume_shock", 0.0)
            ),
            "monthly": drift_v2_monthly,
        },
        "aci_conformal": aci_summary,
        "hpo_and_gate": {
            "best_val_mae": hpo_res["best_val_mae"],
            "val_coverage_80": hpo_res["val_coverage_80"],
            "n_trials": hpo_res["n_trials"],
            "best_params": hpo_res["best_params"],
            "gate_verdict": gate_verdict,
        },
        "canary_and_chaos": canary_audit,
        "tco_ledger": tco_by_policy,
    }
    (out_dir / "v2_platform_metrics.json").write_text(json.dumps(v2_payload, indent=2) + "\n")
    return v2_payload
