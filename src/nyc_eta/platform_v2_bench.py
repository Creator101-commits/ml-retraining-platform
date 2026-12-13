"""Real-data v2 MLOps platform benchmark stage for the NYC Taxi ETA service.

Runs over the chronological train/val/deploy TLC feature frames inside
``run_experiment`` (or via the standalone 36-month replay runner) to evaluate:

1. Chronological historical stream replay (``HistoricalStreamReplayer``):
   - Booking-time schema leakage guard (``TripRequestEvent`` quarantine).
   - Calibrated v2 drift detection (two-sided log-volume shock, covariate PSI,
     prediction Wasserstein distance, and daily standardized MAE Page-Hinkley
     and ADWIN concept-drift detectors).
   - Drift-triggered LightGBM challenger retraining on the recent rolling window
     using ALL request-time features (including native categoricals).
   - Held-out Champion-vs-Challenger promotion gate (MAE, RMSE, p90 error, 80%
     coverage, and measured single-row inference p99 latency), resetting the
     drift reference window ONLY upon actual promotion.
   - Online Adaptive Conformal Inference (ACI) reporting BOTH empirical 80%
     coverage AND mean interval width in minutes.
2. Full-feature Optuna TPE HPO sweep (including categoricals) + promotion gate
   with measured inference latency.
3. Deployment-horizon Cloud TCO accounting across ``static``, ``monthly``,
   ``drift`` (v1), and ``drift_v2`` (v2 champion-challenger replay).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nyc_eta import config, models
from nyc_eta.conformal import ConformalInterval
from nyc_eta.monitoring import compute_policy_tco
from nyc_eta.policies import PolicyResult
from nyc_eta.streaming import HistoricalStreamReplayer, ReplayConfig
from nyc_eta.training import (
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
    replay_policy: PolicyResult | None = None,
    labeled_pool: dict[str, pd.DataFrame] | None = None,
    val_monthly_volumes: list[int] | None = None,
    static_interval: ConformalInterval | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run all v2 production platform evaluations on real chronological TLC frames."""
    del val_pred_min, monthly_records  # Computed directly from live champion inside replayer.

    # 1. Chronological historical stream replay with real champion-challenger retraining.
    if labeled_pool is None:
        pre_pool: dict[str, pd.DataFrame] = {
            "0000-train": train_df,
            "0001-val": val_df,
        }
    else:
        pre_pool = dict(labeled_pool)

    replay_cfg = ReplayConfig(
        retrain_window=config.RETRAIN_WINDOW,
        aci_sample_cap=1500 if smoke else 4000,
    )
    replayer = HistoricalStreamReplayer(replay_config=replay_cfg)
    replay = replayer.run(
        initial_champion=best,
        val_df=val_df,
        labeled_pool=pre_pool,
        deploy_frames=feats,
        deploy_months=deploy_months,
        clean_counts=clean_counts,
        ref_monthly_volume=float(ref_monthly_mean),
        val_monthly_volumes=val_monthly_volumes,
        static_interval=static_interval,
    )

    # 2. Full-feature Optuna TPE HPO sweep (INCLUDING categorical features!) + gate.
    hpo_cap = 4000 if smoke else 25_000
    rng = np.random.default_rng(42)
    tr_idx = rng.choice(len(train_df), size=min(hpo_cap, len(train_df)), replace=False)
    va_idx = rng.choice(len(val_df), size=min(hpo_cap // 2, len(val_df)), replace=False)
    tr_sub = train_df.iloc[tr_idx]
    va_sub = val_df.iloc[va_idx]
    feat_cols = list(config.FEATURE_COLUMNS)
    X_tr_hpo = tr_sub[feat_cols].copy()
    X_va_hpo = va_sub[feat_cols].copy()
    hpo_res = run_hpo_sweep(
        X_tr_hpo,
        tr_sub["minutes"].to_numpy(dtype=np.float64),
        X_va_hpo,
        va_sub["minutes"].to_numpy(dtype=np.float64),
        n_trials=3 if smoke else 10,
        seed=42,
    )
    gate_rows = va_sub.iloc[hpo_res["eval_start"]:]
    errors = np.abs(gate_rows["minutes"].to_numpy() - models.predict_minutes(best, gate_rows))
    gate_verdict = evaluate_champion_vs_challenger(
        champion_mae=float(errors.mean()),
        champion_rmse=float(np.sqrt(np.mean(errors ** 2))),
        champion_p90_error=float(np.percentile(errors, 90)),
        challenger_rmse=float(hpo_res["val_rmse"]),
        challenger_p90_error=float(hpo_res["val_p90_error"]),
        challenger_mae=float(hpo_res["best_val_mae"]),
        challenger_coverage_80=float(hpo_res["val_coverage_80"]),
        challenger_p99_ms=float(hpo_res["val_p99_inference_ms"]),
    ).to_dict()

    # 3. Deployment-horizon Cloud TCO accounting across v1 policies + real v2 replay policy.
    tco_by_policy: dict[str, dict[str, Any]] = {}
    for pname, pres in pol_results.items():
        maes_p = [float(pres.monthly_mae[m]) for m in deploy_months if m in pres.monthly_mae]
        tco_by_policy[pname] = compute_policy_tco(
            pname, maes_p, n_retrains=pres.n_retrains,
            retrain_wall_seconds=pres.retrain_wall_seconds,
        ).to_dict()

    v2_maes = [float(replay.monthly_mae[m]) for m in deploy_months if m in replay.monthly_mae]
    tco_by_policy["drift_v2"] = compute_policy_tco(
        "drift_v2",
        v2_maes,
        n_retrains=int(replay.summary["n_challengers_trained"]),
        retrain_wall_seconds=float(replay.summary["total_retrain_wall_seconds"]),
    ).to_dict()

    if replay_policy is not None:
        replay_policy.monthly_mae = replay.monthly_mae
        replay_policy.monthly_ae = replay.monthly_ae
        replay_policy.retrain_months = replay.summary["retrain_months"]
        replay_policy.n_retrains = replay.summary["n_challengers_trained"]
        replay_policy.retrain_wall_seconds = replay.summary["total_retrain_wall_seconds"]
    v2_payload: dict[str, Any] = {
        "protocol": "ml-retraining-platform-v2",
        "smoke": smoke,
        "schema_guard": replay.schema_guard,
        "drift_v2": {
            "n_deploy_months": replay.summary["n_deploy_months"],
            "n_retrains_triggered": replay.summary["n_retrains_triggered"],
            "n_challengers_trained": replay.summary["n_challengers_trained"],
            "n_promotions": replay.summary["n_promotions"],
            "n_rejections": replay.summary["n_rejections"],
            "n_reference_resets": replay.summary["n_reference_resets"],
            "mean_mae": replay.summary["mean_mae"],
            "mean_rmse": replay.summary["mean_rmse"],
            "mean_p90_error": replay.summary["mean_p90_error"],
            "total_retrain_wall_seconds": replay.summary["total_retrain_wall_seconds"],
            "retrain_months": replay.summary["retrain_months"],
            "promoted_months": replay.summary["promoted_months"],
            "rejected_months": replay.summary["rejected_months"],
            "april_2020_vol_alarm": replay.summary["april_2020_vol_alarm"],
            "april_2020_log_vol_shock": replay.summary["april_2020_log_vol_shock"],
            "thresholds": replay.thresholds,
            "promotion_log": replay.promotion_log,
            "monthly": replay.monthly,
        },
        "aci_conformal": {
            "mean_aci_coverage_80": replay.summary["mean_aci_coverage_80"],
            "min_aci_coverage_80": replay.summary["min_aci_coverage_80"],
            "mean_aci_width_80": replay.summary["mean_aci_width_80"],
            "mean_static_coverage_80": replay.summary["mean_static_coverage_80"],
            "min_static_coverage_80": replay.summary["min_static_coverage_80"],
            "mean_static_width_80": replay.summary["mean_static_width_80"],
            "covid_shock_aci_coverage_80": replay.summary["covid_shock_aci_coverage_80"],
            "covid_shock_aci_width_80": replay.summary["covid_shock_aci_width_80"],
            "covid_shock_static_coverage_80": replay.summary["covid_shock_static_coverage_80"],
            "covid_shock_static_width_80": replay.summary["covid_shock_static_width_80"],
        },
        "hpo_and_gate": {
            "n_gate": len(gate_rows),
            "n_cal": hpo_res["n_cal"],
            "champion_mae": float(errors.mean()),
            "best_val_mae": hpo_res["best_val_mae"],
            "val_rmse": hpo_res["val_rmse"],
            "val_p90_error": hpo_res["val_p90_error"],
            "val_coverage_80": hpo_res["val_coverage_80"],
            "val_mean_interval_width_80": hpo_res["val_mean_interval_width_80"],
            "val_p99_inference_ms": hpo_res["val_p99_inference_ms"],
            "n_trials": hpo_res["n_trials"],
            "feature_columns": hpo_res["feature_columns"],
            "categorical_features": hpo_res["categorical_features"],
            "best_params": hpo_res["best_params"],
            "gate_verdict": gate_verdict,
        },
        "tco_ledger": tco_by_policy,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v2_platform_metrics.json").write_text(json.dumps(v2_payload, indent=2) + "\n")
    return v2_payload
