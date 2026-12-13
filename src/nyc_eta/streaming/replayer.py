"""Chronological historical stream replayer with drift-triggered champion-challenger retraining.

Replays monthly NYC TLC trip batches chronologically through the active champion
model, simulating a live prediction stream with delayed ground-truth arrival:

1. Validates booking-time trip payloads via ``TripRequestEvent`` (quarantining
   any post-trip leakage fields).
2. Scores each month chronologically using the active champion model and updates
   rolling ``ZoneCongestionAggregator`` state.
3. Streams chronologically ordered trip predictions + realized dropoff durations
   through ``AdaptiveConformalPredictor`` (tracking both empirical 80% coverage
   and mean interval width in minutes).
4. Aggregates realized absolute errors into daily standardized MAE z-scores and
   evaluates ``PageHinkleyDetector``, ``ADWINResidualDetector``, two-sided
   log-volume shock, covariate PSI, and prediction Wasserstein distance against
   the active champion's ``DriftReferenceState``.
5. When drift triggers, trains a real challenger LightGBM model on the trailing
   rolling window (using ALL request-time features including categoricals),
   evaluates champion vs challenger on a strictly held-out validation slice
   (MAE, RMSE, p90 error, 80% coverage, interval width, measured inference p99),
   and promotes the challenger ONLY when it passes the promotion gate.
6. Resets the drift reference baseline and recalibrates ACI residuals ONLY when
   a challenger is actually promoted.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from nyc_eta import config, models
from nyc_eta.conformal import (
    ConformalInterval,
    empirical_coverage,
    fit_conformal,
    predict_interval,
)
from nyc_eta.monitoring.drift_v2 import (
    ADWINResidualDetector,
    DriftReferenceState,
    PageHinkleyDetector,
    compute_daily_mae_series,
)
from nyc_eta.streaming.feature_updater import ZoneCongestionAggregator
from nyc_eta.streaming.schemas import validate_request_batch
from nyc_eta.training.conformal_aci import AdaptiveConformalPredictor
from nyc_eta.training.sweep_and_gate import (
    GateThresholds,
    evaluate_champion_vs_challenger,
    evaluate_predictions,
    measure_inference_p99_ms,
)

ChallengerTrainerFn = Callable[[pd.DataFrame, models.TrainedModel], models.TrainedModel]


@dataclass
class ReplayConfig:
    """Configuration for chronological historical stream replay."""

    retrain_window: int = config.RETRAIN_WINDOW
    aci_sample_cap: int = 4000
    aci_gamma: float = 0.02
    aci_window_size: int = 500
    vol_log_threshold_floor: float = 0.40
    psi_threshold_floor: float = 0.20
    wasserstein_threshold_floor: float = 1.0
    min_aci_coverage: float = 0.75
    ph_delta: float = 0.75
    ph_threshold: float = 6.0
    ph_min_obs: int = 5
    adwin_max_window: int = 60
    adwin_delta: float = 0.005
    adwin_min_split: int = 7
    adwin_min_abs_diff: float = 0.50
    eval_holdout_frac: float = 0.20
    cal_holdout_frac: float = 0.10
    schema_audit_sample: int = 200
    schema_inject_leakage: int = 20
    gate_thresholds: GateThresholds = field(default_factory=GateThresholds)


@dataclass
class ReplayResult:
    """Full telemetry produced by replaying deployment months through the platform."""

    monthly: dict[str, dict[str, Any]]
    monthly_mae: dict[str, float]
    monthly_ae: dict[str, np.ndarray]
    promotion_log: list[dict[str, Any]]
    schema_guard: dict[str, Any]
    thresholds: dict[str, float]
    summary: dict[str, Any]
    final_champion: models.TrainedModel

    def to_metrics_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "thresholds": self.thresholds,
            "schema_guard": self.schema_guard,
            "promotion_log": self.promotion_log,
            "monthly": self.monthly,
        }


def _default_challenger_trainer(
    fit_df: pd.DataFrame, champion: models.TrainedModel
) -> models.TrainedModel:
    """Train a challenger LightGBM model using all request-time features (incl. categoricals)."""
    cfg = models.LGBMConfig(
        num_leaves=champion.config.num_leaves,
        min_data_in_leaf=champion.config.min_data_in_leaf,
    )
    return models.train_lgbm_fixed(fit_df, cfg, iterations=champion.best_iteration)


def _split_rolling_window(
    window_df: pd.DataFrame,
    *,
    cal_frac: float,
    eval_frac: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronologically split a labeled rolling window into (fit, cal, eval) slices."""
    if "pickup" in window_df.columns:
        ordered = window_df.sort_values("pickup", kind="mergesort").reset_index(drop=True)
    else:
        ordered = window_df.reset_index(drop=True)
    n = len(ordered)
    n_eval = max(20, int(round(n * eval_frac)))
    n_cal = max(20, int(round(n * cal_frac)))
    if n_eval + n_cal >= n - 20:
        n_eval = max(10, n // 5)
        n_cal = max(10, n // 10)
    fit_end = max(10, n - n_eval - n_cal)
    cal_end = max(fit_end + 1, n - n_eval)
    return (
        ordered.iloc[:fit_end].copy(),
        ordered.iloc[fit_end:cal_end].copy(),
        ordered.iloc[cal_end:].copy(),
    )


def _audit_booking_schema(
    df: pd.DataFrame, *, sample_n: int, inject_leakage_n: int
) -> dict[str, Any]:
    """Validate real booking payloads and verify post-trip leakage payloads are quarantined."""
    sample = df.head(min(sample_n, len(df)))
    raw_events: list[dict[str, Any]] = []
    for i, row in enumerate(sample.itertuples(index=False)):
        pu = int(getattr(row, "pu_zone", 1))
        do = int(getattr(row, "do_zone", 1))
        ts = pd.Timestamp(getattr(row, "pickup", "2019-07-01T08:00:00Z"))
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        raw_events.append(
            {
                "trip_id": f"stream-{i}",
                "pickup_zone": pu,
                "dropoff_zone": do,
                "pickup_datetime": ts.to_pydatetime(),
            }
        )
    leaked_fields = ("fare_amount", "tpep_dropoff_datetime", "total_amount", "trip_distance")
    for j in range(inject_leakage_n if raw_events else 0):
        base_ev = dict(raw_events[j % max(len(raw_events), 1)])
        base_ev["trip_id"] = f"leak-{j}"
        base_ev[leaked_fields[j % len(leaked_fields)]] = 42.0
        raw_events.append(base_ev)

    valid, quarantined = validate_request_batch(raw_events)
    return {
        "valid_ingested": len(valid),
        "quarantined_total": len(quarantined),
        "injected_leakage_events": inject_leakage_n,
        "leakage_quarantine_rate": (
            float(len(quarantined) / inject_leakage_n) if inject_leakage_n > 0 else 1.0
        ),
    }


def _static_interval_stats(
    y_true: np.ndarray, pred_min: np.ndarray, interval: ConformalInterval
) -> tuple[float, float]:
    cov = empirical_coverage(y_true, pred_min, interval)
    lo, hi = predict_interval(models.log1p_target(np.clip(pred_min, 0.0, None)), interval)
    width = float(np.mean(hi - lo)) if len(lo) else float("nan")
    return float(cov), width


class HistoricalStreamReplayer:
    """Replays chronological monthly NYC TLC trip batches through the live ML loop."""

    def __init__(
        self,
        *,
        replay_config: ReplayConfig | None = None,
        challenger_trainer: ChallengerTrainerFn | None = None,
    ) -> None:
        self.cfg = replay_config or ReplayConfig()
        self.challenger_trainer = challenger_trainer or _default_challenger_trainer

    def run(
        self,
        *,
        initial_champion: models.TrainedModel,
        val_df: pd.DataFrame,
        labeled_pool: dict[str, pd.DataFrame],
        deploy_frames: dict[str, pd.DataFrame],
        deploy_months: list[str],
        clean_counts: dict[str, dict[str, int]],
        ref_monthly_volume: float,
        val_monthly_volumes: list[int] | None = None,
        static_interval: ConformalInterval | None = None,
    ) -> ReplayResult:
        """Execute chronological stream replay with real drift-triggered champion-challenger."""
        def drift_features(frame: pd.DataFrame) -> np.ndarray:
            # Hash labels, not frame-local category codes (which can be reordered).
            columns = [pd.util.hash_pandas_object(frame[c].astype(str), index=False).to_numpy()
                       for c in config.CATEGORICAL_FEATURES]
            return np.column_stack([*columns, frame[config.NUMERIC_FEATURES].to_numpy(float)])
        val_preds = models.predict_minutes(initial_champion, val_df)
        val_y = val_df["minutes"].to_numpy(dtype=np.float64)
        val_abs_res = np.abs(val_y - val_preds)
        val_ts = val_df["pickup"] if "pickup" in val_df.columns else None
        val_num = drift_features(val_df)

        static_iv = (
            static_interval
            if static_interval is not None
            else fit_conformal(val_y, val_preds, alpha=config.CONFORMAL_ALPHA)
        )

        drift_state = DriftReferenceState.from_validation(
            ref_preds=val_preds,
            ref_abs_residuals=val_abs_res,
            ref_timestamps=val_ts,
            ref_monthly_volume=float(ref_monthly_volume),
            ref_feature_matrix=val_num,
            categorical_count=len(config.CATEGORICAL_FEATURES),
            val_monthly_volumes=val_monthly_volumes,
            vol_log_threshold_floor=self.cfg.vol_log_threshold_floor,
            psi_threshold_floor=self.cfg.psi_threshold_floor,
            wasserstein_threshold_floor=self.cfg.wasserstein_threshold_floor,
            min_aci_coverage=self.cfg.min_aci_coverage,
            reference_version="champion-0",
        )
        ph = PageHinkleyDetector(
            delta=self.cfg.ph_delta,
            threshold=self.cfg.ph_threshold,
            min_obs=self.cfg.ph_min_obs,
            reference_mean=0.0,
            clip_value=5.0,
        )
        adwin = ADWINResidualDetector(
            max_window=self.cfg.adwin_max_window,
            delta=self.cfg.adwin_delta,
            min_split=self.cfg.adwin_min_split,
            min_abs_diff=self.cfg.adwin_min_abs_diff,
        )

        val_log_res = np.abs(
            models.log1p_target(val_y)
            - models.log1p_target(np.clip(val_preds, 0.0, None))
        )
        aci = AdaptiveConformalPredictor(
            val_log_res[-self.cfg.aci_window_size :],
            alpha_target=config.CONFORMAL_ALPHA,
            gamma=self.cfg.aci_gamma,
            window_size=self.cfg.aci_window_size,
        )
        congestion = ZoneCongestionAggregator()

        schema_guard = _audit_booking_schema(
            val_df,
            sample_n=self.cfg.schema_audit_sample,
            inject_leakage_n=self.cfg.schema_inject_leakage,
        )

        champion = initial_champion
        champion_version = "champion-0"
        promotion_count = 0
        labeled_available: dict[str, pd.DataFrame] = dict(labeled_pool)

        monthly_telemetry: dict[str, dict[str, Any]] = {}
        monthly_mae: dict[str, float] = {}
        monthly_ae: dict[str, np.ndarray] = {}
        promotion_log: list[dict[str, Any]] = []
        retrain_months: list[str] = []
        promoted_months: list[str] = []
        rejected_months: list[str] = []
        total_retrain_wall_s = 0.0

        for m in deploy_months:
            df_m = deploy_frames[m]
            y_m = df_m["minutes"].to_numpy(dtype=np.float64)
            cleaned_n = int(clean_counts[m].get("dropoff_after_pickup", len(df_m)))

            # Score live stream with active champion (and static reference for coverage contrast).
            preds_champ = models.predict_minutes(champion, df_m)
            ae_champ = np.abs(y_m - preds_champ)
            monthly_ae[m] = ae_champ
            mae_m = float(np.mean(ae_champ))
            rmse_m = float(np.sqrt(np.mean((y_m - preds_champ) ** 2)))
            p90_m = float(np.percentile(ae_champ, 90))
            monthly_mae[m] = mae_m

            preds_static = (
                preds_champ
                if champion is initial_champion
                else models.predict_minutes(initial_champion, df_m)
            )
            static_cov_m, static_width_m = _static_interval_stats(y_m, preds_static, static_iv)

            # Chronological stream order for online ACI + congestion aggregator.
            if "pickup" in df_m.columns:
                order = np.argsort(df_m["pickup"].to_numpy())
            else:
                order = np.arange(len(df_m))
            step = max(1, len(order) // self.cfg.aci_sample_cap)
            idx_sub = order[::step][: self.cfg.aci_sample_cap]

            matched_cov, matched_width = _static_interval_stats(
                y_m[idx_sub], preds_champ[idx_sub], static_iv
            )
            peak_pickups = 0.0
            cov_flags: list[bool] = []
            aci_widths: list[float] = []
            has_pickup = "pickup" in df_m.columns
            pu_arr = df_m["pu_zone"].to_numpy()
            ts_arr = pd.to_datetime(df_m["pickup"]).to_numpy() if has_pickup else None
            for idx in idx_sub:
                p_i = float(preds_champ[idx])
                y_i = float(y_m[idx])
                lo_i, hi_i, cov_i = aci.predict_and_update(p_i, y_i)
                cov_flags.append(cov_i)
                aci_widths.append(max(0.0, hi_i - lo_i))
                if ts_arr is not None:
                    ts_dt = pd.Timestamp(ts_arr[idx]).to_pydatetime()
                    z_int = int(pu_arr[idx])
                    congestion.record_pickup(z_int, ts_dt)
                    snapshot = congestion.snapshot_features(z_int, ts_dt)
                    peak_pickups = max(peak_pickups, snapshot["zone_pickups_15m"])
                    congestion.record_completed_eta(z_int, ts_dt, y_i)

            aci_cov_m = float(np.mean(cov_flags)) if cov_flags else float("nan")
            aci_width_m = float(np.mean(aci_widths)) if aci_widths else float("nan")

            # Daily/block standardized MAE concept-drift evaluation (immune to single-trip tails).
            ts_m = df_m["pickup"] if has_pickup else None
            daily_maes = compute_daily_mae_series(ae_champ, ts_m)
            daily_z = drift_state.standardize_daily_maes(daily_maes)

            ph_fired = False
            adwin_fired = False
            for z_val, raw_mae_val in zip(daily_z, daily_maes, strict=True):
                if ph.update(float(z_val)):
                    ph_fired = True
                if adwin.update(float(raw_mae_val)):
                    adwin_fired = True

            ph_max_stat_month = float(ph.max_stat)
            cur_num = drift_features(df_m)
            ev = drift_state.evaluate_window(
                preds_champ,
                cur_volume=cleaned_n,
                cur_features=cur_num,
                concept_drift_fired=bool(ph_fired or adwin_fired),
                aci_coverage=aci_cov_m,
            )

            # Delayed ground truth for month m arrives at month end -> add to labeled pool.
            labeled_available[m] = df_m

            challenger_trained = False
            challenger_promoted = False
            retrain_wall_s = 0.0
            active_ver_during_month = champion_version
            ref_ver_during_month = drift_state.reference_version

            if ev["retrain_triggered"]:
                retrain_months.append(m)
                avail = sorted(k for k in labeled_available if k <= m)
                win_months = avail[-self.cfg.retrain_window :]
                window_df = pd.concat(
                    [labeled_available[k] for k in win_months], ignore_index=True
                )
                fit_df, cal_df, eval_df = _split_rolling_window(
                    window_df,
                    cal_frac=self.cfg.cal_holdout_frac,
                    eval_frac=self.cfg.eval_holdout_frac,
                )

                t_retrain_0 = time.perf_counter()
                challenger = self.challenger_trainer(fit_df, champion)
                retrain_wall_s = time.perf_counter() - t_retrain_0
                total_retrain_wall_s += retrain_wall_s
                challenger_trained = True

                # Evaluate Champion vs Challenger on the exact same strictly held-out eval slice.
                eval_y = eval_df["minutes"].to_numpy(dtype=np.float64)
                champ_eval_pred = models.predict_minutes(champion, eval_df)
                chall_eval_pred = models.predict_minutes(challenger, eval_df)

                # Fit challenger conformal interval strictly on cal_df (never eval_df).
                cal_pred_chall = models.predict_minutes(challenger, cal_df)
                chall_iv = fit_conformal(
                    cal_df["minutes"].to_numpy(dtype=np.float64),
                    cal_pred_chall,
                    alpha=config.CONFORMAL_ALPHA,
                )
                cal_pred_champ = models.predict_minutes(champion, cal_df)
                champ_iv = fit_conformal(
                    cal_df["minutes"].to_numpy(dtype=np.float64),
                    cal_pred_champ,
                    alpha=config.CONFORMAL_ALPHA,
                )

                chall_p99_ms = measure_inference_p99_ms(
                    lambda row_df, mdl=challenger: models.predict_minutes(mdl, row_df),
                    eval_df[config.FEATURE_COLUMNS],
                    n_samples=30,
                )
                champ_p99_ms = measure_inference_p99_ms(
                    lambda row_df, mdl=champion: models.predict_minutes(mdl, row_df),
                    eval_df[config.FEATURE_COLUMNS],
                    n_samples=30,
                )

                champ_metrics = evaluate_predictions(
                    eval_y, champ_eval_pred, interval=champ_iv, p99_inference_ms=champ_p99_ms
                )
                chall_metrics = evaluate_predictions(
                    eval_y, chall_eval_pred, interval=chall_iv, p99_inference_ms=chall_p99_ms
                )

                decision = evaluate_champion_vs_challenger(
                    champion_mae=champ_metrics.mae,
                    challenger_mae=chall_metrics.mae,
                    champion_rmse=champ_metrics.rmse,
                    challenger_rmse=chall_metrics.rmse,
                    champion_p90_error=champ_metrics.p90_error,
                    challenger_p90_error=chall_metrics.p90_error,
                    challenger_coverage_80=chall_metrics.coverage_80,
                    challenger_p99_ms=chall_metrics.p99_inference_ms,
                    thresholds=self.cfg.gate_thresholds,
                )

                trigger_reasons = [
                    k
                    for k in (
                        "vol_alarm",
                        "covariate_alarm",
                        "pred_alarm",
                        "concept_alarm",
                        "aci_alarm",
                    )
                    if ev[k]
                ]

                if decision.promote:
                    promotion_count += 1
                    started = time.perf_counter()
                    champion = self.challenger_trainer(window_df, champion)
                    refit_s = time.perf_counter() - started
                    retrain_wall_s += refit_s
                    total_retrain_wall_s += refit_s
                    champion_version = f"champion-{promotion_count}@{m}"
                    challenger_promoted = True
                    promoted_months.append(m)

                    # ONLY reset the drift reference window & detectors upon promotion!
                    # Out-of-fit reference: predictions made before the full-window refit.
                    new_champ_month_pred = chall_eval_pred
                    new_champ_abs_res = np.abs(eval_y - chall_eval_pred)
                    drift_state.reset_reference(
                        new_champ_month_pred,
                        float(cleaned_n),
                        drift_features(eval_df),
                        new_abs_residuals=new_champ_abs_res,
                        new_timestamps=eval_df.get("pickup"),
                        reference_version=champion_version,
                    )
                    ph.reset()
                    adwin.reset()
                    new_eval_log_res = np.abs(
                        models.log1p_target(eval_y)
                        - models.log1p_target(np.clip(chall_eval_pred, 0.0, None))
                    )
                    aci.reset_residuals(new_eval_log_res, reset_alpha=False)
                else:
                    rejected_months.append(m)
                    # Do NOT reset drift_state reference! Reference stays anchored to champion.

                promotion_log.append(
                    {
                        "month": m,
                        "window_months": win_months,
                        "trigger_reasons": trigger_reasons,
                        "train_rows": int(len(fit_df)),
                        "refit_rows": len(window_df) if decision.promote else 0,
                        "cal_rows": int(len(cal_df)),
                        "eval_rows": int(len(eval_df)),
                        "retrain_wall_seconds": round(retrain_wall_s, 4),
                        "promoted": decision.promote,
                        "gate_reasons": decision.reasons,
                        "champion_version_before": active_ver_during_month,
                        "champion_version_after": champion_version,
                        "champion_eval": champ_metrics.to_dict(),
                        "challenger_eval": chall_metrics.to_dict(),
                    }
                )

            monthly_telemetry[m] = {
                **ev,
                "mae": mae_m,
                "rmse": rmse_m,
                "p90_error": p90_m,
                "n_rows": int(len(df_m)),
                "cleaned_n": cleaned_n,
                "daily_mae_mean": float(np.mean(daily_maes)) if len(daily_maes) else mae_m,
                "daily_mae_z_max": float(np.max(daily_z)) if len(daily_z) else 0.0,
                "ph_max_stat": ph_max_stat_month,
                "matched_static_coverage_80": matched_cov,
                "matched_static_mean_width_80": matched_width,
                "aci_sample_n": len(idx_sub),
                "sample_peak_zone_pickups_15m": peak_pickups,
                "ph_fired": bool(ph_fired),
                "adwin_fired": bool(adwin_fired),
                "aci_coverage_80": aci_cov_m,
                "aci_mean_width_80": aci_width_m,
                "static_coverage_80": static_cov_m,
                "static_mean_width_80": static_width_m,
                "active_champion_version": active_ver_during_month,
                "reference_version": ref_ver_during_month,
                "challenger_trained": challenger_trained,
                "challenger_promoted": challenger_promoted,
                "retrain_wall_seconds": round(retrain_wall_s, 4),
            }

        aci_covs = [monthly_telemetry[m]["aci_coverage_80"] for m in deploy_months]
        aci_widths = [monthly_telemetry[m]["aci_mean_width_80"] for m in deploy_months]
        static_covs = [monthly_telemetry[m]["static_coverage_80"] for m in deploy_months]
        static_widths = [monthly_telemetry[m]["static_mean_width_80"] for m in deploy_months]
        maes = [monthly_telemetry[m]["mae"] for m in deploy_months]
        rmses = [monthly_telemetry[m]["rmse"] for m in deploy_months]
        p90s = [monthly_telemetry[m]["p90_error"] for m in deploy_months]
        covid_months = [m for m in ("2020-04", "2020-05", "2020-06") if m in monthly_telemetry]

        summary: dict[str, Any] = {
            "n_deploy_months": len(deploy_months),
            "mean_mae": float(np.mean(maes)) if maes else float("nan"),
            "mean_rmse": float(np.mean(rmses)) if rmses else float("nan"),
            "mean_p90_error": float(np.mean(p90s)) if p90s else float("nan"),
            "n_retrains_triggered": len(retrain_months),
            "n_challengers_trained": len(promotion_log),
            "n_promotions": len(promoted_months),
            "n_rejections": len(rejected_months),
            "n_reference_resets": drift_state.n_resets,
            "total_retrain_wall_seconds": round(total_retrain_wall_s, 4),
            "retrain_months": retrain_months,
            "promoted_months": promoted_months,
            "rejected_months": rejected_months,
            "april_2020_vol_alarm": bool(
                monthly_telemetry.get("2020-04", {}).get("vol_alarm", False)
            ),
            "april_2020_log_vol_shock": float(
                monthly_telemetry.get("2020-04", {}).get("log_volume_shock", 0.0)
            ),
            "mean_aci_coverage_80": float(np.mean(aci_covs)) if aci_covs else float("nan"),
            "min_aci_coverage_80": float(min(aci_covs)) if aci_covs else float("nan"),
            "mean_aci_width_80": float(np.mean(aci_widths)) if aci_widths else float("nan"),
            "mean_static_coverage_80": (
                float(np.mean(static_covs)) if static_covs else float("nan")
            ),
            "min_static_coverage_80": float(min(static_covs)) if static_covs else float("nan"),
            "mean_static_width_80": (
                float(np.mean(static_widths)) if static_widths else float("nan")
            ),
            "covid_shock_aci_coverage_80": {
                m: monthly_telemetry[m]["aci_coverage_80"] for m in covid_months
            },
            "covid_shock_aci_width_80": {
                m: monthly_telemetry[m]["aci_mean_width_80"] for m in covid_months
            },
            "covid_shock_static_coverage_80": {
                m: monthly_telemetry[m]["static_coverage_80"] for m in covid_months
            },
            "covid_shock_static_width_80": {
                m: monthly_telemetry[m]["static_mean_width_80"] for m in covid_months
            },
        }

        return ReplayResult(
            monthly=monthly_telemetry,
            monthly_mae=monthly_mae,
            monthly_ae=monthly_ae,
            promotion_log=promotion_log,
            schema_guard=schema_guard,
            thresholds={
                **drift_state.thresholds_dict(),
                "ph_delta": float(self.cfg.ph_delta),
                "ph_threshold": float(self.cfg.ph_threshold),
                "ph_min_obs": float(self.cfg.ph_min_obs),
                "adwin_min_abs_diff": float(self.cfg.adwin_min_abs_diff),
            },
            summary=summary,
            final_champion=champion,
        )
