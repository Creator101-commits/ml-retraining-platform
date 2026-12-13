"""Optuna TPE hyperparameter sweep and Champion-vs-Challenger promotion gate.

All models are trained and evaluated on the full request-time feature schema
(including native LightGBM categoricals for pickup/dropoff zones and boroughs),
with real measured single-row inference latency and held-out MAE, RMSE, p90
error, and 80% conformal coverage checks.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from nyc_eta.conformal import ConformalInterval, empirical_coverage, fit_conformal, predict_interval
from nyc_eta.models import expm1_pred, log1p_target


@dataclass(frozen=True, slots=True)
class GateThresholds:
    """Pre-registered Champion-vs-Challenger promotion criteria."""

    min_mae_improvement: float = 0.01
    max_rmse_regression: float = 0.25
    max_p90_regression: float = 0.35
    min_coverage_80: float = 0.76
    max_slice_mae_regression: float = 0.20
    max_p99_latency_ms: float = 50.0


@dataclass(frozen=True, slots=True)
class ModelEvalMetrics:
    """Held-out evaluation metrics for champion vs challenger comparison."""

    mae: float
    rmse: float
    p90_error: float
    coverage_80: float
    mean_interval_width_80: float
    p99_inference_ms: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    """Structured promotion verdict emitted before champion alias replacement."""

    promote: bool
    reasons: list[str]
    challenger_mae: float
    champion_mae: float
    challenger_rmse: float | None
    champion_rmse: float | None
    challenger_p90_error: float | None
    champion_p90_error: float | None
    challenger_coverage_80: float
    challenger_p99_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def measure_inference_p99_ms(
    predict_row_fn: Any,
    X_sample: pd.DataFrame,
    *,
    n_samples: int = 40,
) -> float:
    """Measure real single-row inference p99 latency in milliseconds."""
    n = min(int(n_samples), len(X_sample))
    if n == 0:
        return 0.0
    latencies: list[float] = []
    for i in range(n):
        row = X_sample.iloc[[i]]
        t0 = time.perf_counter()
        _ = predict_row_fn(row)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(np.asarray(latencies, dtype=np.float64), 99))


def evaluate_predictions(
    y_true_minutes: np.ndarray,
    y_pred_minutes: np.ndarray,
    *,
    interval: ConformalInterval | None = None,
    p99_inference_ms: float = 0.0,
    alpha: float = 0.20,
) -> ModelEvalMetrics:
    """Compute MAE, RMSE, p90 absolute error, 80% coverage, and mean interval width."""
    y = np.asarray(y_true_minutes, dtype=np.float64)
    p = np.asarray(y_pred_minutes, dtype=np.float64)
    ae = np.abs(y - p)
    iv = interval if interval is not None else fit_conformal(y, p, alpha=alpha)
    cov = empirical_coverage(y, p, iv)
    lo, hi = predict_interval(log1p_target(np.clip(p, 0.0, None)), iv)
    mean_width = float(np.mean(hi - lo)) if len(lo) else 0.0
    return ModelEvalMetrics(
        mae=float(np.mean(ae)) if len(ae) else float("nan"),
        rmse=float(np.sqrt(np.mean((y - p) ** 2))) if len(ae) else float("nan"),
        p90_error=float(np.percentile(ae, 90)) if len(ae) else float("nan"),
        coverage_80=float(cov),
        mean_interval_width_80=mean_width,
        p99_inference_ms=float(p99_inference_ms),
    )


def evaluate_champion_vs_challenger(
    *,
    champion_mae: float,
    challenger_mae: float,
    challenger_coverage_80: float,
    challenger_p99_ms: float,
    champion_rmse: float | None = None,
    challenger_rmse: float | None = None,
    champion_p90_error: float | None = None,
    challenger_p90_error: float | None = None,
    champion_slice_maes: dict[str, float] | None = None,
    challenger_slice_maes: dict[str, float] | None = None,
    thresholds: GateThresholds | None = None,
) -> PromotionDecision:
    """Enforce MAE, RMSE, p90 error, 80% coverage, slice regression, and latency gates."""
    t = thresholds or GateThresholds()
    reasons: list[str] = []
    if challenger_mae > champion_mae - t.min_mae_improvement:
        reasons.append(
            f"MAE did not beat champion by {t.min_mae_improvement:.3f}m "
            f"({challenger_mae:.4f} vs {champion_mae:.4f})"
        )
    if (
        champion_rmse is not None
        and challenger_rmse is not None
        and challenger_rmse > champion_rmse + t.max_rmse_regression
    ):
        reasons.append(
            f"RMSE regressed ({challenger_rmse:.4f} vs {champion_rmse:.4f})"
        )
    if (
        champion_p90_error is not None
        and challenger_p90_error is not None
        and challenger_p90_error > champion_p90_error + t.max_p90_regression
    ):
        reasons.append(
            f"p90 error regressed ({challenger_p90_error:.4f} vs {champion_p90_error:.4f})"
        )
    if challenger_coverage_80 < t.min_coverage_80:
        reasons.append(
            f"80% conformal coverage {challenger_coverage_80:.3f} < {t.min_coverage_80:.3f}"
        )
    if challenger_p99_ms > t.max_p99_latency_ms:
        reasons.append(
            f"p99 latency {challenger_p99_ms:.2f}ms > {t.max_p99_latency_ms:.2f}ms"
        )
    if champion_slice_maes and challenger_slice_maes:
        for sl, base_m in champion_slice_maes.items():
            cand_m = challenger_slice_maes.get(sl)
            if cand_m is not None and cand_m > base_m + t.max_slice_mae_regression:
                reasons.append(f"Slice {sl} MAE regressed ({cand_m:.3f} vs {base_m:.3f})")
    return PromotionDecision(
        promote=len(reasons) == 0,
        reasons=reasons,
        challenger_mae=float(challenger_mae),
        champion_mae=float(champion_mae),
        challenger_rmse=None if challenger_rmse is None else float(challenger_rmse),
        champion_rmse=None if champion_rmse is None else float(champion_rmse),
        challenger_p90_error=(
            None if challenger_p90_error is None else float(challenger_p90_error)
        ),
        champion_p90_error=(
            None if champion_p90_error is None else float(champion_p90_error)
        ),
        challenger_coverage_80=float(challenger_coverage_80),
        challenger_p99_ms=float(challenger_p99_ms),
    )


def run_hpo_sweep(
    X_train: pd.DataFrame,
    y_train_minutes: np.ndarray,
    X_val: pd.DataFrame,
    y_val_minutes: np.ndarray,
    *,
    n_trials: int = 8,
    seed: int = 42,
    n_jobs: int = 4,
) -> dict[str, Any]:
    """Run an Optuna TPE LightGBM sweep over full features (including categoricals).

    Preserves pandas ``category`` columns so LightGBM uses native categorical
    splits (zone IDs and boroughs), and measures real single-row inference p99
    latency on the winning model.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y_tr_log = log1p_target(y_train_minutes)
    if len(X_val) < 6 or len(X_val) != len(y_val_minutes):
        raise ValueError("need aligned tuning, calibration and evaluation data")
    tune_end = len(X_val) // 3
    eval_start = 2 * len(X_val) // 3
    y_va_log = log1p_target(y_val_minutes)
    cat_cols = [c for c in X_train.columns if str(X_train[c].dtype) == "category"]
    trials_log: list[dict[str, Any]] = []

    def _objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "objective": "regression",
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 255),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 300),
            "n_estimators": trial.suggest_int("n_estimators", 80, 350),
            "subsample": 0.85,
            "colsample_bytree": 0.9,
            "random_state": seed,
            "n_jobs": n_jobs,
            "verbose": -1,
        }
        t0 = time.perf_counter()
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train,
            y_tr_log,
            categorical_feature=cat_cols if cat_cols else "auto",
        )
        train_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        pred_log = np.asarray(model.predict(X_val.iloc[:tune_end]), dtype=np.float64)
        pred_ms = (time.perf_counter() - t1) * 1000.0 / tune_end
        pred_min = expm1_pred(pred_log)
        mae = float(np.mean(np.abs(y_val_minutes[:tune_end] - pred_min)))
        trials_log.append(
            {
                "trial": trial.number,
                "mae": mae,
                "train_seconds": round(train_s, 4),
                "ms_per_row": round(pred_ms, 5),
            }
        )
        return mae

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(_objective, n_trials=n_trials)
    best_params = dict(study.best_params)
    best_model = lgb.LGBMRegressor(
        objective="regression",
        subsample=0.85,
        colsample_bytree=0.9,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
        **best_params,
    ).fit(
        X_train,
        y_tr_log,
        categorical_feature=cat_cols if cat_cols else "auto",
    )
    val_pred_min = expm1_pred(np.asarray(best_model.predict(X_val), dtype=np.float64))
    p99_ms = measure_inference_p99_ms(best_model.predict, X_val, n_samples=40)
    interval = fit_conformal(
        y_val_minutes[tune_end:eval_start], val_pred_min[tune_end:eval_start], alpha=0.20
    )
    eval_m = evaluate_predictions(
        y_val_minutes[eval_start:],
        val_pred_min[eval_start:],
        interval=interval,
        p99_inference_ms=p99_ms,
    )
    return {
        "best_params": best_params,
        "eval_start": eval_start,
        "n_cal": eval_start - tune_end,
        "n_eval": len(X_val) - eval_start,
        "best_val_mae": float(eval_m.mae),
        "val_rmse": float(eval_m.rmse),
        "val_p90_error": float(eval_m.p90_error),
        "val_coverage_80": float(eval_m.coverage_80),
        "val_mean_interval_width_80": float(eval_m.mean_interval_width_80),
        "val_p99_inference_ms": float(eval_m.p99_inference_ms),
        "conformal_q": float(interval.q),
        "n_trials": n_trials,
        "feature_columns": list(X_train.columns),
        "categorical_features": cat_cols,
        "trials": trials_log,
        "y_val_log_mean": float(np.mean(y_va_log)),
    }
