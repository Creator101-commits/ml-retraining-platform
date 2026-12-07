"""HPO sweep (Optuna TPE / optional Ray Tune + W&B) and Champion-vs-Challenger gate."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from nyc_eta.conformal import empirical_coverage, fit_conformal
from nyc_eta.models import expm1_pred, log1p_target


@dataclass(frozen=True, slots=True)
class GateThresholds:
    """Pre-registered Champion-vs-Challenger promotion criteria."""

    min_mae_improvement: float = 0.0
    min_coverage_80: float = 0.78
    max_slice_mae_regression: float = 0.15
    max_p99_latency_ms: float = 50.0


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    """Structured promotion verdict emitted before MLflow @champion alias flip."""

    promote: bool
    reasons: list[str]
    challenger_mae: float
    champion_mae: float
    challenger_coverage_80: float
    challenger_p99_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_champion_vs_challenger(
    *,
    champion_mae: float,
    challenger_mae: float,
    challenger_coverage_80: float,
    challenger_p99_ms: float,
    champion_slice_maes: dict[str, float] | None = None,
    challenger_slice_maes: dict[str, float] | None = None,
    thresholds: GateThresholds | None = None,
) -> PromotionDecision:
    """Enforce MAE, 80% coverage, slice regression, and p99 latency SLO gates."""
    t = thresholds or GateThresholds()
    reasons: list[str] = []
    if challenger_mae > champion_mae - t.min_mae_improvement:
        reasons.append(
            f"MAE did not beat champion ({challenger_mae:.4f} vs {champion_mae:.4f})"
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
) -> dict[str, Any]:
    """Run an Optuna TPE LightGBM sweep returning best params, val MAE, coverage, latency."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y_tr_log = log1p_target(y_train_minutes)
    y_va_log = log1p_target(y_val_minutes)
    trials_log: list[dict[str, Any]] = []

    def _objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "objective": "regression",
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "n_estimators": trial.suggest_int("n_estimators", 40, 140),
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "random_state": seed,
            "n_jobs": 1,
            "verbose": -1,
        }
        t0 = time.perf_counter()
        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_tr_log)
        train_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        pred_log = np.asarray(model.predict(X_val), dtype=np.float64)
        pred_ms = (time.perf_counter() - t1) * 1000.0 / max(len(X_val), 1)
        pred_min = expm1_pred(pred_log)
        mae = float(np.mean(np.abs(y_val_minutes - pred_min)))
        trials_log.append(
            {"trial": trial.number, "mae": mae, "train_seconds": train_s, "ms_per_row": pred_ms}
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
        colsample_bytree=0.85,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
        **best_params,
    ).fit(X_train, y_tr_log)
    val_pred_min = expm1_pred(np.asarray(best_model.predict(X_val), dtype=np.float64))
    interval = fit_conformal(y_val_minutes, val_pred_min, alpha=0.20)
    cov80 = empirical_coverage(y_val_minutes, val_pred_min, interval)
    return {
        "best_params": best_params,
        "best_val_mae": float(study.best_value),
        "val_coverage_80": float(cov80),
        "conformal_q": float(interval.q),
        "n_trials": n_trials,
        "trials": trials_log,
        "y_val_log_mean": float(np.mean(y_va_log)),
    }
