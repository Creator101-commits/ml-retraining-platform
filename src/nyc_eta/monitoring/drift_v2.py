"""Calibrated v2 data-drift and delayed-label concept-drift detection engine.

Key properties:
1. Two-sided symmetric log-volume shock ``|log(V_t / V_ref)| > tau`` catching
   both demand surges and collapses (such as April 2020's ~97% drop).
2. Covariate PSI and prediction Wasserstein distance anchored to the active
   champion's training/validation reference window. The reference window is
   reset ONLY when a retrained challenger passes the promotion gate and
   replaces the active champion.
3. Delayed-label concept drift monitored on daily (or block-averaged)
   standardized MAE rather than heavy-tailed raw single-trip residuals,
   preventing diurnal rush-hour false-alarm fatigue while detecting genuine
   multi-day regime shifts via reference-anchored Page-Hinkley / CUSUM and
   two-window ADWIN tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


def two_sided_log_volume_shock(cur_n: int, ref_monthly_mean: float) -> float:
    """Symmetric log-volume deviation: |log(cur_n / ref_mean)|."""
    if ref_monthly_mean <= 0 or cur_n <= 0:
        return float("inf")
    return float(abs(math.log(cur_n / ref_monthly_mean)))


def population_stability_index(
    ref: np.ndarray, cur: np.ndarray, *, n_bins: int = 10
) -> float:
    """Symmetric Population Stability Index (PSI) between reference and current arrays."""
    r = np.asarray(ref, dtype=np.float64).ravel()
    c = np.asarray(cur, dtype=np.float64).ravel()
    r = r[np.isfinite(r)]
    c = c[np.isfinite(c)]
    if len(r) < 10 or len(c) < 10:
        return 0.0
    edges = np.quantile(r, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    r_cnt, _ = np.histogram(r, bins=edges)
    c_cnt, _ = np.histogram(c, bins=edges)
    rp = np.clip(r_cnt / max(len(r), 1), 1e-6, 1.0)
    cp = np.clip(c_cnt / max(len(c), 1), 1e-6, 1.0)
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def categorical_psi(ref: np.ndarray, cur: np.ndarray) -> float:
    """Use union categories, including unseen zones, with half-count smoothing."""
    if not len(ref) or not len(cur):
        raise ValueError("PSI requires nonempty samples")
    _, ids = np.unique(np.concatenate((ref, cur)), return_inverse=True)
    n = int(ids.max()) + 1
    p = (np.bincount(ids[:len(ref)], minlength=n) + 0.5) / (len(ref) + n / 2)
    q = (np.bincount(ids[len(ref):], minlength=n) + 0.5) / (len(cur) + n / 2)
    return float(np.sum((q - p) * np.log(q / p)))


def compute_daily_mae_series(
    abs_residuals: np.ndarray,
    timestamps: pd.Series | np.ndarray | None = None,
    *,
    min_obs_per_day: int = 10,
    fallback_block_size: int = 100,
) -> np.ndarray:
    """Aggregate trip-level absolute errors into a chronological daily/block MAE series.

    Averaging by calendar day removes intra-day rush-hour periodicity and dampens
    heavy-tailed single-trip outliers before change-point detection. Falls back to
    fixed-size chronological blocks when fewer than 3 distinct calendar days exist.
    """
    ae = np.asarray(abs_residuals, dtype=np.float64).ravel()
    if len(ae) == 0:
        return np.asarray([], dtype=np.float64)

    if timestamps is not None and len(timestamps) == len(ae):
        ts = pd.to_datetime(timestamps)
        days = pd.Series(ts).dt.floor("D")
        grouped = (
            pd.DataFrame({"day": days.to_numpy(), "ae": ae})
            .groupby("day", sort=True)["ae"]
            .agg(["mean", "count"])
        )
        valid = grouped[grouped["count"] >= min_obs_per_day]
        if len(valid) >= 3:
            return np.asarray(valid["mean"].to_numpy(dtype=np.float64), dtype=np.float64)

    # Chronological block fallback for synthetic or short-horizon windows.
    n = len(ae)
    block = max(1, min(fallback_block_size, max(n // 5, 1)))
    n_blocks = max(1, n // block)
    trimmed = ae[: n_blocks * block].reshape(n_blocks, block)
    return np.mean(trimmed, axis=1).astype(np.float64)


class PageHinkleyDetector:
    """Change-point detector supporting both online-mean and reference-anchored CUSUM modes.

    When ``reference_mean`` is provided (e.g., ``0.0`` for standardized daily MAE
    z-scores ``(daily_mae - mu_ref) / sigma_ref``), the detector runs a one-sided
    reference-anchored Page-Hinkley / CUSUM test capable of catching both immediate
    step shifts at the start of a window and gradual mid-window degradation.
    When ``reference_mean`` is ``None``, it tracks the online sample mean.
    """

    def __init__(
        self,
        *,
        delta: float = 0.75,
        threshold: float = 6.0,
        min_obs: int = 5,
        reference_mean: float | None = None,
        clip_value: float | None = 5.0,
    ) -> None:
        self.delta = float(delta)
        self.threshold = float(threshold)
        self.min_obs = int(min_obs)
        self.reference_mean = None if reference_mean is None else float(reference_mean)
        self.clip_value = None if clip_value is None else float(clip_value)
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0 if self.reference_mean is None else self.reference_mean
        self.cum_sum = 0.0
        self.min_cum_sum = 0.0
        self.max_stat = 0.0
        self.drifted = False

    def update(self, value: float) -> bool:
        """Ingest one observation (e.g., standardized daily MAE); return True on upward drift."""
        x = float(value)
        if not math.isfinite(x):
            return False
        if self.clip_value is not None:
            x = float(np.clip(x, -self.clip_value, self.clip_value))

        self.n += 1
        if self.reference_mean is None:
            self.mean += (x - self.mean) / self.n
            self.cum_sum += x - self.mean - self.delta
            if self.cum_sum < self.min_cum_sum:
                self.min_cum_sum = self.cum_sum
            stat = self.cum_sum - self.min_cum_sum
        else:
            # One-sided reference-anchored CUSUM against known champion baseline.
            self.cum_sum = max(0.0, self.cum_sum + (x - self.reference_mean - self.delta))
            stat = self.cum_sum

        if stat > self.max_stat:
            self.max_stat = stat
        if self.n >= self.min_obs and stat > self.threshold:
            self.drifted = True
            return True
        return False


class ADWINResidualDetector:
    """Sliding two-window empirical-Bernstein concept drift detector on daily/block MAEs."""

    def __init__(
        self,
        *,
        max_window: int = 60,
        delta: float = 0.005,
        min_split: int = 7,
        min_abs_diff: float = 0.50,
    ) -> None:
        self.max_window = int(max_window)
        self.delta = float(delta)
        self.min_split = int(min_split)
        self.min_abs_diff = float(min_abs_diff)
        self._buf: list[float] = []

    def reset(self) -> None:
        self._buf.clear()

    def update(self, value: float) -> bool:
        x = float(value)
        if not math.isfinite(x):
            return False
        self._buf.append(x)
        if len(self._buf) > self.max_window:
            self._buf.pop(0)
        n = len(self._buf)
        if n < 2 * self.min_split:
            return False
        arr = np.asarray(self._buf, dtype=np.float64)
        mid = n // 2
        w0, w1 = arr[:mid], arr[mid:]
        diff = float(np.mean(w1) - np.mean(w0))
        if diff <= self.min_abs_diff:
            return False
        var = float(np.var(arr, ddof=1)) + 1e-6
        m_harm = 1.0 / (1.0 / len(w0) + 1.0 / len(w1))
        log_term = math.log(4.0 / self.delta)
        eps = math.sqrt((2.0 * var / m_harm) * log_term) + (2.0 / (3.0 * m_harm)) * log_term
        if diff > eps:
            self._buf = self._buf[mid:]
            return True
        return False


@dataclass
class DriftReferenceState:
    """Active champion's drift reference baseline.

    Updated ONLY via ``reset_reference`` after a retrained challenger passes
    the champion-challenger promotion gate and becomes the active champion.
    """

    ref_preds: np.ndarray
    ref_monthly_volume: float
    ref_feature_matrix: np.ndarray
    ref_daily_mae_mean: float = 3.5
    ref_daily_mae_std: float = 0.5
    vol_log_threshold: float = 0.40
    psi_threshold: float = 0.20
    wasserstein_threshold: float = 1.0
    min_aci_coverage: float = 0.75
    reference_version: str = "champion-0"
    n_resets: int = 0
    categorical_count: int = 0

    @classmethod
    def from_validation(
        cls,
        *,
        ref_preds: np.ndarray,
        ref_abs_residuals: np.ndarray,
        ref_timestamps: pd.Series | np.ndarray | None,
        ref_monthly_volume: float,
        ref_feature_matrix: np.ndarray,
        val_monthly_volumes: list[int] | None = None,
        categorical_count: int = 0,
        vol_log_threshold_floor: float = 0.40,
        psi_threshold_floor: float = 0.20,
        wasserstein_threshold_floor: float = 1.0,
        min_aci_coverage: float = 0.75,
        reference_version: str = "champion-0",
    ) -> DriftReferenceState:
        """Calibrate baseline stats and thresholds from pre-deployment validation data."""
        daily_maes = compute_daily_mae_series(ref_abs_residuals, ref_timestamps)
        if len(daily_maes) >= 2:
            mae_mean = float(np.mean(daily_maes))
            mae_std = max(float(np.std(daily_maes, ddof=1)), 0.30)
        elif len(daily_maes) == 1:
            mae_mean = float(daily_maes[0])
            mae_std = 0.35
        else:
            mae_mean = float(np.mean(ref_abs_residuals)) if len(ref_abs_residuals) else 3.5
            mae_std = 0.35

        vol_thresh = float(vol_log_threshold_floor)
        if val_monthly_volumes:
            val_shocks = [
                two_sided_log_volume_shock(v, ref_monthly_volume)
                for v in val_monthly_volumes
                if v > 0
            ]
            if val_shocks:
                vol_thresh = max(vol_thresh, 1.5 * max(val_shocks))

        return cls(
            ref_preds=np.asarray(ref_preds, dtype=np.float64),
            ref_monthly_volume=float(ref_monthly_volume),
            ref_feature_matrix=np.asarray(ref_feature_matrix, dtype=np.float64),
            ref_daily_mae_mean=mae_mean,
            ref_daily_mae_std=mae_std,
            vol_log_threshold=vol_thresh,
            psi_threshold=float(psi_threshold_floor),
            wasserstein_threshold=float(wasserstein_threshold_floor),
            min_aci_coverage=float(min_aci_coverage),
            reference_version=reference_version,
            n_resets=0,
            categorical_count=categorical_count,
        )

    def standardize_daily_maes(self, daily_maes: np.ndarray) -> np.ndarray:
        """Convert daily MAE values to z-scores relative to the active champion's baseline."""
        arr = np.asarray(daily_maes, dtype=np.float64)
        denom = max(self.ref_daily_mae_std, 0.25)
        return (arr - self.ref_daily_mae_mean) / denom

    def reset_reference(
        self,
        new_preds: np.ndarray,
        new_volume: float,
        new_features: np.ndarray,
        *,
        new_abs_residuals: np.ndarray | None = None,
        new_timestamps: pd.Series | np.ndarray | None = None,
        reference_version: str | None = None,
    ) -> None:
        """Reset reference regime strictly after a promoted challenger replaces the champion."""
        self.ref_preds = np.asarray(new_preds, dtype=np.float64)
        self.ref_monthly_volume = float(new_volume)
        self.ref_feature_matrix = np.asarray(new_features, dtype=np.float64)
        if new_abs_residuals is not None and len(new_abs_residuals) > 0:
            daily = compute_daily_mae_series(new_abs_residuals, new_timestamps)
            if len(daily) >= 2:
                self.ref_daily_mae_mean = float(np.mean(daily))
                self.ref_daily_mae_std = max(float(np.std(daily, ddof=1)), 0.30)
            elif len(daily) == 1:
                self.ref_daily_mae_mean = float(daily[0])
        if reference_version is not None:
            self.reference_version = reference_version
        self.n_resets += 1

    def thresholds_dict(self) -> dict[str, float]:
        return {
            "vol_log_threshold": float(self.vol_log_threshold),
            "psi_threshold": float(self.psi_threshold),
            "wasserstein_threshold": float(self.wasserstein_threshold),
            "min_aci_coverage": float(self.min_aci_coverage),
        }

    def evaluate_window(
        self,
        cur_preds: np.ndarray,
        cur_volume: int,
        cur_features: np.ndarray,
        *,
        concept_drift_fired: bool = False,
        aci_coverage: float | None = None,
        min_coverage: float | None = None,
    ) -> dict[str, float | bool]:
        vol_shock = two_sided_log_volume_shock(cur_volume, self.ref_monthly_volume)
        w_dist = float(wasserstein_distance(self.ref_preds, cur_preds))
        n_cols = min(self.ref_feature_matrix.shape[1], cur_features.shape[1])
        psis = [
            (categorical_psi if j < self.categorical_count else population_stability_index)(
                self.ref_feature_matrix[:, j], cur_features[:, j]
            )
            for j in range(n_cols)
        ]
        max_psi = float(max(psis)) if psis else 0.0
        cov_floor = self.min_aci_coverage if min_coverage is None else float(min_coverage)
        vol_alarm = vol_shock > self.vol_log_threshold
        cov_alarm = max_psi > self.psi_threshold
        pred_alarm = w_dist > self.wasserstein_threshold
        aci_alarm = aci_coverage is not None and aci_coverage < cov_floor
        return {
            "log_volume_shock": vol_shock,
            "max_feature_psi": max_psi,
            "pred_wasserstein": w_dist,
            "vol_alarm": bool(vol_alarm),
            "covariate_alarm": bool(cov_alarm),
            "pred_alarm": bool(pred_alarm),
            "concept_alarm": bool(concept_drift_fired),
            "aci_alarm": bool(aci_alarm),
            "retrain_triggered": bool(
                vol_alarm or cov_alarm or pred_alarm or concept_drift_fired or aci_alarm
            ),
        }
