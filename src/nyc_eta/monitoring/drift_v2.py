"""Upgraded v2 two-sided data drift and delayed-label concept drift engine.

Repairs all v1 alarm failure modes:
1. Two-sided symmetric volume shock ``|log(V_t / V_ref)| > tau`` catching BOTH
   surges AND COVID's 97% volume collapse (``volume_ratio = 0.03``).
2. Reference-window reset after every validated retrain, eliminating v1's
   20-month stuck-alarm pathology (which sank v1 precision to 0.17).
3. Delayed-label concept drift via streaming Page-Hinkley and ADWIN-style
   two-window mean-shift tests on realized absolute residuals ``|y - y_hat|``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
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


class PageHinkleyDetector:
    """Streaming Page-Hinkley change-point detector on realized prediction residuals."""

    def __init__(self, *, delta: float = 0.05, threshold: float = 15.0, min_obs: int = 30) -> None:
        self.delta = float(delta)
        self.threshold = float(threshold)
        self.min_obs = int(min_obs)
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.cum_sum = 0.0
        self.min_cum_sum = 0.0
        self.drifted = False

    def update(self, residual: float) -> bool:
        """Ingest one absolute residual; returns True when upward concept drift fires."""
        self.n += 1
        self.mean += (float(residual) - self.mean) / self.n
        self.cum_sum += float(residual) - self.mean - self.delta
        if self.cum_sum < self.min_cum_sum:
            self.min_cum_sum = self.cum_sum
        stat = self.cum_sum - self.min_cum_sum
        if self.n >= self.min_obs and stat > self.threshold:
            self.drifted = True
            return True
        return False


class ADWINResidualDetector:
    """Sliding two-window Hoeffding-bound concept drift detector on residuals."""

    def __init__(self, *, max_window: int = 400, delta: float = 0.01, min_split: int = 40) -> None:
        self.max_window = int(max_window)
        self.delta = float(delta)
        self.min_split = int(min_split)
        self._buf: list[float] = []

    def reset(self) -> None:
        self._buf.clear()

    def update(self, residual: float) -> bool:
        self._buf.append(float(residual))
        if len(self._buf) > self.max_window:
            self._buf.pop(0)
        n = len(self._buf)
        if n < 2 * self.min_split:
            return False
        arr = np.asarray(self._buf, dtype=np.float64)
        # Check midpoint split using empirical Bernstein/Hoeffding bound.
        mid = n // 2
        w0, w1 = arr[:mid], arr[mid:]
        diff = float(np.mean(w1) - np.mean(w0))
        if diff <= 0.0:
            return False
        var = float(np.var(arr, ddof=1)) + 1e-6
        m_harm = 1.0 / (1.0 / len(w0) + 1.0 / len(w1))
        eps = math.sqrt((2.0 * var / m_harm) * math.log(4.0 / self.delta)) + (
            2.0 / (3.0 * m_harm)
        ) * math.log(4.0 / self.delta)
        if diff > eps:
            # Drop stale older window after change detection.
            self._buf = self._buf[mid:]
            return True
        return False


@dataclass
class DriftReferenceState:
    """Mutable drift reference window reset after every validated retrain."""

    ref_preds: np.ndarray
    ref_monthly_volume: float
    ref_feature_matrix: np.ndarray
    vol_log_threshold: float = 0.35
    psi_threshold: float = 0.20
    wasserstein_threshold: float = 1.0

    def reset_reference(
        self, new_preds: np.ndarray, new_volume: float, new_features: np.ndarray
    ) -> None:
        self.ref_preds = np.asarray(new_preds, dtype=np.float64)
        self.ref_monthly_volume = float(new_volume)
        self.ref_feature_matrix = np.asarray(new_features, dtype=np.float64)

    def evaluate_window(
        self,
        cur_preds: np.ndarray,
        cur_volume: int,
        cur_features: np.ndarray,
        *,
        concept_drift_fired: bool = False,
        aci_coverage: float | None = None,
        min_coverage: float = 0.75,
    ) -> dict[str, float | bool]:
        vol_shock = two_sided_log_volume_shock(cur_volume, self.ref_monthly_volume)
        w_dist = float(wasserstein_distance(self.ref_preds, cur_preds))
        n_cols = min(self.ref_feature_matrix.shape[1], cur_features.shape[1])
        psis = [
            population_stability_index(self.ref_feature_matrix[:, j], cur_features[:, j])
            for j in range(n_cols)
        ]
        max_psi = float(max(psis)) if psis else 0.0
        vol_alarm = vol_shock > self.vol_log_threshold
        cov_alarm = max_psi > self.psi_threshold
        pred_alarm = w_dist > self.wasserstein_threshold
        aci_alarm = aci_coverage is not None and aci_coverage < min_coverage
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
