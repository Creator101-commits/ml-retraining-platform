"""Adaptive Conformal Inference (Gibbs & Candes 2021) for distribution shifts.

Maintains empirical coverage near ``1 - alpha_target`` even during abrupt
distribution shocks (such as the 2020 COVID shift where static split-conformal
coverage collapsed from 0.80 to 0.52) via online quantile-level updates:
``alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - err_t), 0.01, 0.50)``.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from nyc_eta.models import expm1_pred, log1p_target


class AdaptiveConformalPredictor:
    """Online Adaptive Conformal Inference (ACI) over sliding log1p residuals."""

    def __init__(
        self,
        calibration_residuals: np.ndarray,
        *,
        alpha_target: float = 0.20,
        gamma: float = 0.02,
        window_size: int = 500,
    ) -> None:
        self.alpha_target = float(alpha_target)
        self.alpha_t = float(alpha_target)
        self.gamma = float(gamma)
        self.window_size = int(window_size)
        init = np.asarray(calibration_residuals, dtype=np.float64).ravel()
        self._residuals: deque[float] = deque(
            init[-self.window_size :].tolist(), maxlen=self.window_size
        )

    def reset_residuals(
        self, calibration_residuals: np.ndarray, *, reset_alpha: bool = False
    ) -> None:
        """Recalibrate sliding residual buffer after a new champion is promoted."""
        init = np.asarray(calibration_residuals, dtype=np.float64).ravel()
        self._residuals = deque(
            init[-self.window_size :].tolist(), maxlen=self.window_size
        )
        if reset_alpha:
            self.alpha_t = self.alpha_target

    def current_q(self) -> float:
        if not self._residuals:
            return 0.5
        arr = np.asarray(self._residuals, dtype=np.float64)
        q_level = float(np.clip(1.0 - self.alpha_t, 0.01, 0.999))
        return float(np.quantile(arr, q_level, method="higher"))

    def predict_and_update(
        self, pred_minutes: float, actual_minutes: float
    ) -> tuple[float, float, bool]:
        """Return (lo, hi, covered) in minutes and apply the ACI online update."""
        q = self.current_q()
        p_log = float(log1p_target(np.array([max(pred_minutes, 0.0)]))[0])
        y_log = float(log1p_target(np.array([max(actual_minutes, 0.0)]))[0])
        lo = float(expm1_pred(np.array([p_log - q]))[0])
        hi = float(expm1_pred(np.array([p_log + q]))[0])
        covered = bool(lo <= actual_minutes <= hi)
        err = 0.0 if covered else 1.0
        next_alpha = self.alpha_t + self.gamma * (self.alpha_target - err)
        self.alpha_t = float(np.clip(next_alpha, 0.01, 0.50))
        self._residuals.append(abs(y_log - p_log))
        return lo, hi, covered
