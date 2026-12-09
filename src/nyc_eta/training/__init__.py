"""Training utilities: Adaptive Conformal Inference, Optuna HPO, and promotion gates."""

from nyc_eta.training.conformal_aci import AdaptiveConformalPredictor
from nyc_eta.training.sweep_and_gate import (
    GateThresholds,
    ModelEvalMetrics,
    PromotionDecision,
    evaluate_champion_vs_challenger,
    evaluate_predictions,
    measure_inference_p99_ms,
    run_hpo_sweep,
)

__all__ = [
    "AdaptiveConformalPredictor",
    "GateThresholds",
    "ModelEvalMetrics",
    "PromotionDecision",
    "evaluate_champion_vs_challenger",
    "evaluate_predictions",
    "measure_inference_p99_ms",
    "run_hpo_sweep",
]
