"""Training utilities: Adaptive Conformal Inference, HPO sweeps, and promotion gates."""

from nyc_eta.training.conformal_aci import AdaptiveConformalPredictor
from nyc_eta.training.sweep_and_gate import (
    GateThresholds,
    PromotionDecision,
    evaluate_champion_vs_challenger,
    run_hpo_sweep,
)

__all__ = [
    "AdaptiveConformalPredictor",
    "GateThresholds",
    "PromotionDecision",
    "evaluate_champion_vs_challenger",
    "run_hpo_sweep",
]
