"""Infrastructure Total Cost of Ownership (TCO) and SLA penalty accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class CostAssumptions:
    """Realistic cloud unit costs for monthly platform TCO accounting."""

    retrain_compute_usd_per_run: float = 4.50
    serving_pods_usd_per_month: float = 180.0
    infra_kafka_redis_mlflow_usd_per_month: float = 240.0
    sla_mae_threshold_min: float = 3.60
    sla_penalty_usd_per_min_excess: float = 650.0


@dataclass(frozen=True, slots=True)
class PolicyCostSummary:
    """Aggregated infrastructure + retraining + SLA error cost over deployment."""

    policy: str
    n_months: int
    n_retrains: int
    mean_mae: float
    retrain_cost_usd: float
    serving_and_infra_usd: float
    sla_penalty_usd: float
    total_cost_usd: float

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def compute_policy_tco(
    policy: str,
    monthly_maes: list[float],
    n_retrains: int,
    *,
    assumptions: CostAssumptions | None = None,
) -> PolicyCostSummary:
    """Compute full 30-month TCO combining infra, retraining, and SLA error penalties."""
    c = assumptions or CostAssumptions()
    n_m = len(monthly_maes)
    retrain_usd = float(n_retrains) * c.retrain_compute_usd_per_run
    infra_usd = float(n_m) * (
        c.serving_pods_usd_per_month + c.infra_kafka_redis_mlflow_usd_per_month
    )
    sla_usd = sum(
        max(0.0, float(m) - c.sla_mae_threshold_min) * c.sla_penalty_usd_per_min_excess
        for m in monthly_maes
    )
    return PolicyCostSummary(
        policy=policy,
        n_months=n_m,
        n_retrains=int(n_retrains),
        mean_mae=float(sum(monthly_maes) / max(n_m, 1)),
        retrain_cost_usd=retrain_usd,
        serving_and_infra_usd=infra_usd,
        sla_penalty_usd=float(sla_usd),
        total_cost_usd=float(retrain_usd + infra_usd + sla_usd),
    )
