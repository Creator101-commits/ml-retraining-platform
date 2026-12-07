"""Canary traffic router, Prometheus metrics registry, and automated SLO rollback controller."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


@dataclass(frozen=True, slots=True)
class CanarySLO:
    """SLO thresholds enforced by the automated canary controller."""

    max_p99_latency_ms: float = 50.0
    max_5xx_rate: float = 0.01
    max_mae_regression_min: float = 0.25
    max_pred_wasserstein: float = 1.50
    promotion_stages: tuple[int, ...] = (10, 25, 50, 100)


@dataclass(frozen=True, slots=True)
class CanaryMetricsSnapshot:
    """Current Prometheus-scraped canary vs champion metrics."""

    canary_p99_ms: float
    canary_5xx_rate: float
    canary_mae: float
    champion_mae: float
    pred_wasserstein: float


@dataclass(frozen=True, slots=True)
class CanaryAction:
    """Controller verdict: promote, hold, or rollback to 0% canary."""

    action: str  # "promote", "complete", "rollback"
    new_weight_pct: int
    violations: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class PlatformMetricsExporter:
    """Prometheus metrics registry tracking serving latency, errors, and drift."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.requests_total = Counter(
            "eta_requests_total",
            "Total ETA prediction requests",
            ["role", "status"],
            registry=self.registry,
        )
        self.latency_ms = Histogram(
            "eta_inference_latency_ms",
            "Inference latency in milliseconds",
            ["role"],
            buckets=(1, 2, 5, 10, 20, 35, 50, 100, 250),
            registry=self.registry,
        )
        self.canary_weight_gauge = Gauge(
            "eta_canary_weight_pct",
            "Current NGINX canary traffic percentage",
            registry=self.registry,
        )
        self.delayed_mae_gauge = Gauge(
            "eta_delayed_label_mae_min",
            "Rolling realized MAE in minutes from delayed dropoffs",
            ["role"],
            registry=self.registry,
        )

    def observe_request(self, role: str, status_code: int, lat_ms: float) -> None:
        self.requests_total.labels(role=role, status=str(status_code)).inc()
        self.latency_ms.labels(role=role).observe(float(lat_ms))


class CanaryController:
    """Promotes canary weights through 10->25->50->100% or auto-rolls back on SLO breach."""

    def __init__(
        self,
        slo: CanarySLO | None = None,
        exporter: PlatformMetricsExporter | None = None,
    ) -> None:
        self.slo = slo or CanarySLO()
        self.exporter = exporter or PlatformMetricsExporter()
        self.stage_idx = 0
        self.current_weight_pct = self.slo.promotion_stages[0]
        self.rolled_back = False
        self.history: list[CanaryAction] = []
        self.exporter.canary_weight_gauge.set(self.current_weight_pct)

    def evaluate_step(self, snap: CanaryMetricsSnapshot) -> CanaryAction:
        violations: list[str] = []
        if snap.canary_p99_ms > self.slo.max_p99_latency_ms:
            violations.append(
                f"p99_latency={snap.canary_p99_ms:.1f}ms > {self.slo.max_p99_latency_ms:.1f}ms"
            )
        if snap.canary_5xx_rate > self.slo.max_5xx_rate:
            violations.append(
                f"5xx_rate={snap.canary_5xx_rate:.4f} > {self.slo.max_5xx_rate:.4f}"
            )
        if snap.canary_mae - snap.champion_mae > self.slo.max_mae_regression_min:
            violations.append(
                f"mae_delta={snap.canary_mae - snap.champion_mae:.3f} > "
                f"{self.slo.max_mae_regression_min:.3f}"
            )
        if snap.pred_wasserstein > self.slo.max_pred_wasserstein:
            violations.append(
                f"pred_wasserstein={snap.pred_wasserstein:.3f} > "
                f"{self.slo.max_pred_wasserstein:.3f}"
            )

        self.exporter.delayed_mae_gauge.labels(role="champion").set(snap.champion_mae)
        self.exporter.delayed_mae_gauge.labels(role="canary").set(snap.canary_mae)

        if violations:
            self.current_weight_pct = 0
            self.rolled_back = True
            self.exporter.canary_weight_gauge.set(0)
            act = CanaryAction(action="rollback", new_weight_pct=0, violations=violations)
            self.history.append(act)
            return act

        if self.stage_idx + 1 < len(self.slo.promotion_stages):
            self.stage_idx += 1
            self.current_weight_pct = self.slo.promotion_stages[self.stage_idx]
            self.exporter.canary_weight_gauge.set(self.current_weight_pct)
            act = CanaryAction(
                action="complete" if self.current_weight_pct == 100 else "promote",
                new_weight_pct=self.current_weight_pct,
                violations=[],
            )
        else:
            act = CanaryAction(
                action="complete", new_weight_pct=self.current_weight_pct, violations=[]
            )
        self.history.append(act)
        return act


def route_traffic(
    n_requests: int, canary_weight_pct: int, *, seed: int = 0
) -> tuple[int, int]:
    """Deterministic weighted canary traffic router returning (n_champion, n_canary)."""
    rng = np.random.default_rng(seed)
    draws = rng.random(n_requests) * 100.0
    n_canary = int(np.sum(draws < float(canary_weight_pct)))
    return n_requests - n_canary, n_canary
