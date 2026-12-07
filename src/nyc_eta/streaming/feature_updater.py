"""Streaming sliding-window zone congestion aggregator."""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timedelta


class ZoneCongestionAggregator:
    """Tracks rolling 15m/1h/24h pickup volume and ETA velocity per pickup zone."""

    def __init__(self) -> None:
        self._pickups: defaultdict[int, deque[datetime]] = defaultdict(deque)
        self._etas: defaultdict[int, deque[tuple[datetime, float]]] = defaultdict(deque)

    def record_pickup(self, zone: int, ts: datetime) -> None:
        q = self._pickups[zone]
        q.append(ts)
        cutoff = ts - timedelta(hours=24)
        while q and q[0] < cutoff:
            q.popleft()

    def record_completed_eta(self, zone: int, ts: datetime, actual_minutes: float) -> None:
        q = self._etas[zone]
        q.append((ts, float(actual_minutes)))
        cutoff = ts - timedelta(hours=1)
        while q and q[0][0] < cutoff:
            q.popleft()

    def snapshot_features(self, zone: int, now: datetime) -> dict[str, float]:
        q = self._pickups.get(zone, deque())
        c15 = sum(1 for t in q if t >= now - timedelta(minutes=15))
        c1h = sum(1 for t in q if t >= now - timedelta(hours=1))
        c24 = sum(1 for t in q if t >= now - timedelta(hours=24))
        eq = [v for t, v in self._etas.get(zone, deque()) if t >= now - timedelta(hours=1)]
        mean_eta_1h = float(sum(eq) / len(eq)) if eq else 0.0
        return {
            "zone_pickups_15m": float(c15),
            "zone_pickups_1h": float(c1h),
            "zone_pickups_24h": float(c24),
            "zone_mean_eta_1h": mean_eta_1h,
        }
