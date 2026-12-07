"""Unified offline/online feature store with strict point-in-time parity verification.

Offline historical joins enforce ``feature_timestamp <= request_timestamp``
(via ``pd.merge_asof(..., direction='backward')``), preventing future leakage.
Online lookups read identical materialized feature rows from Redis (or
Fakeredis in CI), and ``verify_training_serving_parity`` asserts
``max_abs_diff < 1e-6`` across all shared feature columns.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

ONLINE_FEATURE_COLS: tuple[str, ...] = (
    "zone_pickups_15m",
    "zone_pickups_1h",
    "zone_pickups_24h",
    "zone_mean_eta_1h",
)


class UnifiedFeatureStore:
    """Point-in-time offline Parquet/DataFrame store + pipelined Redis online store."""

    def __init__(
        self,
        *,
        use_fakeredis: bool = True,
        redis_url: str = "redis://localhost:6379/0",
    ) -> None:
        if use_fakeredis:
            import fakeredis  # noqa: PLC0415

            self.redis_client: Any = fakeredis.FakeRedis(decode_responses=True)
        else:
            import redis  # noqa: PLC0415

            self.redis_client = redis.Redis.from_url(redis_url, decode_responses=True)
        self._offline_df: pd.DataFrame = pd.DataFrame(
            columns=["pickup_zone", "event_timestamp", *ONLINE_FEATURE_COLS]
        )

    def ingest_offline_features(self, df: pd.DataFrame) -> None:
        """Append point-in-time zone feature snapshots to the offline table."""
        required = {"pickup_zone", "event_timestamp", *ONLINE_FEATURE_COLS}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Offline feature table missing columns: {sorted(missing)}")
        clean = df[list(required)].copy()
        clean["pickup_zone"] = clean["pickup_zone"].astype(int)
        clean["event_timestamp"] = pd.to_datetime(clean["event_timestamp"], utc=True).astype(
            "datetime64[ns, UTC]"
        )
        if self._offline_df.empty:
            self._offline_df = clean.sort_values(["event_timestamp", "pickup_zone"]).reset_index(
                drop=True
            )
        else:
            self._offline_df = (
                pd.concat([self._offline_df, clean], ignore_index=True)
                .sort_values(["event_timestamp", "pickup_zone"])
                .reset_index(drop=True)
            )

    def get_historical_features(self, entity_df: pd.DataFrame) -> pd.DataFrame:
        """Strict backward point-in-time join (feature_ts <= request_ts; zero leakage)."""
        ent = entity_df.copy()
        ent["pickup_zone"] = ent["pickup_zone"].astype(int)
        ent["event_timestamp"] = pd.to_datetime(ent["event_timestamp"], utc=True).astype(
            "datetime64[ns, UTC]"
        )
        ent["_row_order"] = np.arange(len(ent))
        ent_sorted = ent.sort_values("event_timestamp")
        feat_sorted = self._offline_df.sort_values("event_timestamp")
        joined = pd.merge_asof(
            ent_sorted,
            feat_sorted,
            on="event_timestamp",
            by="pickup_zone",
            direction="backward",
        )
        for col in ONLINE_FEATURE_COLS:
            joined[col] = joined[col].fillna(0.0).astype(float)
        return joined.sort_values("_row_order").drop(columns=["_row_order"]).reset_index(drop=True)

    def materialize_online(self, as_of: pd.Timestamp | None = None) -> int:
        """Materialize latest feature values up to `as_of` into Redis via pipeline."""
        df = self._offline_df
        if as_of is not None:
            ts_cut = pd.to_datetime(as_of, utc=True)
            df = df[df["event_timestamp"] <= ts_cut]
        if df.empty:
            return 0
        latest = df.sort_values("event_timestamp").groupby("pickup_zone", as_index=False).last()
        pipe = self.redis_client.pipeline()
        for row in latest.to_dict(orient="records"):
            z = int(row["pickup_zone"])
            payload = {col: float(row[col]) for col in ONLINE_FEATURE_COLS}
            pipe.set(f"feast:zone:{z}", json.dumps(payload))
        pipe.execute()
        return len(latest)

    def push_online_features(self, pickup_zone: int, features: dict[str, float]) -> None:
        """Real-time Feast PushSource equivalent updating Redis online state."""
        payload = {col: float(features.get(col, 0.0)) for col in ONLINE_FEATURE_COLS}
        self.redis_client.set(f"feast:zone:{int(pickup_zone)}", json.dumps(payload))

    def get_online_features(self, pickup_zones: Sequence[int]) -> pd.DataFrame:
        """Pipelined low-latency online feature lookup from Redis."""
        keys = [f"feast:zone:{int(z)}" for z in pickup_zones]
        raws = self.redis_client.mget(keys) if keys else []
        rows: list[dict[str, float | int]] = []
        for z, raw in zip(pickup_zones, raws, strict=True):
            vals = json.loads(raw) if raw is not None else {}
            row: dict[str, float | int] = {"pickup_zone": int(z)}
            for col in ONLINE_FEATURE_COLS:
                row[col] = float(vals.get(col, 0.0))
            rows.append(row)
        return pd.DataFrame(rows)


def verify_training_serving_parity(
    store: UnifiedFeatureStore,
    entity_df: pd.DataFrame,
    *,
    as_of: pd.Timestamp,
    atol: float = 1e-6,
) -> dict[str, float | bool]:
    """Assert offline point-in-time features match online Redis features within `atol`."""
    store.materialize_online(as_of=as_of)
    ent = entity_df.copy()
    ent["event_timestamp"] = pd.to_datetime(as_of, utc=True)
    off = store.get_historical_features(ent)
    onl = store.get_online_features(ent["pickup_zone"].tolist())
    max_diff = 0.0
    for col in ONLINE_FEATURE_COLS:
        diff = float(np.max(np.abs(off[col].to_numpy() - onl[col].to_numpy())))
        max_diff = max(max_diff, diff)
    return {"max_abs_diff": max_diff, "parity_ok": bool(max_diff < atol), "atol": atol}
