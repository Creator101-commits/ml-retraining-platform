"""Feast entity, FileSource, PushSource, and FeatureView definitions."""

from datetime import timedelta

try:
    from feast import Entity, FeatureView, Field, FileSource, PushSource
    from feast.types import Float32

    pickup_zone = Entity(name="pickup_zone", join_keys=["pickup_zone"])

    zone_stats_source = FileSource(
        name="zone_congestion_parquet",
        path="data/zone_congestion_features.parquet",
        timestamp_field="event_timestamp",
    )

    zone_stats_push_source = PushSource(
        name="zone_congestion_push",
        batch_source=zone_stats_source,
    )

    zone_congestion_view = FeatureView(
        name="zone_congestion_features",
        entities=[pickup_zone],
        ttl=timedelta(hours=24),
        schema=[
            Field(name="zone_pickups_15m", dtype=Float32),
            Field(name="zone_pickups_1h", dtype=Float32),
            Field(name="zone_pickups_24h", dtype=Float32),
            Field(name="zone_mean_eta_1h", dtype=Float32),
        ],
        online=True,
        source=zone_stats_push_source,
    )
except ImportError:
    # Feast is an optional Linux/cluster extra; offline tests use UnifiedFeatureStore.
    pass
