"""Unified Kafka/Redpanda event bus with DLQ routing and deterministic offline mode."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

from pydantic import ValidationError

from nyc_eta.streaming.schemas import TripRequestEvent

TOPIC_RAW = "taxi.trips.raw"
TOPIC_COMPLETED = "taxi.trips.completed"
TOPIC_SCORED = "taxi.predictions.scored"
TOPIC_ALERTS = "taxi.alerts.drift"
TOPIC_DLQ = "taxi.trips.dlq"


class InMemoryKafkaBus:
    """Deterministic in-memory topic broker mirroring Kafka publish/poll semantics."""

    def __init__(self) -> None:
        self.topics: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)

    def produce(self, topic: str, payload: dict[str, Any]) -> None:
        self.topics[topic].append(dict(payload))

    def consume(self, topic: str, *, max_messages: int | None = None) -> list[dict[str, Any]]:
        msgs = self.topics[topic]
        if max_messages is None:
            out = list(msgs)
            self.topics[topic] = []
            return out
        out = msgs[:max_messages]
        self.topics[topic] = msgs[max_messages:]
        return out

    def topic_depth(self, topic: str) -> int:
        return len(self.topics[topic])


class KafkaProducerAdapter:
    """Thin wrapper over confluent_kafka.Producer (falls back to InMemoryKafkaBus)."""

    def __init__(
        self,
        bootstrap_servers: str | None = None,
        *,
        bus: InMemoryKafkaBus | None = None,
    ) -> None:
        self._bus = bus
        self._producer: Any = None
        if bootstrap_servers and bus is None:
            from confluent_kafka import Producer  # noqa: PLC0415

            self._producer = Producer({"bootstrap.servers": bootstrap_servers})
        elif bus is None:
            self._bus = InMemoryKafkaBus()

    def produce(self, topic: str, payload: dict[str, Any]) -> None:
        if self._producer is not None:
            self._producer.produce(topic, json.dumps(payload, default=str).encode("utf-8"))
            self._producer.flush(1.0)
        elif self._bus is not None:
            self._bus.produce(topic, payload)


def ingest_raw_trip_batch(
    raw_messages: Iterable[dict[str, Any]],
    bus: InMemoryKafkaBus,
) -> tuple[list[TripRequestEvent], int]:
    """Validate raw incoming booking payloads; route invalid/leaky rows to DLQ."""
    valid: list[TripRequestEvent] = []
    dlq_count = 0
    for msg in raw_messages:
        try:
            ev = TripRequestEvent.model_validate(msg)
            bus.produce(TOPIC_RAW, ev.model_dump(mode="json"))
            valid.append(ev)
        except ValidationError as exc:
            bus.produce(
                TOPIC_DLQ,
                {"raw": msg, "error": str(exc.errors()[0]["msg"])},
            )
            dlq_count += 1
    return valid, dlq_count


def replay_trips(
    events: Sequence[dict[str, Any]],
    bus: InMemoryKafkaBus,
) -> dict[str, int]:
    """Replay historical trip events through the schema-validated ingestion pipeline."""
    valid, dlq = ingest_raw_trip_batch(events, bus)
    return {"accepted": len(valid), "dlq": dlq}
