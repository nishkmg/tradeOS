"""Message bus publisher using Redis Streams.

Publishes normalized events to topic streams for downstream consumers.
Uses async Redis client for non-blocking I/O.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from common.logging import get_logger

logger = get_logger(__name__)

STREAMS = {
    "markets.raw": "polytradeos:markets:raw",
    "orderbook.raw": "polytradeos:orderbook:raw",
    "trades.raw": "polytradeos:trades:raw",
    "prices.tick": "polytradeos:prices:tick",
}


@dataclass
class BusEvent:
    """Standardised event envelope for the message bus."""

    source: str
    event_type: str
    payload: dict[str, Any]
    ingest_id: UUID = field(default_factory=uuid4)
    sequence_number: int = 0
    timestamp_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "event_type": self.event_type,
            "payload": json.dumps(self.payload),
            "ingest_id": str(self.ingest_id),
            "sequence_number": self.sequence_number,
            "timestamp_utc": self.timestamp_utc.isoformat(),
        }


class MessageBusPublisher:
    """Async publisher to Redis Streams.

    Skeleton implementation — will be fully wired once ``redis.asyncio`` is
    available in the environment.  For now, events are logged and queued in
    memory.
    """

    def __init__(self) -> None:
        self._queue: list[tuple[str, dict[str, Any]]] = []

    async def publish(self, stream_key: str, event: BusEvent) -> None:
        """Publish an event to a Redis Stream.

        Args:
            stream_key: One of the keys in :data:`STREAMS`.
            event: The event to publish.
        """
        data = event.to_dict()
        logger.debug("bus_publish", stream=stream_key, ingest_id=str(event.ingest_id))
        self._queue.append((stream_key, data))

    async def flush(self) -> None:
        """Flush queued events to Redis (placeholder)."""
        count = len(self._queue)
        logger.info("bus_flush", queued_events=count)
        self._queue.clear()
