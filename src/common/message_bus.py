"""Message bus publisher using Redis Streams.

Publishes normalized events to topic streams for downstream consumers
(monitoring, assessment, prediction, execution).  Uses async Redis client
for non-blocking I/O with automatic reconnection.

Falls back to in-memory queuing if Redis is unavailable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from common.logging import get_logger

logger = get_logger(__name__)

# Event stream keys
STREAMS = {
    "markets.raw": "polytradeos:markets:raw",
    "orderbook.raw": "polytradeos:orderbook:raw",
    "trades.raw": "polytradeos:trades:raw",
    "prices.tick": "polytradeos:prices:tick",
    "user.positions": "polytradeos:user:positions",
    "user.orders": "polytradeos:user:orders",
    "risk.alerts": "polytradeos:risk:alerts",
    "system.health": "polytradeos:system:health",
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
            "payload": json.dumps(self.payload, default=str),
            "ingest_id": str(self.ingest_id),
            "sequence_number": self.sequence_number,
            "timestamp_utc": self.timestamp_utc.isoformat(),
        }


class MessageBusPublisher:
    """Async publisher to Redis Streams.

    Uses ``redis.asyncio`` when available, falling back to in-memory queuing.

    Usage::

        bus = MessageBusPublisher(redis_url="redis://localhost:6379/0")
        await bus.connect()
        event = BusEvent(source="gamma", event_type="market_update", payload={...})
        await bus.publish("markets.raw", event)
        await bus.disconnect()
    """

    def __init__(self, redis_url: str | None = None) -> None:
        self.redis_url = redis_url or "redis://localhost:6379/0"
        self._redis: Any = None
        self._connected = False
        self._queue: list[tuple[str, dict[str, Any]]] = []
        self._redis_available = False
        self._check_redis()

    def _check_redis(self) -> None:
        """Check if redis.asyncio is available."""
        try:
            import redis.asyncio  # noqa: F401
            self._redis_available = True
        except ImportError:
            self._redis_available = False
            logger.warning("redis.asyncio not installed, using in-memory queue")

    async def connect(self) -> None:
        """Establish Redis connection (if available)."""
        if not self._redis_available:
            logger.info("bus_in_memory_mode")
            return
        try:
            import redis.asyncio as aioredis
            self._redis = aioredis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
            )
            await self._redis.ping()
            self._connected = True
            logger.info("bus_redis_connected", url=self.redis_url)
        except Exception as exc:
            logger.warning("bus_redis_connect_failed", error=str(exc))
            self._redis = None
            self._connected = False

    async def publish(self, stream_key: str, event: BusEvent) -> None:
        """Publish an event to a Redis Stream.

        Args:
            stream_key: One of the keys in :data:`STREAMS`.
            event: The event to publish.

        Raises:
            ValueError: If ``stream_key`` is not in :data:`STREAMS`.
        """
        if stream_key not in STREAMS:
            raise ValueError(
                f"Unknown stream key: {stream_key}. "
                f"Valid keys: {list(STREAMS.keys())}"
            )

        data = event.to_dict()
        redis_key = STREAMS[stream_key]

        if self._connected and self._redis:
            try:
                await self._redis.xadd(redis_key, data, maxlen=10000)
                logger.debug("bus_publish_redis", stream=redis_key)
                return
            except Exception as exc:
                logger.warning("bus_redis_publish_failed", error=str(exc))

        # Fallback: queue in memory
        self._queue.append((redis_key, data))
        logger.debug("bus_publish_queued", stream=redis_key, queue_size=len(self._queue))

    async def flush(self) -> int:
        """Flush queued events to Redis.

        Returns:
            Number of events successfully flushed.
        """
        if not self._connected or not self._redis or not self._queue:
            count = len(self._queue)
            self._queue.clear()
            logger.info("bus_flush_discarded", events=count)
            return 0

        flushed = 0
        failed: list[tuple[str, dict[str, Any]]] = []
        for stream_key, data in self._queue:
            try:
                await self._redis.xadd(stream_key, data, maxlen=10000)
                flushed += 1
            except Exception:
                failed.append((stream_key, data))

        self._queue = failed
        logger.info("bus_flush", flushed=flushed, remaining=len(failed))
        return flushed

    async def disconnect(self) -> None:
        """Close the Redis connection."""
        if self._redis:
            try:
                await self._redis.close()
            except Exception:
                pass
            self._redis = None
        self._connected = False
        logger.info("bus_disconnected")

    async def __aenter__(self) -> MessageBusPublisher:
        await self.connect()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.disconnect()
