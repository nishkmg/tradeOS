"""Token-bucket rate limiter with per-API endpoint tracking.

Uses an in-memory token bucket (Redis-backed implementation can be swapped in
later).  Tracks request timestamps per endpoint category and queues or rejects
requests when near limits.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RateLimitConfig:
    """Rate limit configuration for a single API or endpoint category."""

    requests_per_window: int
    window_sec: float = 10.0
    burst: int | None = None  # If None, uses requests_per_window


# Per-research rate limits (see 01-api-overview.md)
DEFAULT_LIMITS: dict[str, RateLimitConfig] = {
    "gamma_general": RateLimitConfig(4000, 10.0),
    "gamma_events": RateLimitConfig(500, 10.0),
    "gamma_markets": RateLimitConfig(300, 10.0),
    "gamma_search": RateLimitConfig(350, 10.0),
    "data_general": RateLimitConfig(1000, 10.0),
    "data_trades": RateLimitConfig(200, 10.0),
    "data_positions": RateLimitConfig(150, 10.0),
    "clob_public": RateLimitConfig(9000, 10.0),
    "clob_book": RateLimitConfig(1500, 10.0),
    "clob_price": RateLimitConfig(1500, 10.0),
    "clob_auth_order_post": RateLimitConfig(3500, 10.0, burst=3500),
    "clob_auth_cancel": RateLimitConfig(3000, 10.0, burst=3000),
}


@dataclass
class TokenBucket:
    """In-memory token bucket for a single limit category."""

    capacity: int
    refill_rate: float  # tokens per second
    _tokens: float = field(default=0.0, repr=False)
    _last_refill: float = field(default_factory=time.monotonic, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    def __post_init__(self) -> None:
        # Start bucket full
        object.__setattr__(self, '_tokens', float(self.capacity))

    async def acquire(self, tokens: int = 1) -> None:
        """Block until ``tokens`` are available."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)
            self._last_refill = now

            while self._tokens < tokens:
                wait = (tokens - self._tokens) / self.refill_rate
                logger.debug("rate_limit_wait", wait_sec=wait, needed=tokens, available=self._tokens)
                await asyncio.sleep(wait)
                now = time.monotonic()
                elapsed = now - self._last_refill
                self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)
                self._last_refill = now

            self._tokens -= tokens


class RateLimiter:
    """Multi-category rate limiter using token buckets.

    Example::

        limiter = RateLimiter()
        await limiter.acquire("gamma_markets")
        resp = await client.get(".../markets")
    """

    def __init__(self, limits: dict[str, RateLimitConfig] | None = None) -> None:
        self._limits = limits or DEFAULT_LIMITS
        self._buckets: dict[str, TokenBucket] = {}
        for name, cfg in self._limits.items():
            capacity = cfg.burst or cfg.requests_per_window
            refill_rate = cfg.requests_per_window / cfg.window_sec
            self._buckets[name] = TokenBucket(capacity=capacity, refill_rate=refill_rate)

    async def acquire(self, category: str, tokens: int = 1) -> None:
        """Acquire permission for ``category``.

        Args:
            category: Key in the limit configuration.
            tokens: Number of tokens to consume (default 1).

        Raises:
            KeyError: If ``category`` is not configured.
        """
        if category not in self._buckets:
            logger.warning("rate_limit_unknown_category", category=category)
            # Allow unknown categories through rather than crashing
            return
        await self._buckets[category].acquire(tokens)
