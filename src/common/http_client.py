"""Resilient HTTP helpers with retry, timeout, and circuit-breaker semantics.

All outbound calls to Polymarket (or any external service) should use
:class:`ResilientClient` to guarantee backoff, jitter, and graceful degradation.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, AsyncIterator

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from common.config import get_config
from common.logging import get_logger

logger = get_logger(__name__)


class CircuitState(Enum):
    """Finite states for the circuit breaker pattern."""

    CLOSED = auto()      # Normal operation
    OPEN = auto()        # Failing fast
    HALF_OPEN = auto()   # Probing after cooldown


@dataclass(frozen=True)
class RetryPolicy:
    """Immutable retry configuration."""

    max_attempts: int = 3
    base_delay_sec: float = 1.0
    max_delay_sec: float = 60.0
    jitter: bool = True
    exceptions: tuple[type[BaseException], ...] = (
        httpx.NetworkError,
        httpx.TimeoutException,
        httpx.HTTPStatusError,
    )

    def as_tenacity_kwargs(self) -> dict[str, Any]:
        """Return kwargs compatible with ``tenacity.retry``."""
        return {
            "stop": stop_after_attempt(self.max_attempts),
            "wait": wait_exponential_jitter(
                initial=self.base_delay_sec,
                max=self.max_delay_sec,
                exp_base=2,
            ),
            "retry": retry_if_exception_type(self.exceptions),
            "reraise": True,
        }


@dataclass
class CircuitBreaker:
    """Asyncio-safe circuit breaker.

    Tracks consecutive failures and transitions between *closed*, *open*, and
    *half-open* states.  When open, all calls fail immediately with
    :exc:`CircuitOpenError`.
    """

    failure_threshold: int = 5
    recovery_timeout_sec: float = 30.0
    _state: CircuitState = field(default=CircuitState.CLOSED, repr=False)
    _failures: int = field(default=0, repr=False)
    _last_failure_time: float | None = field(default=None, repr=False)

    @property
    def state(self) -> CircuitState:
        return self._state

    def _trip(self) -> None:
        self._state = CircuitState.OPEN
        self._last_failure_time = asyncio.get_event_loop().time()
        logger.warning(
            "circuit_breaker_tripped",
            threshold=self.failure_threshold,
            recovery_sec=self.recovery_timeout_sec,
        )

    def _reset(self) -> None:
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._last_failure_time = None
        logger.info("circuit_breaker_reset")

    def _maybe_transition(self) -> None:
        if self._state == CircuitState.OPEN:
            assert self._last_failure_time is not None
            elapsed = asyncio.get_event_loop().time() - self._last_failure_time
            if elapsed >= self.recovery_timeout_sec:
                self._state = CircuitState.HALF_OPEN
                logger.info("circuit_breaker_half_open")

    def record_success(self) -> None:
        self._failures = 0
        if self._state == CircuitState.HALF_OPEN:
            self._reset()

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._trip()

    @asynccontextmanager
    async def call(self) -> AsyncIterator[None]:
        """Context manager that enforces circuit-breaker semantics."""
        self._maybe_transition()
        if self._state == CircuitState.OPEN:
            raise CircuitOpenError("Circuit breaker is OPEN")
        try:
            yield
            self.record_success()
        except BaseException:
            self.record_failure()
            raise


class CircuitOpenError(Exception):
    """Raised when the circuit breaker is open."""


@dataclass
class ResilientClient:
    """Async HTTP client wrapper with retry and circuit-breaker policies.

    Example::

        async with ResilientClient() as client:
            resp = await client.get("https://clob.polymarket.com/markets")
    """

    timeout_sec: float | None = None
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    circuit_breaker: CircuitBreaker = field(default_factory=CircuitBreaker)
    _client: httpx.AsyncClient | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        cfg = get_config()
        self.timeout_sec = self.timeout_sec or cfg.default_timeout_sec
        if not self.retry_policy.max_attempts:
            self.retry_policy = RetryPolicy(
                max_attempts=cfg.default_max_retries,
                base_delay_sec=cfg.default_backoff_base_sec,
            )

    async def _request(
        self,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> httpx.Response:
        """Execute an HTTP request with retry and circuit-breaker guards."""
        if self._client is None:
            raise RuntimeError("Client not opened. Use async context manager.")

        async with self.circuit_breaker.call():
            @retry(**self.retry_policy.as_tenacity_kwargs())
            async def _do() -> httpx.Response:
                logger.debug(
                    "http_request",
                    method=method,
                    url=url,
                    attempt="pending",
                )
                resp = await self._client.request(
                    method,
                    url,
                    timeout=self.timeout_sec,
                    **kwargs,
                )
                resp.raise_for_status()
                return resp

            return await _do()

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self._request("GET", url, **kwargs)

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self._request("POST", url, **kwargs)

    async def put(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self._request("PUT", url, **kwargs)

    async def delete(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self._request("DELETE", url, **kwargs)

    async def __aenter__(self) -> ResilientClient:
        self._client = httpx.AsyncClient(
            http2=True,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
