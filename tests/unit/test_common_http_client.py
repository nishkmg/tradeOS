"""Unit tests for the resilient HTTP client, retry logic, and circuit breaker."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx
from tenacity import RetryError

from common.http_client import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
    ResilientClient,
    RetryPolicy,
)


class TestRetryPolicy:
    def test_default_values(self) -> None:
        rp = RetryPolicy()
        assert rp.max_attempts == 3
        assert rp.base_delay_sec == 1.0
        assert rp.jitter is True

    def test_tenacity_kwargs(self) -> None:
        rp = RetryPolicy(max_attempts=5)
        kwargs = rp.as_tenacity_kwargs()
        assert "stop" in kwargs
        assert "wait" in kwargs
        assert "retry" in kwargs


class TestCircuitBreaker:
    def test_initial_state_closed(self) -> None:
        cb = CircuitBreaker()
        assert cb.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_trips_after_threshold(self) -> None:
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout_sec=10)
        with pytest.raises(RuntimeError):
            async with cb.call():
                raise RuntimeError("fail 1")
        assert cb.state == CircuitState.CLOSED
        with pytest.raises(RuntimeError):
            async with cb.call():
                raise RuntimeError("fail 2")
        assert cb.state == CircuitState.OPEN

    @pytest.mark.asyncio
    async def test_open_raises_immediately(self) -> None:
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout_sec=10)
        with pytest.raises(RuntimeError):
            async with cb.call():
                raise RuntimeError("boom")
        with pytest.raises(CircuitOpenError):
            async with cb.call():
                pass

    @pytest.mark.asyncio
    async def test_half_open_after_timeout(self) -> None:
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout_sec=0.1)
        with pytest.raises(RuntimeError):
            async with cb.call():
                raise RuntimeError("boom")
        await asyncio.sleep(0.15)
        # Access internal maybe_transition via call
        try:
            async with cb.call():
                pass
        except CircuitOpenError:
            pytest.fail("Should have transitioned to HALF_OPEN")
        assert cb.state == CircuitState.CLOSED


class TestResilientClient:
    @respx.mock
    @pytest.mark.asyncio
    async def test_get_success(self) -> None:
        route = respx.get("https://example.com/data").mock(
            return_value=httpx.Response(200, json={"ok": True})
        )
        async with ResilientClient() as client:
            resp = await client.get("https://example.com/data")
        assert resp.status_code == 200
        assert resp.json()["ok"] is True
        assert route.called

    @respx.mock
    @pytest.mark.asyncio
    async def test_get_500_retries_then_raises(self) -> None:
        route = respx.get("https://example.com/fail").mock(
            return_value=httpx.Response(500)
        )
        async with ResilientClient(
            retry_policy=RetryPolicy(max_attempts=2, base_delay_sec=0.01)
        ) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await client.get("https://example.com/fail")
        assert route.call_count == 2

    @respx.mock
    @pytest.mark.asyncio
    async def test_network_error_retries(self) -> None:
        route = respx.get("https://example.com/neterr")
        route.side_effect = httpx.ConnectError("nope")
        async with ResilientClient(
            retry_policy=RetryPolicy(max_attempts=2, base_delay_sec=0.01)
        ) as client:
            with pytest.raises(httpx.ConnectError):
                await client.get("https://example.com/neterr")
        assert route.call_count == 2

    @pytest.mark.asyncio
    async def test_client_not_opened(self) -> None:
        client = ResilientClient()
        with pytest.raises(RuntimeError, match="not opened"):
            await client.get("https://example.com")
