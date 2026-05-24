"""Comprehensive unit tests for Data Ingestion components.

Covers:
- Rate limiter token bucket mechanics
- API clients (Gamma, Data, CLOB, Bridge)
- WebSocket client (connect, subscribe, handlers, reconnect)
- Normalizers (JSON-encoded arrays, missing fields, edge cases)
- Message bus (in-memory queue, Redis publish)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal

import httpx
import pytest
import respx

from common.domain_models import Market, OutcomeToken
from common.message_bus import BusEvent, MessageBusPublisher, STREAMS
from data_ingestion.bridge_client import BridgeClient
from data_ingestion.clob_client import ClobClient
from data_ingestion.data_api_client import DataApiClient
from data_ingestion.gamma_client import GammaClient
from data_ingestion.normalizers import normalise_gamma_market
from data_ingestion.rate_limiter import RateLimiter, RateLimitConfig, TokenBucket
from data_ingestion.websocket_client import WebSocketClient, _MockWebSocket


# =========================================================================
# Rate Limiter Tests
# =========================================================================


class TestTokenBucket:
    """Test token bucket mechanics."""

    @pytest.mark.asyncio
    async def test_acquire_allowed(self) -> None:
        """Should allow acquisition when tokens available."""
        bucket = TokenBucket(capacity=10, refill_rate=100.0)
        await bucket.acquire(5)
        assert bucket._tokens == pytest.approx(5.0, abs=2.0)

    @pytest.mark.asyncio
    async def test_acquire_waits_when_empty(self) -> None:
        """Should wait when insufficient tokens."""
        bucket = TokenBucket(capacity=5, refill_rate=100.0)
        await bucket.acquire(5)
        import time
        start = time.monotonic()
        await bucket.acquire(5)  # Should wait for refill
        elapsed = time.monotonic() - start
        assert elapsed >= 0.01  # at least some waiting


class TestRateLimiter:
    """Test multi-category rate limiter."""

    @pytest.fixture
    def limiter(self) -> RateLimiter:
        return RateLimiter()

    @pytest.mark.asyncio
    async def test_known_category(self, limiter: RateLimiter) -> None:
        """Should acquire for known categories."""
        await limiter.acquire("gamma_general")
        # Should not raise

    @pytest.mark.asyncio
    async def test_unknown_category(self, limiter: RateLimiter) -> None:
        """Unknown categories should be allowed through."""
        await limiter.acquire("nonexistent_category")
        # Should not raise or block

    @pytest.mark.asyncio
    async def test_custom_limits(self) -> None:
        """Custom limits should override defaults."""
        limits = {
            "custom_api": RateLimitConfig(requests_per_window=100, window_sec=1.0),
        }
        limiter = RateLimiter(limits=limits)
        import time
        start = time.monotonic()
        await limiter.acquire("custom_api")
        assert time.monotonic() - start < 0.5  # should be near-instant


# =========================================================================
# Gamma Client Tests
# =========================================================================


class TestGammaClient:
    @respx.mock
    @pytest.mark.asyncio
    async def test_get_markets(self) -> None:
        route = respx.get("https://gamma-api.polymarket.com/markets").mock(
            return_value=httpx.Response(200, json={"markets": [], "count": 0})
        )
        async with GammaClient() as client:
            data = await client.get_markets()
        assert data["count"] == 0
        assert route.called

    @respx.mock
    @pytest.mark.asyncio
    async def test_get_events(self) -> None:
        route = respx.get("https://gamma-api.polymarket.com/events").mock(
            return_value=httpx.Response(200, json={"events": [], "count": 0})
        )
        async with GammaClient() as client:
            data = await client.get_events()
        assert data["count"] == 0
        assert route.called

    @respx.mock
    @pytest.mark.asyncio
    async def test_search(self) -> None:
        route = respx.get("https://gamma-api.polymarket.com/search").mock(
            return_value=httpx.Response(200, json={"results": []})
        )
        async with GammaClient() as client:
            data = await client.search("bitcoin")
        assert data["results"] == []
        assert route.called

    @respx.mock
    @pytest.mark.asyncio
    async def test_get_market_425_retry(self) -> None:
        """Should handle HTTP 425 (matching engine restart)."""
        route = respx.get(
            "https://gamma-api.polymarket.com/markets/cond-123"
        ).mock(
            return_value=httpx.Response(425, json={"error": "Too Early"})
        )
        async with GammaClient() as client:
            with pytest.raises(Exception):
                await client.get_market("cond-123")


# =========================================================================
# CLOB Client Tests
# =========================================================================


class TestClobClient:
    @respx.mock
    @pytest.mark.asyncio
    async def test_get_orderbook(self) -> None:
        route = respx.get("https://clob.polymarket.com/book/0xtoken").mock(
            return_value=httpx.Response(200, json={"bids": [], "asks": []})
        )
        async with ClobClient() as client:
            data = await client.get_orderbook("0xtoken")
        assert data["bids"] == []
        assert route.called

    @respx.mock
    @pytest.mark.asyncio
    async def test_get_markets(self) -> None:
        route = respx.get("https://clob.polymarket.com/markets").mock(
            return_value=httpx.Response(
                200,
                json=[{
                    "id": "cond-1",
                    "conditionId": "cond-1",
                    "question": "Test?",
                    "outcomes": [{"token_id": "t1", "outcome": "Yes", "price": "0.50"}],
                }],
            )
        )
        async with ClobClient() as client:
            markets = await client.get_markets(active=True)
        assert len(markets.markets) == 1
        assert route.called


# =========================================================================
# Data API Client Tests
# =========================================================================


class TestDataApiClient:
    @respx.mock
    @pytest.mark.asyncio
    async def test_get_positions(self) -> None:
        route = respx.get("https://data-api.polymarket.com/positions").mock(
            return_value=httpx.Response(200, json={"positions": []})
        )
        async with DataApiClient() as client:
            data = await client.get_positions("0xabc")
        assert data["positions"] == []
        assert route.called

    @respx.mock
    @pytest.mark.asyncio
    async def test_get_trades(self) -> None:
        route = respx.get("https://data-api.polymarket.com/trades").mock(
            return_value=httpx.Response(200, json={"trades": []})
        )
        async with DataApiClient() as client:
            data = await client.get_trades("0xabc")
        assert data["trades"] == []
        assert route.called


# =========================================================================
# Bridge Client Tests
# =========================================================================


class TestBridgeClient:
    @respx.mock
    @pytest.mark.asyncio
    async def test_get_balance(self) -> None:
        route = respx.get(
            "https://bridge.polymarket.com/balance/0xabc"
        ).mock(
            return_value=httpx.Response(200, json={"usdc": "1000.00"})
        )
        async with BridgeClient() as client:
            data = await client.get_balance("0xabc")
        assert data["usdc"] == "1000.00"
        assert route.called

    @respx.mock
    @pytest.mark.asyncio
    async def test_get_deposit_address(self) -> None:
        route = respx.get(
            "https://bridge.polymarket.com/address/deposit"
        ).mock(
            return_value=httpx.Response(200, json={"address": "0xdeposit"})
        )
        async with BridgeClient() as client:
            data = await client.get_deposit_address()
        assert data["address"] == "0xdeposit"
        assert route.called


# =========================================================================
# Normalizer Tests
# =========================================================================


class TestNormalizers:
    """Test normalisation of raw API responses."""

    def test_normalise_standard_market(self) -> None:
        """Standard market with structured outcomes."""
        raw = {
            "conditionId": "cond-001",
            "question": "Will it happen?",
            "outcomes": [
                {"token_id": "tok-1", "name": "Yes", "price": "0.65"},
                {"token_id": "tok-2", "name": "No", "price": "0.35"},
            ],
            "volume24hr": "50000",
            "liquidity": "10000",
            "spread": "0.02",
            "active": True,
            "closed": False,
            "endDate": "2025-06-01T00:00:00Z",
            "feeBps": 10,
        }
        market = normalise_gamma_market(raw)
        assert market.id == "cond-001"
        assert len(market.outcomes) == 2
        assert market.outcomes[0].price == Decimal("0.65")
        assert market.status == "active"
        assert market.volume_usd == Decimal("50000")

    def test_normalise_json_encoded_arrays(self) -> None:
        """Handle JSON-encoded string arrays for outcomes/outcomePrices."""
        raw = {
            "conditionId": "cond-002",
            "question": "Test?",
            "outcomes": json.dumps([
                {"token_id": "t1", "name": "Yes", "price": "0.60"},
                {"token_id": "t2", "name": "No", "price": "0.40"},
            ]),
            "volume24hr": "10000",
        }
        market = normalise_gamma_market(raw)
        assert len(market.outcomes) == 2
        assert market.outcomes[0].price == Decimal("0.60")

    def test_normalise_flat_string_outcomes(self) -> None:
        """Handle flat string arrays with separate price arrays."""
        raw = {
            "conditionId": "cond-003",
            "question": "Flat test?",
            "outcomes": json.dumps(["Yes", "No"]),
            "outcomePrices": json.dumps(["0.70", "0.30"]),
            "clobTokenIds": json.dumps(["tok-1", "tok-2"]),
        }
        market = normalise_gamma_market(raw)
        assert len(market.outcomes) == 2
        assert market.outcomes[0].outcome == "Yes"
        assert market.outcomes[0].price == Decimal("0.70")
        assert market.outcomes[0].token_id == "tok-1"

    def test_normalise_missing_outcomes(self) -> None:
        """Missing outcomes should add a fallback outcome token."""
        market = normalise_gamma_market({"conditionId": "cond-004", "question": "?"})
        assert len(market.outcomes) == 1
        assert market.outcomes[0].outcome == "Unknown"
        assert market.outcomes[0].price == Decimal("0.5")

    def test_normalise_missing_fields(self) -> None:
        """Missing numeric fields should default to 0."""
        market = normalise_gamma_market({"conditionId": "cond-005", "question": "?"})
        assert market.volume_usd == Decimal("0")
        assert market.liquidity_usd == Decimal("0")
        assert market.spread == Decimal("0")

    def test_normalise_closed_market(self) -> None:
        """Closed markets should have 'closed' status."""
        raw = {
            "conditionId": "cond-006",
            "question": "Closed?",
            "active": False,
            "closed": True,
        }
        market = normalise_gamma_market(raw)
        assert market.status == "closed"

    def test_normalise_none_timestamps(self) -> None:
        """None timestamps should remain None."""
        market = normalise_gamma_market({"conditionId": "cond-007", "question": "?"})
        assert market.end_date is None
        assert market.created_at is None

    def test_normalise_price_bounds(self) -> None:
        """Prices should be clamped to [0, 1]."""
        raw = {
            "conditionId": "cond-008",
            "question": "Bounds?",
            "outcomes": [
                {"token_id": "t1", "name": "Yes", "price": "1.50"},
                {"token_id": "t2", "name": "No", "price": "-0.50"},
            ],
        }
        market = normalise_gamma_market(raw)
        assert market.outcomes[0].price == Decimal("1")
        assert market.outcomes[1].price == Decimal("0")


# =========================================================================
# Message Bus Tests
# =========================================================================


class TestMessageBus:
    """Test message bus publisher."""

    @pytest.fixture
    def bus(self) -> MessageBusPublisher:
        pub = MessageBusPublisher(redis_url="redis://localhost:6379/0")
        pub._redis_available = False  # Force in-memory mode
        return pub

    @pytest.fixture
    def sample_event(self) -> BusEvent:
        return BusEvent(
            source="test",
            event_type="market_update",
            payload={"market_id": "cond-001", "price": 0.65},
        )

    @pytest.mark.asyncio
    async def test_publish_in_memory(self, bus, sample_event) -> None:
        """Should queue events in memory when no Redis."""
        await bus.publish("markets.raw", sample_event)
        assert len(bus._queue) == 1

    @pytest.mark.asyncio
    async def test_invalid_stream_key(self, bus, sample_event) -> None:
        """Invalid stream key should raise ValueError."""
        with pytest.raises(ValueError):
            await bus.publish("nonexistent", sample_event)

    @pytest.mark.asyncio
    async def test_flush_in_memory(self, bus, sample_event) -> None:
        """Flush should clear queue."""
        await bus.publish("markets.raw", sample_event)
        await bus.publish("orderbook.raw", sample_event)
        flushed = await bus.flush()
        assert flushed == 0  # No Redis, all discarded
        assert len(bus._queue) == 0

    def test_bus_event_to_dict(self) -> None:
        """BusEvent should serialise correctly."""
        event = BusEvent(
            source="test",
            event_type="test_event",
            payload={"key": "value"},
        )
        d = event.to_dict()
        assert d["source"] == "test"
        assert d["event_type"] == "test_event"
        assert "ingest_id" in d
        assert "timestamp_utc" in d

    def test_bus_event_auto_fields(self) -> None:
        """BusEvent should auto-generate ID and timestamp."""
        event = BusEvent(source="a", event_type="b", payload={})
        assert event.ingest_id is not None
        assert event.timestamp_utc is not None


# =========================================================================
# WebSocket Client Tests
# =========================================================================


class TestWebSocketClient:
    """Test WebSocket client with mock connection."""

    @pytest.fixture
    def ws_client(self):
        client = WebSocketClient()
        client._ws_library = None
        return client

    @pytest.mark.asyncio
    async def test_register_handler(self, ws_client) -> None:
        """Should register handlers by event type."""
        async def handler(msg):
            pass
        ws_client.register_handler("tick", handler)
        assert "tick" in ws_client._handlers
        assert len(ws_client._handlers["tick"]) == 1

    @pytest.mark.asyncio
    async def test_unregister_handler(self, ws_client) -> None:
        """Should unregister specific handler."""
        async def handler1(msg):
            pass
        async def handler2(msg):
            pass
        ws_client.register_handler("tick", handler1)
        ws_client.register_handler("tick", handler2)
        ws_client.unregister_handler("tick", handler1)
        assert len(ws_client._handlers["tick"]) == 1
        assert ws_client._handlers["tick"][0] == handler2

    @pytest.mark.asyncio
    async def test_unregister_all_handlers(self, ws_client) -> None:
        """Should remove all handlers for event type."""
        async def handler(msg):
            pass
        ws_client.register_handler("tick", handler)
        ws_client.unregister_handler("tick")
        assert len(ws_client._handlers["tick"]) == 0

    @pytest.mark.asyncio
    async def test_subscribe(self, ws_client) -> None:
        """Subscribe should send subscription message."""
        await ws_client.connect()
        await ws_client.subscribe(["tok-1", "tok-2"])
        # Mock should have recorded the send
        assert ws_client._ws is not None

    @pytest.mark.asyncio
    async def test_disconnect(self, ws_client) -> None:
        """Disconnect should clean up."""
        await ws_client.connect()
        assert ws_client._connected
        await ws_client.disconnect()
        assert not ws_client._connected

    @pytest.mark.asyncio
    async def test_reconnect_on_failure(self, ws_client) -> None:
        """Should attempt reconnect on failure."""
        ws_client.max_reconnect_attempts = 2
        ws_client.reconnect_base_sec = 0.01

        # Make _do_connect always fail to trigger reconnect loop
        async def _failing_connect():
            raise ConnectionError("Mock connection failure")
        ws_client._do_connect = _failing_connect

        with pytest.raises(RuntimeError):
            await ws_client.connect()

    @pytest.mark.asyncio
    async def test_context_manager(self, ws_client) -> None:
        """Context manager should connect and disconnect."""
        async with ws_client:
            assert ws_client._connected
        assert not ws_client._connected