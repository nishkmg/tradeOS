"""Unit tests for data ingestion API clients."""

from __future__ import annotations

import httpx
import pytest
import respx

from data_ingestion.clob_client import ClobClient
from data_ingestion.data_api_client import DataApiClient
from data_ingestion.gamma_client import GammaClient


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
    async def test_get_market(self) -> None:
        route = respx.get(
            "https://gamma-api.polymarket.com/markets/cond-123"
        ).mock(return_value=httpx.Response(200, json={"conditionId": "cond-123"}))
        async with GammaClient() as client:
            data = await client.get_market("cond-123")
        assert data["conditionId"] == "cond-123"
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
    async def test_get_prices(self) -> None:
        route = respx.get("https://clob.polymarket.com/prices").mock(
            return_value=httpx.Response(200, json={"0xtoken": "0.55"})
        )
        async with ClobClient() as client:
            data = await client.get_prices(["0xtoken"])
        assert data["0xtoken"] == "0.55"
        assert route.called

    @respx.mock
    @pytest.mark.asyncio
    async def test_get_price(self) -> None:
        route = respx.get("https://clob.polymarket.com/prices").mock(
            return_value=httpx.Response(200, json={"0xtoken": "0.55"})
        )
        async with ClobClient() as client:
            price = await client.get_price("0xtoken")
        assert price == 0.55
        assert route.called
