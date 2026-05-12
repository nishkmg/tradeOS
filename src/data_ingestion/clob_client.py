"""Polymarket CLOB API client.

Implements all core read endpoints with retry, circuit-breaker, and structured
logging.  Write endpoints (order creation / cancellation) will be added in a
follow-up iteration once authentication signing is finalised.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from common.config import get_config
from common.domain_models import Market, MarketList
from common.http_client import ResilientClient
from common.logging import get_logger

logger = get_logger(__name__)


class ClobClient:
    """Async client for the Polymarket CLOB REST API.

    All methods return validated Pydantic models or raw dicts for endpoints
    whose schema is still stabilising.  Network errors are retried with
    exponential backoff + jitter; persistent failures trip the circuit breaker.
    """

    def __init__(self, base_url: str | None = None) -> None:
        cfg = get_config()
        self._base = str(base_url or cfg.polymarket.clob_base).rstrip("/")
        self._client: ResilientClient | None = None

    async def __aenter__(self) -> ClobClient:
        self._client = ResilientClient()
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._client is not None:
            await self._client.__aexit__(*exc)
            self._client = None

    # ------------------------------------------------------------------
    # Markets
    # ------------------------------------------------------------------
    async def get_markets(
        self,
        *,
        active: bool | None = None,
        closed: bool | None = None,
        limit: int = 100,
        offset: int = 0,
        cursor: str | None = None,
    ) -> MarketList:
        """Fetch a list of markets with optional filtering."""
        params: dict[str, Any] = {"limit": min(limit, 500), "offset": offset}
        if active is not None:
            params["active"] = str(active).lower()
        if closed is not None:
            params["closed"] = str(closed).lower()
        if cursor:
            params["cursor"] = cursor

        resp = await self._get("/markets", params=params)
        data = resp.json()
        markets_raw = data if isinstance(data, list) else data.get("markets", [])
        next_cursor = data.get("next_cursor") if isinstance(data, dict) else None
        count = data.get("count", len(markets_raw)) if isinstance(data, dict) else len(markets_raw)

        markets = [Market.model_validate(m) for m in markets_raw]
        return MarketList(markets=markets, next_cursor=next_cursor, count=count)

    async def get_market(self, market_id: str) -> Market:
        """Fetch a single market by its condition ID."""
        resp = await self._get(f"/markets/{market_id}")
        return Market.model_validate(resp.json())

    # ------------------------------------------------------------------
    # Prices / Orderbook
    # ------------------------------------------------------------------
    async def get_orderbook(self, token_id: str) -> dict[str, Any]:
        """Fetch the current order book for a token.

        Returns the raw JSON dict; a typed model will be added once the exact
        schema is stable.
        """
        resp = await self._get(f"/book/{token_id}")
        return resp.json()

    async def get_prices(self, token_ids: list[str]) -> dict[str, str]:
        """Fetch mid-prices for a batch of token IDs."""
        if not token_ids:
            return {}
        resp = await self._get(
            "/prices",
            params={"tokens": ",".join(token_ids)},
        )
        return resp.json()

    async def get_price(self, token_id: str) -> Decimal:
        """Fetch the current mid-price for a single token."""
        prices = await self.get_prices([token_id])
        raw = prices.get(token_id)
        if raw is None:
            raise ValueError(f"No price returned for token {token_id}")
        return Decimal(raw)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    async def _get(self, path: str, **kwargs: Any) -> Any:
        if self._client is None:
            raise RuntimeError("Client not opened. Use 'async with'.")
        url = f"{self._base}{path}"
        logger.debug("clob_request", method="GET", path=path)
        return await self._client.get(url, **kwargs)
