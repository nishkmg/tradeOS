"""Polymarket Data API client.

Implements position, trade, and activity endpoints with retry, circuit-breaker,
and structured logging.
"""

from __future__ import annotations

from typing import Any

from common.config import get_config
from common.http_client import ResilientClient
from common.logging import get_logger

logger = get_logger(__name__)


class DataApiClient:
    """Async client for the Polymarket Data API.

    All methods return raw JSON dicts.  Data normalisation to Pydantic models
    is performed by the ingestion layer.
    """

    def __init__(self, base_url: str | None = None) -> None:
        cfg = get_config()
        self._base = str(base_url or cfg.polymarket.data_base).rstrip("/")
        self._client: ResilientClient | None = None

    async def __aenter__(self) -> DataApiClient:
        self._client = ResilientClient()
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._client is not None:
            await self._client.__aexit__(*exc)
            self._client = None

    async def get_positions(
        self,
        address: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Fetch user positions by wallet address."""
        params = {"address": address, "limit": min(limit, 500), "offset": offset}
        resp = await self._get("/positions", params=params)
        return resp.json()

    async def get_trades(
        self,
        address: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Fetch user trade history."""
        params = {"address": address, "limit": min(limit, 500), "offset": offset}
        resp = await self._get("/trades", params=params)
        return resp.json()

    async def get_activity(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Fetch recent platform activity."""
        params = {"limit": min(limit, 500), "offset": offset}
        resp = await self._get("/activity", params=params)
        return resp.json()

    async def get_holders(self, token_id: str) -> dict[str, Any]:
        """Fetch token holder data."""
        resp = await self._get(f"/holders/{token_id}")
        return resp.json()

    async def get_open_interest(self, token_id: str) -> dict[str, Any]:
        """Fetch open interest metrics."""
        resp = await self._get(f"/open-interest/{token_id}")
        return resp.json()

    async def get_leaderboard(self, *, limit: int = 100) -> dict[str, Any]:
        """Fetch leaderboard data."""
        params = {"limit": min(limit, 500)}
        resp = await self._get("/leaderboard", params=params)
        return resp.json()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    async def _get(self, path: str, **kwargs: Any) -> Any:
        if self._client is None:
            raise RuntimeError("Client not opened. Use 'async with'.")
        url = f"{self._base}{path}"
        logger.debug("data_api_request", method="GET", path=path)
        return await self._client.get(url, **kwargs)
