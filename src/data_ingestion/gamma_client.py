"""Polymarket Gamma API client.

Implements market discovery and metadata endpoints with retry, circuit-breaker,
and structured logging.
"""

from __future__ import annotations

from typing import Any

from common.config import get_config
from common.http_client import ResilientClient
from common.logging import get_logger

logger = get_logger(__name__)


class GammaClient:
    """Async client for the Polymarket Gamma API.

    All methods return raw JSON dicts.  Data normalisation to Pydantic models
    is performed by the ingestion layer to keep this client thin and reusable.
    """

    def __init__(self, base_url: str | None = None) -> None:
        cfg = get_config()
        self._base = str(base_url or cfg.polymarket.gamma_base).rstrip("/")
        self._client: ResilientClient | None = None

    async def __aenter__(self) -> GammaClient:
        self._client = ResilientClient()
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._client is not None:
            await self._client.__aexit__(*exc)
            self._client = None

    async def get_markets(
        self,
        *,
        active: bool | None = None,
        closed: bool | None = None,
        limit: int = 100,
        offset: int = 0,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """Fetch a list of markets with optional filtering."""
        params: dict[str, Any] = {"limit": min(limit, 500), "offset": offset}
        if active is not None:
            params["active"] = str(active).lower()
        if closed is not None:
            params["closed"] = str(closed).lower()
        if cursor:
            params["cursor"] = cursor

        resp = await self._get("/markets", params=params)
        return resp.json()

    async def get_market(self, condition_id: str) -> dict[str, Any]:
        """Fetch a single market by its condition ID."""
        resp = await self._get(f"/markets/{condition_id}")
        return resp.json()

    async def get_events(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Fetch a list of events."""
        params = {"limit": min(limit, 500), "offset": offset}
        resp = await self._get("/events", params=params)
        return resp.json()

    async def get_event(self, event_id: str) -> dict[str, Any]:
        """Fetch a single event by ID."""
        resp = await self._get(f"/events/{event_id}")
        return resp.json()

    async def search(
        self,
        query: str,
        *,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Search markets by text query."""
        params = {"query": query, "limit": min(limit, 100)}
        resp = await self._get("/search", params=params)
        return resp.json()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    async def _get(self, path: str, **kwargs: Any) -> Any:
        if self._client is None:
            raise RuntimeError("Client not opened. Use 'async with'.")
        url = f"{self._base}{path}"
        logger.debug("gamma_request", method="GET", path=path)
        return await self._client.get(url, **kwargs)
