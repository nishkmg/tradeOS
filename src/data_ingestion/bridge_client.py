"""Polymarket Bridge API client.

The Bridge API handles deposit/withdrawal flows and user wallet operations.
Skeleton implementation — will be fully wired once authentication is finalised.
"""

from __future__ import annotations

from typing import Any

from common.config import get_config
from common.http_client import ResilientClient
from common.logging import get_logger

logger = get_logger(__name__)


class BridgeClient:
    """Async client for the Polymarket Bridge API.

    All methods return raw JSON dicts.
    """

    def __init__(self, base_url: str | None = None) -> None:
        cfg = get_config()
        self._base = str(base_url or cfg.polymarket.bridge_base).rstrip("/")
        self._client: ResilientClient | None = None

    async def __aenter__(self) -> BridgeClient:
        self._client = ResilientClient()
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._client is not None:
            await self._client.__aexit__(*exc)
            self._client = None

    async def get_balance(self, address: str) -> dict[str, Any]:
        """Fetch wallet balance (USDC and other tokens)."""
        resp = await self._get(f"/balance/{address}")
        return resp.json()

    async def get_deposit_address(self) -> dict[str, Any]:
        """Fetch the deposit address for the API user."""
        resp = await self._get("/address/deposit")
        return resp.json()

    async def get_withdrawal_status(self, tx_hash: str) -> dict[str, Any]:
        """Check the status of a withdrawal transaction."""
        resp = await self._get(f"/withdrawal/{tx_hash}")
        return resp.json()

    async def _get(self, path: str, **kwargs: Any) -> Any:
        if self._client is None:
            raise RuntimeError("Client not opened. Use 'async with'.")
        url = f"{self._base}{path}"
        logger.debug("bridge_request", method="GET", path=path)
        return await self._client.get(url, **kwargs)
