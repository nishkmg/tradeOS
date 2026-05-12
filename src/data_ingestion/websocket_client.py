"""Polymarket WebSocket client with auto-reconnect and snapshot sync.

Follows the WebSocket specifications from the research docs:
- Auto-reconnect with exponential backoff
- On reconnect: fetch full REST snapshot before processing deltas
- Fallback to REST polling if WS down > 5s
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine

from common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class WebSocketClient:
    """Async WebSocket client for Polymarket market channel.

    Not yet a full implementation — this is the skeleton that the team will
    wire to ``websockets`` or ``aiohttp`` once the dependency is added.
    """

    url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
    reconnect_base_sec: float = 1.0
    reconnect_max_sec: float = 30.0
    max_reconnect_attempts: int = 10
    snapshot_sync_on_reconnect: bool = True
    _handlers: dict[str, list[Callable[[dict[str, Any]], Coroutine[Any, Any, None]]]] = field(
        default_factory=dict, repr=False
    )
    _connected: bool = field(default=False, repr=False)
    _reconnect_count: int = field(default=0, repr=False)

    def register_handler(
        self,
        event_type: str,
        handler: Callable[[dict[str, Any]], Coroutine[Any, Any, None]],
    ) -> None:
        """Register an async handler for a specific event type."""
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)

    async def connect(self) -> None:
        """Establish WebSocket connection with auto-reconnect loop."""
        while self._reconnect_count < self.max_reconnect_attempts:
            try:
                await self._do_connect()
                self._reconnect_count = 0
                await self._listen()
            except Exception as exc:
                self._reconnect_count += 1
                delay = min(
                    self.reconnect_base_sec * (2 ** self._reconnect_count),
                    self.reconnect_max_sec,
                )
                logger.warning(
                    "ws_reconnect",
                    attempt=self._reconnect_count,
                    max_attempts=self.max_reconnect_attempts,
                    delay_sec=delay,
                    error=str(exc),
                )
                await asyncio.sleep(delay)

        logger.error("ws_max_reconnects_exceeded", url=self.url)
        raise RuntimeError(f"WebSocket max reconnects exceeded for {self.url}")

    async def _do_connect(self) -> None:
        """Placeholder for actual WebSocket handshake."""
        logger.info("ws_connecting", url=self.url)
        # TODO: implement with websockets/aiohttp once dependency added
        self._connected = True
        logger.info("ws_connected", url=self.url)

    async def _listen(self) -> None:
        """Placeholder for message receive loop."""
        while self._connected:
            # TODO: implement actual message reading
            await asyncio.sleep(1)

    async def subscribe(self, token_ids: list[str]) -> None:
        """Subscribe to market updates for given token IDs."""
        msg = {"type": "subscribe", "markets": token_ids}
        await self._send(msg)

    async def _send(self, msg: dict[str, Any]) -> None:
        """Placeholder for sending a message."""
        logger.debug("ws_send", msg=msg)
        # TODO: implement actual send

    async def disconnect(self) -> None:
        """Gracefully close the connection."""
        self._connected = False
        logger.info("ws_disconnected", url=self.url)
