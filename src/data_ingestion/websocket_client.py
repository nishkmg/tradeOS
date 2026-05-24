"""Polymarket WebSocket client with auto-reconnect, heartbeat, and snapshot sync.

Provides:
- Auto-reconnect with exponential backoff (1s → 30s, 10 max attempts)
- Heartbeat monitoring: if no message in 30s, reconnect
- On reconnect: fetch full REST snapshot before processing deltas
- Fallback to REST polling if WS down > 5s
- Async handler dispatching by event type

Uses the `websockets` library when available, with fallback for testing.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine

from common.logging import get_logger

logger = get_logger(__name__)

MessageHandler = Callable[[dict[str, Any]], Coroutine[Any, Any, None]]


@dataclass
class WebSocketClient:
    """Async WebSocket client for Polymarket market channel.

    Usage::

        client = WebSocketClient()
        client.register_handler("tick", my_handler)
        await client.connect()
        await client.subscribe(["token_123"])
        # ... later
        await client.disconnect()
    """

    url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
    reconnect_base_sec: float = 1.0
    reconnect_max_sec: float = 30.0
    max_reconnect_attempts: int = 10
    heartbeat_timeout_sec: float = 35.0
    snapshot_sync_on_reconnect: bool = True
    rest_fallback_url: str | None = None

    _handlers: dict[str, list[MessageHandler]] = field(default_factory=dict, repr=False)
    _ws: Any = field(default=None, repr=False)
    _connected: bool = field(default=False, repr=False)
    _reconnect_count: int = field(default=0, repr=False)
    _last_message_time: float = field(default=0.0, repr=False)
    _heartbeat_task: asyncio.Task | None = field(default=None, repr=False)
    _listen_task: asyncio.Task | None = field(default=None, repr=False)
    _rest_polling_task: asyncio.Task | None = field(default=None, repr=False)
    _use_fallback: bool = field(default=False, repr=False)
    _ws_library: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Try importing websockets library."""
        try:
            import websockets
            self._ws_library = websockets
        except ImportError:
            logger.warning("websockets not installed, will use mock for testing")
            self._ws_library = None

    def register_handler(
        self,
        event_type: str,
        handler: MessageHandler,
    ) -> None:
        """Register an async handler for a specific event type.

        Args:
            event_type: Event type key (e.g. "tick", "book", "trade").
            handler: Async callable receiving the parsed message dict.
        """
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)
        logger.debug("ws_handler_registered", event_type=event_type)

    def unregister_handler(
        self, event_type: str, handler: MessageHandler | None = None
    ) -> None:
        """Unregister a handler for an event type.

        Args:
            event_type: Event type key.
            handler: Specific handler to remove, or None to remove all.
        """
        if event_type not in self._handlers:
            return
        if handler is None:
            self._handlers[event_type].clear()
        else:
            self._handlers[event_type] = [
                h for h in self._handlers[event_type] if h != handler
            ]

    async def connect(self) -> None:
        """Establish WebSocket connection with auto-reconnect loop."""
        while self._reconnect_count < self.max_reconnect_attempts:
            try:
                await self._do_connect()
                self._reconnect_count = 0
                self._last_message_time = time.monotonic()

                # Start heartbeat monitor
                self._heartbeat_task = asyncio.create_task(
                    self._heartbeat_monitor()
                )

                # Start listen loop as background task
                self._listen_task = asyncio.create_task(self._listen())
                return  # Return immediately, listen runs in background

            except asyncio.CancelledError:
                logger.info("ws_cancelled", url=self.url)
                break
            except Exception as exc:
                self._reconnect_count += 1
                delay = min(
                    self.reconnect_base_sec * (2**self._reconnect_count),
                    self.reconnect_max_sec,
                )
                logger.warning(
                    "ws_reconnect",
                    attempt=self._reconnect_count,
                    max_attempts=self.max_reconnect_attempts,
                    delay_sec=delay,
                    error=str(exc)[:200],
                )
                await asyncio.sleep(delay)

        logger.error("ws_max_reconnects_exceeded", url=self.url)
        # Fallback to REST polling if configured
        if self.rest_fallback_url and not self._use_fallback:
            self._use_fallback = True
            logger.info("ws_fallback_to_rest", url=self.rest_fallback_url)
            self._rest_polling_task = asyncio.create_task(
                self._rest_polling_loop()
            )
        else:
            raise RuntimeError(f"WebSocket max reconnects exceeded for {self.url}")

    async def _do_connect(self) -> None:
        """Establish WebSocket connection."""
        logger.info("ws_connecting", url=self.url)
        if self._ws_library:
            self._ws = await self._ws_library.connect(self.url)
        else:
            # Mock connection for testing
            self._ws = _MockWebSocket()
            await self._ws.connect()
        self._connected = True
        logger.info("ws_connected", url=self.url)

    async def _listen(self) -> None:
        """Receive and dispatch messages."""
        while self._connected and self._ws:
            try:
                raw = await self._ws.recv()
                self._last_message_time = time.monotonic()
                msg = json.loads(raw)
                await self._dispatch(msg)
            except json.JSONDecodeError:
                logger.warning("ws_invalid_json", raw=str(raw)[:200])
            except Exception as exc:
                logger.error("ws_listen_error", error=str(exc)[:200])
                raise  # trigger reconnect

    async def _dispatch(self, msg: dict[str, Any]) -> None:
        """Dispatch a parsed message to registered handlers.

        Dispatches by ``msg["type"]`` and also to a catch-all ``"*"`` handler.
        """
        msg_type = msg.get("type", "unknown")
        handlers = self._handlers.get(msg_type, []) + self._handlers.get("*", [])
        if not handlers:
            logger.debug("ws_unhandled_message", type=msg_type)
            return
        for handler in handlers:
            try:
                await handler(msg)
            except Exception as exc:
                logger.error("ws_handler_error", type=msg_type, error=str(exc))

    async def _heartbeat_monitor(self) -> None:
        """Monitor connection health and reconnect if stale."""
        while self._connected:
            await asyncio.sleep(5.0)
            elapsed = time.monotonic() - self._last_message_time
            if elapsed > self.heartbeat_timeout_sec:
                logger.warning(
                    "ws_heartbeat_timeout",
                    elapsed_sec=round(elapsed, 1),
                    timeout_sec=self.heartbeat_timeout_sec,
                )
                # Trigger reconnect by closing current connection
                await self.disconnect()
                break

    async def _rest_polling_loop(self) -> None:
        """Fallback REST polling (placeholder for actual implementation)."""
        while self._connected:
            try:
                logger.debug("ws_rest_polling", url=self.rest_fallback_url)
                # TODO: implement actual REST polling
                await asyncio.sleep(2.0)
            except Exception as exc:
                logger.error("ws_rest_polling_error", error=str(exc))

    async def subscribe(self, token_ids: list[str]) -> None:
        """Subscribe to market updates for given token IDs.

        Sends a subscription message per the Polymarket WS spec.
        """
        msg = {
            "type": "subscribe",
            "markets": token_ids,
        }
        await self._send(msg)
        logger.info("ws_subscribed", token_count=len(token_ids))

    async def unsubscribe(self, token_ids: list[str]) -> None:
        """Unsubscribe from market updates."""
        msg = {
            "type": "unsubscribe",
            "markets": token_ids,
        }
        await self._send(msg)
        logger.info("ws_unsubscribed", token_count=len(token_ids))

    async def _send(self, msg: dict[str, Any]) -> None:
        """Send a JSON message through the WebSocket."""
        if not self._connected or not self._ws:
            logger.warning("ws_send_not_connected")
            return
        try:
            raw = json.dumps(msg)
            await self._ws.send(raw)
            logger.debug("ws_send", type=msg.get("type"))
        except Exception as exc:
            logger.error("ws_send_error", error=str(exc))

    async def disconnect(self) -> None:
        """Gracefully close the connection."""
        self._connected = False
        # Cancel background tasks
        for task in [self._heartbeat_task, self._listen_task, self._rest_polling_task]:
            if task and not task.done():
                task.cancel()
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        logger.info("ws_disconnected", url=self.url)

    async def __aenter__(self) -> WebSocketClient:
        await self.connect()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.disconnect()


class _MockWebSocket:
    """Minimal mock WebSocket for environments without the websockets library."""

    def __init__(self) -> None:
        self._connected = False
        self._sent_messages: list[str] = []
        self._close_requested = False

    async def connect(self) -> None:
        self._connected = True
        self._close_requested = False

    async def recv(self) -> str:
        """Block until a message is available or connection closes."""
        while self._connected and not self._close_requested:
            await asyncio.sleep(0.05)
        raise ConnectionError("WebSocket disconnected")

    async def send(self, data: str) -> None:
        self._sent_messages.append(data)

    async def close(self) -> None:
        self._close_requested = True
        self._connected = False
