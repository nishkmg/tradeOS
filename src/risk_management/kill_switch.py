"""Redis-backed distributed kill switch for cross-process safety.

Provides the same interface as the in-memory KillSwitch but persists state
in Redis so that multiple processes share the same kill state.  Falls back
to in-memory mode if Redis is unavailable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from common.config import get_config
from common.logging import get_logger

logger = get_logger(__name__)

REDIS_KEY = "polytradeos:kill_switch"
REDIS_TTL_SEC = 3600  # 1 hour


@dataclass
class RedisKillSwitch:
    """Distributed kill switch using Redis.

    Share the same kill state across multiple processes or nodes.
    Falls back to in-memory mode if Redis is unavailable.

    Usage::

        ks = RedisKillSwitch(redis_url="redis://localhost:6379/0")
        await ks.connect()
        ks.activate("Market crash detected")
        ks.deactivate("admin-123")
        await ks.disconnect()
    """

    redis_url: str | None = None
    _redis: Any = field(default=None, repr=False)
    _connected: bool = field(default=False, repr=False)
    _activated: bool = field(default=False, repr=False)
    _reason: str | None = field(default=None, repr=False)
    _redis_available: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        cfg = get_config()
        self.redis_url = self.redis_url or str(cfg.database.redis_url)
        self._check_redis()

    def _check_redis(self) -> None:
        try:
            import redis.asyncio  # noqa: F401
            self._redis_available = True
        except ImportError:
            self._redis_available = False
            logger.warning("redis.asyncio not available, using in-memory kill switch")

    async def connect(self) -> None:
        if not self._redis_available:
            logger.info("kill_switch_in_memory_mode")
            return
        try:
            import redis.asyncio as aioredis
            self._redis = aioredis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
            )
            await self._redis.ping()
            self._connected = True
            logger.info("kill_switch_redis_connected")
            await self._sync_from_redis()
        except Exception as exc:
            logger.warning("kill_switch_redis_connect_failed", error=str(exc))
            self._redis = None
            self._connected = False

    async def _sync_from_redis(self) -> None:
        if not self._connected or not self._redis:
            return
        try:
            data = await self._redis.get(REDIS_KEY)
            if data:
                state = json.loads(data)
                self._activated = state.get("activated", False)
                self._reason = state.get("reason")
        except Exception:
            pass

    async def _sync_to_redis(self) -> None:
        if not self._connected or not self._redis:
            return
        try:
            state = json.dumps({
                "activated": self._activated,
                "reason": self._reason,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            await self._redis.setex(REDIS_KEY, REDIS_TTL_SEC, state)
        except Exception as exc:
            logger.warning("kill_switch_redis_sync_failed", error=str(exc))

    @property
    def activated(self) -> bool:
        return self._activated

    def activate(self, reason: str) -> None:
        self._activated = True
        self._reason = reason
        logger.critical("kill_switch_activated", reason=reason)
        if self._connected:
            import asyncio
            asyncio.ensure_future(self._sync_to_redis())

    def deactivate(self, admin_id: str) -> None:
        self._activated = False
        self._reason = None
        logger.critical("kill_switch_deactivated", admin_id=admin_id)
        if self._connected:
            import asyncio
            asyncio.ensure_future(self._sync_to_redis())

    def check(self) -> None:
        if self._activated:
            raise RuntimeError(f"Kill switch active: {self._reason}")

    async def disconnect(self) -> None:
        if self._redis:
            try:
                await self._redis.close()
            except Exception:
                pass
            self._redis = None
        self._connected = False

    async def __aenter__(self) -> RedisKillSwitch:
        await self.connect()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.disconnect()


class ExecutionMode:
    """Execution mode constants for the trading system."""

    PAPER = "paper"
    LIVE = "live"
    DRY_RUN = "dry_run"


class ExecutionModeEnforcer:
    """Enforces execution mode gating to prevent accidental live trading."""

    def __init__(self, mode: str | None = None) -> None:
        self._mode = mode or ExecutionMode.PAPER

    def is_paper(self) -> bool:
        return self._mode == ExecutionMode.PAPER

    def is_live(self) -> bool:
        return self._mode == ExecutionMode.LIVE

    def check_mode(self, required: str) -> None:
        """Raise PermissionError if current mode does not match required."""
        if self._mode != required:
            raise PermissionError(
                f"Mode mismatch: current={self._mode}, required={required}"
            )
