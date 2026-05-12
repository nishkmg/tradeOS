"""Kill switch and execution mode enforcement.

Provides emergency halt capabilities and gates all trading activity behind
execution mode checks (PAPER / DRY_RUN / LIVE).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from common.config import get_config
from common.logging import get_logger

logger = get_logger(__name__)


class ExecutionMode(str, Enum):
    """Trading execution modes."""

    PAPER = "PAPER"
    DRY_RUN = "DRY_RUN"
    LIVE = "LIVE"


@dataclass
class KillSwitch:
    """Thread-safe (asyncio-safe) kill switch.

    When activated, ALL trading activity is halted immediately.  Recovery
    requires explicit admin action with audit logging.
    """

    _activated: bool = field(default=False, repr=False)
    _reason: str | None = field(default=None, repr=False)

    @property
    def activated(self) -> bool:
        return self._activated

    def activate(self, reason: str) -> None:
        """Activate the kill switch."""
        self._activated = True
        self._reason = reason
        logger.critical("kill_switch_activated", reason=reason)

    def deactivate(self, admin_id: str) -> None:
        """Deactivate the kill switch (requires admin action)."""
        self._activated = False
        logger.critical("kill_switch_deactivated", admin_id=admin_id)

    def check(self) -> None:
        """Raise if the kill switch is active."""
        if self._activated:
            raise RuntimeError(f"Kill switch active: {self._reason}")


class ExecutionModeEnforcer:
    """Enforces execution mode on every trade.

    In PAPER mode, orders are simulated.  In DRY_RUN, orders are built and
    signed but not submitted.  In LIVE, real orders are submitted.
    """

    def __init__(self) -> None:
        self.cfg = get_config()
        self.mode = ExecutionMode(self.cfg.execution_mode)

    def check_mode(self, required: ExecutionMode | None = None) -> None:
        """Verify current mode meets requirement."""
        if required and self.mode != required:
            raise PermissionError(
                f"Execution mode {self.mode.value} does not meet required {required.value}"
            )

    def is_live(self) -> bool:
        return self.mode == ExecutionMode.LIVE

    def is_paper(self) -> bool:
        return self.mode == ExecutionMode.PAPER

    def is_dry_run(self) -> bool:
        return self.mode == ExecutionMode.DRY_RUN
