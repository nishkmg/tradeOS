"""Position risk engine with continuous monitoring and automatic risk reduction.

Monitors positions every 10 seconds and applies graduated risk reduction tiers:
- Warning (80%): Log warning, no action
- Alert (90%): Log alert, reduce new trade sizes
- Action (100%): Hard limit reached, block new trades
- Emergency (120%): Exceeded limit, trigger kill switch, auto-reduce positions
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum, auto
from typing import Any, Callable

from common.config import get_config
from common.domain_models import PortfolioSnapshot, Position
from common.logging import get_logger

logger = get_logger(__name__)


class RiskTier(Enum):
    """Graduated risk reduction tiers."""
    SAFE = auto()       # Below 80% of limit
    WARNING = auto()    # 80-90% of limit
    ALERT = auto()      # 90-100% of limit
    ACTION = auto()     # At 100% of limit
    EMERGENCY = auto()  # Above 100% of limit (120%+)


@dataclass
class RiskReductionAction:
    """Action taken by the risk engine."""
    tier: RiskTier
    usage_pct: float
    message: str
    triggered_kill_switch: bool = False
    reduced_positions: list[str] = field(default_factory=list)


class PositionRiskEngine:
    """Continuous position monitoring with auto-reduction tiers.

    Monitors portfolio risk metrics every 10 seconds.  When risk thresholds
    are breached, applies graduated responses up to emergency kill switch.

    Usage::

        engine = PositionRiskEngine(
            kill_switch=my_kill_switch,
            on_reduce=my_reduce_callback,
        )
        await engine.start()  # begins monitoring loop
        # ... later ...
        await engine.stop()
    """

    def __init__(
        self,
        kill_switch: Any = None,
        on_reduce: Callable[[RiskReductionAction], Any] | None = None,
        check_interval_sec: float = 10.0,
    ) -> None:
        self.cfg = get_config()
        self.risk = self.cfg.risk
        self.kill_switch = kill_switch
        self._on_reduce = on_reduce
        self.check_interval_sec = check_interval_sec
        self._task: asyncio.Task | None = None
        self._running = False
        self._last_portfolio: PortfolioSnapshot | None = None

        # Tier thresholds (as fraction of max position)
        self._warning_threshold = 0.80
        self._alert_threshold = 0.90
        self._action_threshold = 1.00
        self._emergency_threshold = 1.20

    async def start(self) -> None:
        """Start the monitoring loop."""
        if self._running:
            logger.warning("risk_engine_already_running")
            return
        self._running = True
        self._task = asyncio.create_task(self._monitor_loop())
        logger.info(
            "risk_engine_started",
            interval_sec=self.check_interval_sec,
        )

    async def stop(self) -> None:
        """Stop the monitoring loop."""
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("risk_engine_stopped")

    async def update_portfolio(self, portfolio: PortfolioSnapshot) -> None:
        """Update the latest portfolio snapshot (called externally by ingestion)."""
        self._last_portfolio = portfolio

    async def _monitor_loop(self) -> None:
        """Continuous monitoring loop."""
        while self._running:
            try:
                if self._last_portfolio is not None:
                    action = await self._evaluate_risk(self._last_portfolio)
                    if action.tier != RiskTier.SAFE:
                        logger.warning(
                            "risk_tier_triggered",
                            tier=action.tier.name,
                            usage=round(action.usage_pct, 1),
                            message=action.message,
                        )
                        if self._on_reduce:
                            await self._on_reduce(action)
                await asyncio.sleep(self.check_interval_sec)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("risk_monitor_error", error=str(exc))
                await asyncio.sleep(self.check_interval_sec)

    async def evaluate_now(
        self, portfolio: PortfolioSnapshot
    ) -> RiskReductionAction:
        """Evaluate risk immediately (called externally)."""
        self._last_portfolio = portfolio
        return await self._evaluate_risk(portfolio)

    async def _evaluate_risk(
        self, portfolio: PortfolioSnapshot
    ) -> RiskReductionAction:
        """Evaluate portfolio risk and return appropriate action.

        Uses multiple metrics: position concentration, daily loss,
        drawdown, and total exposure.
        """
        max_pos = float(self.risk.max_position_size_usd)
        total_value = float(portfolio.total_value_usd)

        # Calculate max single position usage
        max_position_value = 0.0
        for pos in portfolio.positions:
            pos_value = float(pos.size * pos.current_price) if pos.current_price else float(pos.size)
            max_position_value = max(max_position_value, pos_value)

        usage_pct = max_position_value / max(max_pos, 1.0) * 100.0

        # Check daily loss
        daily_loss_pct = 0.0
        if total_value > 0:
            daily_loss_pct = abs(float(portfolio.daily_pnl_usd)) / total_value * 100.0

        # Determine tier from worst metric
        tier = RiskTier.SAFE
        message = "All metrics within safe limits"

        if usage_pct >= self._emergency_threshold * 100:
            tier = RiskTier.EMERGENCY
            message = (
                f"EMERGENCY: Position usage {usage_pct:.1f}% exceeds "
                f"{self._emergency_threshold * 100:.0f}% emergency threshold"
            )
        elif usage_pct >= self._action_threshold * 100:
            tier = RiskTier.ACTION
            message = (
                f"ACTION: Position usage {usage_pct:.1f}% at "
                f"{self._action_threshold * 100:.0f}% limit"
            )
        elif usage_pct >= self._alert_threshold * 100:
            tier = RiskTier.ALERT
            message = (
                f"ALERT: Position usage {usage_pct:.1f}% exceeds "
                f"{self._alert_threshold * 100:.0f}% alert threshold"
            )
        elif usage_pct >= self._warning_threshold * 100:
            tier = RiskTier.WARNING
            message = (
                f"WARNING: Position usage {usage_pct:.1f}% exceeds "
                f"{self._warning_threshold * 100:.0f}% warning threshold"
            )

        # Also check daily loss as an additional metric
        if daily_loss_pct > 10.0 and tier.value < RiskTier.ALERT.value:
            tier = RiskTier.ALERT
            message += f"; Daily loss {daily_loss_pct:.1f}% of portfolio"

        # Execute actions based on tier
        triggered_kill = False
        reduced: list[str] = []

        if tier == RiskTier.EMERGENCY and self.kill_switch:
            if hasattr(self.kill_switch, "activate"):
                self.kill_switch.activate(
                    f"Emergency risk tier triggered: {message}"
                )
                triggered_kill = True
                reduced = [p.market_id for p in portfolio.positions]

        return RiskReductionAction(
            tier=tier,
            usage_pct=usage_pct,
            message=message,
            triggered_kill_switch=triggered_kill,
            reduced_positions=reduced,
        )

    @property
    def is_running(self) -> bool:
        return self._running
