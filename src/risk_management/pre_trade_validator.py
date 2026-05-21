"""Pre-trade validator implementing Layer 1 risk checks.

Every trade recommendation must pass synchronous validation before entering
the execution pipeline.  Failures are collected and returned in a
:class:`~common.domain_models.RiskCheckResult`.

Includes:
- 11 validation rules (max size, position limits, exposure, daily loss, drawdown,
  edge, slippage, liquidity, confidence, freshness, duplicate order)
- Safe size calculation
- Manual approval triggers HITL flags for manual approval
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from common.config import get_config
from common.domain_models import (
    PortfolioSnapshot,
    RiskCheckResult,
    TradeRecommendation,
    Order,
)
from common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CheckResult:
    """Result of a single validation rule."""

    passed: bool
    reason: str | None = None


class PreTradeValidator:
    """Synchronous pre-trade validator.

    Validates trade recommendations against position limits, drawdown,
    liquidity, edge, freshness, and duplicate-order constraints.
    """

    def __init__(self) -> None:
        self.cfg = get_config()
        self.risk = self.cfg.risk

    async def validate(
        self,
        recommendation: TradeRecommendation,
        portfolio: PortfolioSnapshot,
        liquidity_score: float = 1.0,
        pending_orders: list[Order] | None = None,
    ) -> RiskCheckResult:
        """Run all validation rules.

        Args:
            recommendation: The trade to evaluate.
            portfolio: Current portfolio snapshot.
            liquidity_score: 0-1 score for target market liquidity.
            pending_orders: List of open/pending orders (for duplicate check).

        Returns:
            RiskCheckResult with approval status.
        """
        checks = [
            self._check_trade_size(recommendation),
            self._check_position_limits(recommendation, portfolio),
            self._check_portfolio_exposure(recommendation, portfolio),
            self._check_daily_loss(portfolio),
            self._check_drawdown(portfolio),
            self._check_edge(recommendation),
            self._check_slippage(recommendation),
            self._check_liquidity(liquidity_score),
            self._check_confidence(recommendation),
            self._check_freshness(recommendation),
            self._check_duplicate_order(recommendation, pending_orders or []),
        ]

        failures = [c for c in checks if not c.passed]
        if failures:
            reason = "; ".join(f.reason for f in failures if f.reason)
            logger.warning(
                "pre_trade_rejected",
                market_id=recommendation.market_id,
                side=recommendation.side,
                reasons=reason,
            )
            return RiskCheckResult(
                approved=False,
                reason=reason,
                adjusted_size=None,
                requires_manual_approval=False,
            )

        adjusted_size = self._calculate_safe_size(recommendation, portfolio)
        requires_manual = recommendation.suggested_size > Decimal(
            str(self.risk.max_position_size_usd)
        ) * Decimal("0.5")

        logger.info(
            "pre_trade_approved",
            market_id=recommendation.market_id,
            side=recommendation.side,
            adjusted_size=str(adjusted_size),
            requires_manual=requires_manual,
        )
        return RiskCheckResult(
            approved=True,
            reason=None,
            adjusted_size=adjusted_size,
            requires_manual_approval=requires_manual,
        )

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_trade_size(self, rec: TradeRecommendation) -> CheckResult:
        max_size = Decimal(str(self.risk.max_position_size_usd))
        if rec.suggested_size > max_size:
            return CheckResult(
                passed=False,
                reason=f"Trade size {rec.suggested_size} > max {max_size}",
            )
        return CheckResult(passed=True)

    def _check_position_limits(
        self, rec: TradeRecommendation, portfolio: PortfolioSnapshot
    ) -> CheckResult:
        """"Fix: removed buggy 2.5x multiplier. Position limit is now direct from config."""
        max_pos = Decimal(str(self.risk.max_position_size_usd))
        current = sum(
            p.size for p in portfolio.positions if p.market_id == rec.market_id
        )
        if current + rec.suggested_size > max_pos:
            return CheckResult(
                passed=False,
                reason=f"Position limit exceeded: {current + rec.suggested_size} > {max_pos}",
            )
        return CheckResult(passed=True)

    def _check_portfolio_exposure(
        self, rec: TradeRecommendation, portfolio: PortfolioSnapshot
    ) -> CheckResult:
        max_exposure = Decimal("100000")
        total = portfolio.total_value_usd + rec.suggested_size
        if total > max_exposure:
            return CheckResult(
                passed=False,
                reason=f"Portfolio exposure {total} > max {max_exposure}",
            )
        return CheckResult(passed=True)

    def _check_daily_loss(self, portfolio: PortfolioSnapshot) -> CheckResult:
        limit = Decimal(str(self.risk.max_daily_loss_usd))
        if portfolio.daily_pnl_usd < -limit:
            return CheckResult(
                passed=False,
                reason=f"Daily loss {-portfolio.daily_pnl_usd} exceeds limit {limit}",
            )
        return CheckResult(passed=True)

    def _check_drawdown(self, portfolio: PortfolioSnapshot) -> CheckResult:
        if portfolio.max_drawdown_pct > self.risk.max_drawdown_pct:
            return CheckResult(
                passed=False,
                reason=f"Drawdown {portfolio.max_drawdown_pct:.2%} exceeds limit {self.risk.max_drawdown_pct:.2%}",
            )
        return CheckResult(passed=True)

    def _check_edge(self, rec: TradeRecommendation) -> CheckResult:
        if rec.edge_bps < self.risk.min_edge_bps:
            return CheckResult(
                passed=False,
                reason=f"Edge {rec.edge_bps} bps < minimum {self.risk.min_edge_bps} bps",
            )
        return CheckResult(passed=True)

    def _check_slippage(self, rec: TradeRecommendation) -> CheckResult:
        if rec.max_slippage_bps > self.risk.max_slippage_bps:
            return CheckResult(
                passed=False,
                reason=f"Slippage {rec.max_slippage_bps} bps > max {self.risk.max_slippage_bps} bps",
            )
        return CheckResult(passed=True)

    def _check_liquidity(self, score: float) -> CheckResult:
        if score < 0.3:
            return CheckResult(
                passed=False,
                reason=f"Liquidity score {score:.2f} < minimum 0.30",
            )
        return CheckResult(passed=True)

    def _check_confidence(self, rec: TradeRecommendation) -> CheckResult:
        if rec.confidence < 0.6:
            return CheckResult(
                passed=False,
                reason=f"Confidence {rec.confidence:.2f} < minimum 0.60",
            )
        return CheckResult(passed=True)

    def _check_freshness(self, rec: TradeRecommendation) -> CheckResult:
        age = datetime.now(timezone.utc) - rec.created_at
        if age > timedelta(minutes=5):
            return CheckResult(
                passed=False,
                reason=f"Signal stale: {age.total_seconds():.0f}s old",
            )
        return CheckResult(passed=True)

    def _check_duplicate_order(
        self, rec: TradeRecommendation, pending_orders: list[Order]
    ) -> CheckResult:
        """Check for existing pending order on same market/side."""
        for order in pending_orders:
            if (
                order.market_id == rec.market_id
                and order.token_id == rec.side
                and order.status in {"pending", "open"}
            ):
                return CheckResult(
                    passed=False,
                    reason=f"Duplicate order exists: {order.id} for {order.market_id}/{order.side}",
                )
        return CheckResult(passed=True)

    def _calculate_safe_size(
        self, rec: TradeRecommendation, portfolio: PortfolioSnapshot
    ) -> Decimal:
        """Reduce size proportionally when near limits."""
        max_size = Decimal(str(self.risk.max_position_size_usd))
        exposure_headroom = Decimal("100000") - portfolio.total_value_usd
        return min(rec.suggested_size, max_size, exposure_headroom)
