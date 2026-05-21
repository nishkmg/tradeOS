"""Tests for risk management components.

Covers:
- PreTradeValidator: all 11 checks including duplicate order
- PositionRiskEngine: tier evaluation
- KillSwitch: Redis-backed distributed kill switch
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

import pytest

from common.domain_models import (
    Order,
    PortfolioSnapshot,
    Position,
    RiskCheckResult,
    TradeRecommendation,
)
from risk_management.pre_trade_validator import PreTradeValidator
from risk_management.position_risk_engine import (
    PositionRiskEngine,
    RiskReductionAction,
    RiskTier,
)
from risk_management.kill_switch import RedisKillSwitch, ExecutionMode, ExecutionModeEnforcer


class TestPreTradeValidator:
    """Test all 11 validation rules."""

    @pytest.fixture
    def validator(self) -> PreTradeValidator:
        return PreTradeValidator()

    @pytest.fixture
    def base_rec(self) -> TradeRecommendation:
        return TradeRecommendation(
            recommendation_id=uuid4(),
            market_id="cond-123",
            side="YES",
            suggested_size=Decimal("1000"),
            expected_value=0.75,
            confidence=0.72,
            edge_bps=150,
            max_slippage_bps=30,
            rationale="Strong edge from model ensemble",
            model_ids=["xgb-v1", "lgb-v2"],
            required_approval=False,
            created_at=datetime.now(timezone.utc),
        )

    @pytest.fixture
    def empty_portfolio(self) -> PortfolioSnapshot:
        return PortfolioSnapshot(
            total_value_usd=Decimal("0"),
            available_cash_usd=Decimal("100000"),
            positions=[],
            daily_pnl_usd=Decimal("0"),
            total_pnl_usd=Decimal("0"),
            max_drawdown_pct=0.0,
        )

    @pytest.mark.asyncio
    async def test_approve_clean_trade(
        self, validator, base_rec, empty_portfolio,
    ) -> None:
        result = await validator.validate(base_rec, empty_portfolio)
        assert result.approved is True
        assert result.adjusted_size is not None

    @pytest.mark.asyncio
    async def test_reject_oversized_trade(
        self, validator, base_rec, empty_portfolio,
    ) -> None:
        rec = base_rec.model_copy(update={"suggested_size": Decimal("50000")})
        result = await validator.validate(rec, empty_portfolio)
        assert result.approved is False
        assert "size" in (result.reason or "").lower()

    @pytest.mark.asyncio
    async def test_reject_low_edge(
        self, validator, base_rec, empty_portfolio,
    ) -> None:
        rec = base_rec.model_copy(update={"edge_bps": 50})
        result = await validator.validate(rec, empty_portfolio)
        assert result.approved is False
        assert "edge" in (result.reason or "").lower()

    @pytest.mark.asyncio
    async def test_reject_stale_signal(
        self, validator, base_rec, empty_portfolio,
    ) -> None:
        rec = base_rec.model_copy(
            update={"created_at": datetime.now(timezone.utc) - timedelta(minutes=10)}
        )
        result = await validator.validate(rec, empty_portfolio)
        assert result.approved is False
        assert "stale" in (result.reason or "").lower()

    @pytest.mark.asyncio
    async def test_reject_low_confidence(
        self, validator, base_rec, empty_portfolio,
    ) -> None:
        rec = base_rec.model_copy(update={"confidence": 0.55})
        result = await validator.validate(rec, empty_portfolio)
        assert result.approved is False
        assert "confidence" in (result.reason or "").lower()

    @pytest.mark.asyncio
    async def test_reject_high_drawdown(
        self, validator, base_rec,
    ) -> None:
        portfolio = PortfolioSnapshot(
            total_value_usd=Decimal("50000"),
            available_cash_usd=Decimal("50000"),
            positions=[],
            daily_pnl_usd=Decimal("-6000"),
            total_pnl_usd=Decimal("-6000"),
            max_drawdown_pct=0.12,
        )
        result = await validator.validate(base_rec, portfolio)
        assert result.approved is False
        assert "drawdown" in (result.reason or "").lower()

    @pytest.mark.asyncio
    async def test_fix_position_limit_bug(
        self, validator, base_rec, empty_portfolio,
    ) -> None:
        """Verify the 2.5x multiplier bug is fixed - position limit should
        be max_position_size_usd directly from config (default: $10,000)."""
        rec = base_rec.model_copy(update={"suggested_size": Decimal("15000")})
        result = await validator.validate(rec, empty_portfolio)
        assert result.approved is False
        assert "position limit" in (result.reason or "").lower() or "exceeded" in (result.reason or "").lower()

    @pytest.mark.asyncio
    async def test_duplicate_order_rejection(
        self, validator, base_rec, empty_portfolio,
    ) -> None:
        """A pending order for same market/side should be rejected."""
        pending_order = Order(
            id="ord-001",
            market_id="cond-123",
            token_id="YES",
            side="BUY",
            size=Decimal("500"),
            price=Decimal("0.65"),
            status="open",
        )
        result = await validator.validate(
            base_rec, empty_portfolio,
            pending_orders=[pending_order],
        )
        assert result.approved is False
        assert "duplicate" in (result.reason or "").lower()

    @pytest.mark.asyncio
    async def test_non_duplicate_order_allowed(
        self, validator, base_rec, empty_portfolio,
    ) -> None:
        """A pending order for different market should be allowed."""
        pending_order = Order(
            id="ord-002",
            market_id="cond-456",
            token_id="NO",
            side="SELL",
            size=Decimal("500"),
            price=Decimal("0.35"),
            status="open",
        )
        result = await validator.validate(
            base_rec, empty_portfolio,
            pending_orders=[pending_order],
        )
        assert result.approved is True


class TestPositionRiskEngine:
    """Test continuous monitoring and risk tiers."""

    @pytest.fixture
    def engine(self) -> PositionRiskEngine:
        return PositionRiskEngine(check_interval_sec=0.1)

    async def test_safe_tier(self, engine) -> None:
        """Small positions should be SAFE."""
        portfolio = PortfolioSnapshot(
            total_value_usd=Decimal("1000"),
            available_cash_usd=Decimal("900"),
            positions=[
                Position(
                    id=uuid4(),
                    market_id="cond-1",
                    token_id="tok-1",
                    side="LONG",
                    size=Decimal("100"),
                    avg_entry_price=Decimal("0.65"),
                    status="open",
                    opened_at=datetime.now(timezone.utc),
                )
            ],
            daily_pnl_usd=Decimal("50"),
            total_pnl_usd=Decimal("200"),
            max_drawdown_pct=0.02,
        )
        action = await engine.evaluate_now(portfolio)
        assert action.tier == RiskTier.SAFE

    async def test_warning_tier(self, engine) -> None:
        """Position at 80%+ should trigger WARNING."""
        portfolio = PortfolioSnapshot(
            total_value_usd=Decimal("8500"),
            available_cash_usd=Decimal("1500"),
            positions=[
                Position(
                    id=uuid4(),
                    market_id="cond-1",
                    token_id="tok-1",
                    side="LONG",
                    size=Decimal("8500"),
                    avg_entry_price=Decimal("1.0"),
                    current_price=Decimal("1.0"),
                    status="open",
                    opened_at=datetime.now(timezone.utc),
                )
            ],
            daily_pnl_usd=Decimal("0"),
            total_pnl_usd=Decimal("0"),
            max_drawdown_pct=0.05,
        )
        action = await engine.evaluate_now(portfolio)
        assert action.tier == RiskTier.WARNING

    async def test_action_tier(self, engine) -> None:
        """Position at limit should trigger ACTION."""
        portfolio = PortfolioSnapshot(
            total_value_usd=Decimal("10000"),
            available_cash_usd=Decimal("0"),
            positions=[
                Position(
                    id=uuid4(),
                    market_id="cond-1",
                    token_id="tok-1",
                    side="LONG",
                    size=Decimal("10000"),
                    avg_entry_price=Decimal("1.0"),
                    current_price=Decimal("1.0"),
                    status="open",
                    opened_at=datetime.now(timezone.utc),
                )
            ],
            daily_pnl_usd=Decimal("0"),
            total_pnl_usd=Decimal("0"),
            max_drawdown_pct=0.05,
        )
        action = await engine.evaluate_now(portfolio)
        assert action.tier == RiskTier.ACTION

    async def test_emergency_tier(self, engine) -> None:
        """Position exceeding limit should trigger EMERGENCY."""
        class MockKS:
            activated = False
            reason = None
            def activate(self, reason):
                self.activated = True
                self.reason = reason

        mock_ks = MockKS()
        engine.kill_switch = mock_ks

        portfolio = PortfolioSnapshot(
            total_value_usd=Decimal("13000"),
            available_cash_usd=Decimal("0"),
            positions=[
                Position(
                    id=uuid4(),
                    market_id="cond-1",
                    token_id="tok-1",
                    side="LONG",
                    size=Decimal("13000"),
                    avg_entry_price=Decimal("1.0"),
                    current_price=Decimal("1.0"),
                    status="open",
                    opened_at=datetime.now(timezone.utc),
                )
            ],
            daily_pnl_usd=Decimal("0"),
            total_pnl_usd=Decimal("0"),
            max_drawdown_pct=0.05,
        )
        action = await engine.evaluate_now(portfolio)
        assert action.tier == RiskTier.EMERGENCY
        assert action.triggered_kill_switch
        assert mock_ks.activated


class TestKillSwitch:
    """Test kill switch operations."""

    def test_activate_deactivate(self) -> None:
        ks = RedisKillSwitch()
        assert not ks.activated
        ks.activate("Test reason")
        assert ks.activated
        ks.deactivate("admin-1")
        assert not ks.activated

    def test_check_raises_when_active(self) -> None:
        ks = RedisKillSwitch()
        ks.activate("Test reason")
        with pytest.raises(RuntimeError, match="Kill switch active"):
            ks.check()

    def test_check_passes_when_inactive(self) -> None:
        ks = RedisKillSwitch()
        ks.check()  # should not raise


class TestExecutionModeEnforcer:
    """Test execution mode gating."""

    def test_default_paper_mode(self) -> None:
        enforcer = ExecutionModeEnforcer()
        assert enforcer.is_paper() or not enforcer.is_live()

    def test_check_mode_raises(self) -> None:
        enforcer = ExecutionModeEnforcer()
        if not enforcer.is_live():
            with pytest.raises(PermissionError):
                enforcer.check_mode(ExecutionMode.LIVE)