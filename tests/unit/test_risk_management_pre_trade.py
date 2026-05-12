"""Tests for the pre-trade validator."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

import pytest

from common.domain_models import (
    PortfolioSnapshot,
    Position,
    RiskCheckResult,
    TradeRecommendation,
)
from risk_management.pre_trade_validator import PreTradeValidator


class TestPreTradeValidator:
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
        self,
        validator: PreTradeValidator,
        base_rec: TradeRecommendation,
        empty_portfolio: PortfolioSnapshot,
    ) -> None:
        result = await validator.validate(base_rec, empty_portfolio)
        assert result.approved is True
        assert result.adjusted_size is not None
        assert result.adjusted_size <= base_rec.suggested_size

    @pytest.mark.asyncio
    async def test_reject_oversized_trade(
        self,
        validator: PreTradeValidator,
        empty_portfolio: PortfolioSnapshot,
    ) -> None:
        rec = base_rec.model_copy(update={"suggested_size": Decimal("50000")})
        result = await validator.validate(rec, empty_portfolio)
        assert result.approved is False
        assert "size" in (result.reason or "").lower()

    @pytest.mark.asyncio
    async def test_reject_low_edge(
        self,
        validator: PreTradeValidator,
        base_rec: TradeRecommendation,
        empty_portfolio: PortfolioSnapshot,
    ) -> None:
        rec = base_rec.model_copy(update={"edge_bps": 50})
        result = await validator.validate(rec, empty_portfolio)
        assert result.approved is False
        assert "edge" in (result.reason or "").lower()

    @pytest.mark.asyncio
    async def test_reject_stale_signal(
        self,
        validator: PreTradeValidator,
        base_rec: TradeRecommendation,
        empty_portfolio: PortfolioSnapshot,
    ) -> None:
        rec = base_rec.model_copy(
            update={"created_at": datetime.now(timezone.utc) - timedelta(minutes=10)}
        )
        result = await validator.validate(rec, empty_portfolio)
        assert result.approved is False
        assert "stale" in (result.reason or "").lower()

    @pytest.mark.asyncio
    async def test_reject_low_confidence(
        self,
        validator: PreTradeValidator,
        base_rec: TradeRecommendation,
        empty_portfolio: PortfolioSnapshot,
    ) -> None:
        rec = base_rec.model_copy(update={"confidence": 0.55})
        result = await validator.validate(rec, empty_portfolio)
        assert result.approved is False
        assert "confidence" in (result.reason or "").lower()

    @pytest.mark.asyncio
    async def test_reject_high_drawdown(
        self,
        validator: PreTradeValidator,
        base_rec: TradeRecommendation,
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
