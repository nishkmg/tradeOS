"""Unit tests for shared domain models."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

import pytest
from pydantic import ValidationError

from common.domain_models import Market, Order, OutcomeToken, Position


class TestOutcomeToken:
    def test_valid(self) -> None:
        ot = OutcomeToken(token_id="0xabc", outcome="Yes", price="0.65")
        assert ot.price == Decimal("0.65")

    def test_price_too_high(self) -> None:
        with pytest.raises(ValidationError):
            OutcomeToken(token_id="0xabc", outcome="Yes", price=1.01)

    def test_price_negative(self) -> None:
        with pytest.raises(ValidationError):
            OutcomeToken(token_id="0xabc", outcome="Yes", price=-0.1)


class TestMarket:
    def test_minimal_valid(self) -> None:
        m = Market(id="cond-123", question="Will it rain?")
        assert m.status == "active"
        assert m.volume_usd == Decimal("0")

    def test_full_valid(self) -> None:
        m = Market(
            id="cond-456",
            question="BTC > 100k by EOY?",
            outcomes=[
                OutcomeToken(token_id="0x1", outcome="Yes", price="0.72"),
                OutcomeToken(token_id="0x2", outcome="No", price="0.28"),
            ],
            volume_usd="125000.50",
            liquidity_usd=50000,
            status="active",
            end_date=datetime.now(timezone.utc),
            fee_bps=20,
        )
        assert m.best_ask == Decimal("0.28")
        assert m.best_bid == Decimal("0.72")
        assert m.is_tradable() is True

    def test_invalid_status(self) -> None:
        with pytest.raises(ValidationError):
            Market(id="x", question="Q", status="unknown")

    def test_fee_bps_too_high(self) -> None:
        with pytest.raises(ValidationError):
            Market(id="x", question="Q", fee_bps=1001)


class TestOrder:
    def test_valid_limit(self) -> None:
        o = Order(
            market_id="m1",
            token_id="t1",
            side="BUY",
            size="100",
            price="0.55",
        )
        assert o.remaining_size == Decimal("100")
        assert not o.is_filled

    def test_price_out_of_range(self) -> None:
        with pytest.raises(ValidationError):
            Order(market_id="m1", token_id="t1", side="BUY", size=10, price=1.1)

    def test_negative_size(self) -> None:
        with pytest.raises(ValidationError):
            Order(market_id="m1", token_id="t1", side="BUY", size=-5, price=0.5)


class TestPosition:
    def test_long_pnl(self) -> None:
        pos = Position(
            id=uuid4(),
            market_id="m1",
            token_id="t1",
            side="LONG",
            size=Decimal("100"),
            avg_entry_price=Decimal("0.50"),
            opened_at=datetime.now(timezone.utc),
        )
        pos.update_mark_price(Decimal("0.60"))
        assert pos.unrealised_pnl_usd == Decimal("10")

    def test_short_pnl(self) -> None:
        pos = Position(
            id=uuid4(),
            market_id="m1",
            token_id="t1",
            side="SHORT",
            size=Decimal("100"),
            avg_entry_price=Decimal("0.60"),
            opened_at=datetime.now(timezone.utc),
        )
        pos.update_mark_price(Decimal("0.50"))
        assert pos.unrealised_pnl_usd == Decimal("10")
