"""PolytradeOS — shared domain models.

All modules import from here to ensure a single source of truth for data
structures that cross module boundaries.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from common.models import decimal_or_zero


class OutcomeToken(BaseModel):
    """Represents a single outcome (Yes/No or multi-choice) in a market."""

    token_id: str = Field(..., min_length=1, description="CLOB token ID")
    outcome: str = Field(..., min_length=1, description="Human-readable outcome name")
    price: Decimal = Field(
        ...,
        ge=0,
        le=1,
        decimal_places=4,
        description="Current implied probability / price",
    )
    winner: bool | None = Field(
        default=None,
        description="True if this outcome has been declared the winner",
    )

    @field_validator("price", mode="before")
    @classmethod
    def _coerce_price(cls, v: object) -> Decimal:
        if isinstance(v, (int, float, str)):
            return Decimal(str(v))
        return v  # type: ignore[return-value]


class Market(BaseModel):
    """Core Polymarket market entity."""

    id: str = Field(..., min_length=1, description="Condition ID")
    slug: str | None = Field(default=None, description="URL-friendly slug")
    question: str = Field(..., min_length=1, description="Market question text")
    description: str | None = Field(default=None, description="Extended market description")
    category: str | None = Field(default=None, description="Market category")
    outcomes: list[OutcomeToken] = Field(
        default_factory=list,
        min_length=1,
        description="List of possible outcomes",
    )
    volume_usd: Decimal = Field(default=Decimal("0"), ge=0)
    liquidity_usd: Decimal = Field(default=Decimal("0"), ge=0)
    spread: Decimal = Field(default=Decimal("0"), ge=0)
    status: Literal["active", "closed", "resolved", "paused"] = Field(default="active")
    resolution_source: str | None = Field(default=None)
    end_date: datetime | None = Field(default=None)
    created_at: datetime | None = Field(default=None)
    resolved_at: datetime | None = Field(default=None)
    fee_bps: int = Field(default=0, ge=0, le=1000)
    question_id: str | None = Field(default=None)
    condition_id: str | None = Field(default=None)

    @field_validator("volume_usd", "liquidity_usd", "spread", mode="before")
    @classmethod
    def _coerce_decimal(cls, v: object) -> Decimal:
        return decimal_or_zero(v)

    @property
    def best_ask(self) -> Decimal | None:
        if not self.outcomes:
            return None
        return min(o.price for o in self.outcomes)

    @property
    def best_bid(self) -> Decimal | None:
        if not self.outcomes:
            return None
        return max(o.price for o in self.outcomes)

    def is_tradable(self) -> bool:
        return self.status == "active" and self.end_date is not None


class MarketList(BaseModel):
    """Paginated list of markets from the CLOB API."""

    markets: list[Market] = Field(default_factory=list)
    next_cursor: str | None = Field(default=None)
    count: int = Field(default=0, ge=0)


class Order(BaseModel):
    """A single order on the Polymarket CLOB."""

    id: str | None = Field(default=None, description="Order ID assigned by CLOB")
    market_id: str = Field(..., min_length=1)
    token_id: str = Field(..., min_length=1)
    side: Literal["BUY", "SELL"] = Field(...)
    order_type: Literal["LIMIT", "MARKET"] = Field(default="LIMIT")
    size: Decimal = Field(..., gt=0)
    price: Decimal = Field(..., gt=0, le=1, decimal_places=4)
    expiration: datetime | None = Field(default=None)
    tif: Literal["GTC", "FOK", "IOC"] = Field(default="GTC")
    status: Literal["pending", "open", "filled", "partially_filled", "cancelled", "rejected"] = Field(default="pending")
    filled_size: Decimal = Field(default=Decimal("0"), ge=0)
    created_at: datetime | None = Field(default=None)
    updated_at: datetime | None = Field(default=None)
    client_order_id: str | None = Field(default=None)

    @field_validator("size", "price", "filled_size", mode="before")
    @classmethod
    def _coerce_decimal(cls, v: object) -> Decimal:
        return decimal_or_zero(v)

    @property
    def remaining_size(self) -> Decimal:
        return self.size - self.filled_size

    @property
    def is_filled(self) -> bool:
        return self.remaining_size <= 0


class Position(BaseModel):
    """An open or closed position in a market."""

    id: UUID = Field(...)
    market_id: str = Field(..., min_length=1)
    token_id: str = Field(..., min_length=1)
    side: Literal["LONG", "SHORT"] = Field(...)
    size: Decimal = Field(..., gt=0)
    avg_entry_price: Decimal = Field(..., gt=0, le=1)
    current_price: Decimal | None = Field(default=None, gt=0, le=1)
    unrealised_pnl_usd: Decimal = Field(default=Decimal("0"))
    realised_pnl_usd: Decimal = Field(default=Decimal("0"))
    status: Literal["open", "closed", "liquidated"] = Field(default="open")
    opened_at: datetime = Field(...)
    closed_at: datetime | None = Field(default=None)

    @field_validator("avg_entry_price", "current_price", mode="before")
    @classmethod
    def _coerce_decimal(cls, v: object) -> Decimal:
        return decimal_or_zero(v)

    def update_mark_price(self, price: Decimal) -> None:
        self.current_price = price
        if self.side == "LONG":
            self.unrealised_pnl_usd = (price - self.avg_entry_price) * self.size
        else:
            self.unrealised_pnl_usd = (self.avg_entry_price - price) * self.size


class TradeRecommendation(BaseModel):
    """Recommendation generated by the recommendation engine."""

    recommendation_id: UUID = Field(...)
    market_id: str = Field(..., min_length=1)
    side: Literal["YES", "NO"] = Field(...)
    suggested_size: Decimal = Field(..., gt=0)
    expected_value: float = Field(...)
    confidence: float = Field(..., ge=0, le=1)
    edge_bps: float = Field(...)
    max_slippage_bps: float = Field(...)
    rationale: str = Field(..., min_length=1)
    model_ids: list[str] = Field(default_factory=list)
    required_approval: bool = Field(default=False)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class RiskCheckResult(BaseModel):
    """Result of pre-trade risk validation."""

    approved: bool = Field(...)
    reason: str | None = Field(default=None)
    adjusted_size: Decimal | None = Field(default=None)
    requires_manual_approval: bool = Field(default=False)


class PortfolioSnapshot(BaseModel):
    """Point-in-time portfolio state."""

    total_value_usd: Decimal = Field(default=Decimal("0"), ge=0)
    available_cash_usd: Decimal = Field(default=Decimal("0"), ge=0)
    positions: list[Position] = Field(default_factory=list)
    daily_pnl_usd: Decimal = Field(default=Decimal("0"))
    total_pnl_usd: Decimal = Field(default=Decimal("0"))
    max_drawdown_pct: float = Field(default=0.0, ge=0, le=1.0)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
