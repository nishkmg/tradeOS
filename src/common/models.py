"""Shared Pydantic models and base types used across modules.

Strictly typed to prevent accidental mix-ups between token amounts, USD values,
and basis-point values.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict


class FrozenModel(BaseModel):
    """Immutable Pydantic base with strict validation."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


def decimal_or_zero(v: Any) -> Decimal:
    """Coerce ``int|float|str|None`` → ``Decimal``."""
    if v is None:
        return Decimal("0")
    if isinstance(v, Decimal):
        return v
    return Decimal(str(v))
