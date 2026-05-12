"""Data normalisation layer.

Transforms raw API responses into canonical Pydantic models defined in
`common.domain_models`.  Every normaliser is pure (no I/O) and fully typed.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from common.domain_models import Market, OutcomeToken


def normalise_gamma_market(raw: dict[str, Any]) -> Market:
    """Convert a raw Gamma API market dict into a canonical :class:`Market`.

    Handles missing fields defensively and coerces prices to ``Decimal``.
    """
    outcomes_raw = raw.get("outcomes", [])
    outcomes: list[OutcomeToken] = []
    for o in outcomes_raw:
        price = Decimal(str(o.get("price", 0)))
        outcomes.append(
            OutcomeToken(
                token_id=o.get("token_id", ""),
                outcome=o.get("name", "Unknown"),
                price=min(max(price, Decimal("0")), Decimal("1")),
                winner=o.get("winner"),
            )
        )

    volume = Decimal(str(raw.get("volume24hr", raw.get("volume", 0))))
    liquidity = Decimal(str(raw.get("liquidity", 0)))
    spread = Decimal(str(raw.get("spread", 0)))

    return Market(
        id=raw.get("conditionId", raw.get("id", "")),
        slug=raw.get("slug"),
        question=raw.get("question", ""),
        description=raw.get("description"),
        category=raw.get("category"),
        outcomes=outcomes,
        volume_usd=volume,
        liquidity_usd=liquidity,
        spread=spread,
        status=_map_status(raw.get("active", True), raw.get("closed", False)),
        resolution_source=raw.get("resolutionSource"),
        end_date=_parse_iso(raw.get("endDate")),
        created_at=_parse_iso(raw.get("createdAt")),
        resolved_at=_parse_iso(raw.get("resolvedAt")),
        fee_bps=raw.get("feeBps", 0),
        question_id=raw.get("questionId"),
        condition_id=raw.get("conditionId"),
    )


def _map_status(active: bool, closed: bool) -> str:
    if closed:
        return "closed"
    return "active" if active else "paused"


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
