"""Data normalisation layer with JSON-encoded array parsing.

Transforms raw API responses into canonical Pydantic models defined in
`common.domain_models`.  Handles Polymarket's inconsistent data formats:

- ``outcomes``, ``outcomePrices``, ``clobTokenIds``: JSON-encoded STRINGS
- Timestamps: multiple formats (ISO 8601, Unix ms)
- Numeric fields: mixed string/number types
- All normalisers are pure (no I/O) and fully typed.
"""

from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal
from typing import Any

from common.domain_models import Market, OutcomeToken


def normalise_gamma_market(raw: dict[str, Any]) -> Market:
    """Convert a raw Gamma API market dict into a canonical :class:`Market`.

    Handles JSON-encoded string fields, missing fields defensively,
    and coerces all prices to ``Decimal``.
    """
    # -- Parse JSON-encoded arrays (research finding: these are often strings) --
    outcomes_raw = _parse_json_array(raw, "outcomes", [])
    outcome_prices = _parse_json_array(raw, "outcomePrices", None)
    clob_token_ids = _parse_json_array(raw, "clobTokenIds", None)

    outcomes: list[OutcomeToken] = []

    # Build outcomes from structured objects if available
    if outcomes_raw and isinstance(outcomes_raw, list):
        for i, o in enumerate(outcomes_raw):
            if isinstance(o, dict):
                price = Decimal(str(o.get("price", 0)))
                token_id = str(o.get("token_id", "") or o.get("id", ""))
                outcomes.append(
                    OutcomeToken(
                        token_id=token_id,
                        outcome=o.get("name", f"Outcome {i + 1}"),
                        price=min(max(price, Decimal("0")), Decimal("1")),
                        winner=o.get("winner"),
                    )
                )
            elif isinstance(o, str):
                # Flat string array — use outcome_prices for prices
                price_str = (
                    str(outcome_prices[i])
                    if outcome_prices and i < len(outcome_prices)
                    else "0"
                )
                token_id = str(clob_token_ids[i]) if clob_token_ids and i < len(clob_token_ids) else ""
                outcomes.append(
                    OutcomeToken(
                        token_id=token_id,
                        outcome=o,
                        price=min(max(Decimal(price_str), Decimal("0")), Decimal("1")),
                    )
                )

    # Fallback: if outcome_prices is a flat array
    if not outcomes and outcome_prices:
        for i, p in enumerate(outcome_prices):
            token_id = str(clob_token_ids[i]) if clob_token_ids and i < len(clob_token_ids) else ""
            outcomes.append(
                OutcomeToken(
                    token_id=token_id,
                    outcome=f"Outcome {i + 1}",
                    price=min(max(Decimal(str(p)), Decimal("0")), Decimal("1")),
                )
            )

    # Ensure at least one outcome token (Market model requires min_length=1)
    if not outcomes:
        outcomes.append(
            OutcomeToken(
                token_id=raw.get("conditionId", raw.get("id", "")) + "-outcome",
                outcome="Unknown",
                price=Decimal("0.5"),
            )
        )

    volume = _safe_decimal(raw, "volume24hr")
    if volume == Decimal("0"):
        volume = _safe_decimal(raw, "volume")
    liquidity = _safe_decimal(raw, "liquidity")
    spread = _safe_decimal(raw, "spread")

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


def _parse_json_array(raw: dict[str, Any], key: str, default: Any = None) -> Any:
    """Parse a field that may be a JSON-encoded string or a native list.

    Polymarket encodes ``outcomes``, ``outcomePrices``, and ``clobTokenIds``
    as JSON strings in Gamma API responses.
    """
    value = raw.get(key, default)
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return default
    return default


def _safe_decimal(raw: dict[str, Any], key: str) -> Decimal:
    """Safely extract a Decimal from a field that may be string, number, or None."""
    value = raw.get(key)
    if value is None:
        return Decimal("0")
    try:
        return Decimal(str(value))
    except (ValueError, TypeError):
        return Decimal("0")


def _map_status(active: bool, closed: bool) -> str:
    if closed:
        return "closed"
    return "active" if active else "paused"


def _parse_iso(value: str | None) -> datetime | None:
    """Parse an ISO 8601 timestamp, handling 'Z' suffix and Unix ms."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        pass
    # Try Unix milliseconds
    try:
        ts = int(value) / 1000
        return datetime.utcfromtimestamp(ts)
    except (ValueError, OSError):
        return None
