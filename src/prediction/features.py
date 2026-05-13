"""Feature engineering for Polymarket prediction markets.

Computes feature vectors from market metadata, orderbook snapshots, trade
history, and derived temporal signals.  All features are validated against
training-distribution bounds and flagged when out-of-distribution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

import numpy as np

from common.domain_models import Market, OutcomeToken
from common.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Data types for intermediate tick / trade data used during feature computation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PriceTick:
    """A single price observation at a point in time."""

    price: float
    timestamp: datetime


@dataclass(frozen=True)
class OrderbookSnapshot:
    """Simplified orderbook snapshot for feature computation."""

    spread_bps: float = 0.0
    bid_size: float = 0.0
    ask_size: float = 0.0
    depth_2pct_bid: float = 0.0
    depth_2pct_ask: float = 0.0
    depth_5pct_bid: float = 0.0
    depth_5pct_ask: float = 0.0


@dataclass(frozen=True)
class TradeRecord:
    """A single trade for feature aggregation."""

    price: float
    size: float
    side: str  # "BUY" or "SELL"
    timestamp: datetime


# ---------------------------------------------------------------------------
# Feature configuration
# ---------------------------------------------------------------------------

FEATURE_VERSION = "1.0.0"


@dataclass
class MarketFeatures:
    """Complete feature vector for a market at a point in time.

    This is the primary input to any prediction model.
    """

    market_id: str
    features: dict[str, float]
    feature_version: str = FEATURE_VERSION
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # Validation metadata
    _null_feature_count: int = field(default=0, repr=False)
    _ood_feature_count: int = field(default=0, repr=False)

    def to_array(self, feature_names: list[str] | None = None) -> np.ndarray:
        """Convert features to a numpy array (1-D) for model inference.

        Args:
            feature_names: Ordered list of features to include.  If ``None``,
                uses all features in alphabetical order.

        Returns:
            1-D float64 array.
        """
        keys = feature_names or sorted(self.features)
        return np.array([self.features.get(k, 0.0) for k in keys], dtype=np.float64)

    def validate(self, bounds: dict[str, tuple[float, float]] | None = None) -> None:
        """Validate features against expected ranges.

        Args:
            bounds: ``{feature_name: (min, max)}``.  If ``None``, uses built-in
                plausible bounds.
        """
        if bounds is None:
            bounds = _DEFAULT_BOUNDS

        null_count = 0
        ood_count = 0
        for k, v in self.features.items():
            if v is None or (isinstance(v, float) and math.isnan(v)):
                null_count += 1
                continue
            if k in bounds:
                lo, hi = bounds[k]
                if v < lo or v > hi:
                    ood_count += 1
                    logger.debug("feature_ood", name=k, value=v, lo=lo, hi=hi)

        self._null_feature_count = null_count
        self._ood_feature_count = ood_count

        if ood_count > len(self.features) * 0.2:
            logger.warning(
                "feature_ood_high_ratio",
                ood_count=ood_count,
                total=len(self.features),
                market_id=self.market_id,
            )


# Plausible bounds for common features (used for OOD detection)
_DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "price": (0.0, 1.0),
    "return_1m": (-1.0, 1.0),
    "return_5m": (-1.0, 1.0),
    "return_1h": (-1.0, 1.0),
    "return_1d": (-1.0, 1.0),
    "volatility_1h": (0.0, 2.0),
    "volatility_1d": (0.0, 2.0),
    "spread_bps": (0.0, 10_000.0),
    "depth_2pct": (0.0, 1e9),
    "depth_5pct": (0.0, 1e9),
    "bid_ask_ratio": (0.0, 100.0),
    "ob_imbalance": (-1.0, 1.0),
    "volume_1h": (0.0, 1e9),
    "volume_24h": (0.0, 1e9),
    "avg_trade_size": (0.0, 1e9),
    "large_trade_ratio": (0.0, 1.0),
    "hours_to_resolution": (0.0, 87_600.0),
    "trader_count": (0, 1_000_000),
    "open_interest": (0.0, 1e9),
    "liquidity_score": (0.0, 1.0),
    "sentiment_score": (-1.0, 1.0),
    "hour_of_day": (0, 23),
    "day_of_week": (0, 6),
    "days_since_open": (0, 10_000),
    "price_velocity_1h": (-1.0, 1.0),
    "price_acceleration_1h": (-1.0, 1.0),
    "volume_weighted_price": (0.0, 1.0),
    "buy_sell_ratio": (0.0, 100.0),
    "top_holder_concentration": (0.0, 1.0),
}


# ---------------------------------------------------------------------------
# Feature Engineer
# ---------------------------------------------------------------------------


class FeatureEngineer:
    """Compute feature vectors for prediction markets.

    Usage::

        engineer = FeatureEngineer()
        features = await engineer.compute_features(market, ticks, ob, trades)
        features.validate()
        array = features.to_array()
    """

    def __init__(self) -> None:
        self.feature_version = FEATURE_VERSION

    async def compute_features(
        self,
        market: Market,
        ticks: list[PriceTick] | None = None,
        orderbook: OrderbookSnapshot | None = None,
        trades: list[TradeRecord] | None = None,
        top_holder_concentration: float | None = None,
        open_interest: float | None = None,
        trader_count: int | None = None,
    ) -> MarketFeatures:
        """Compute the full feature vector for a market.

        Args:
            market: Canonical market model.
            ticks: Recent price ticks (24h recommended).
            orderbook: Current orderbook snapshot.
            trades: Recent trades.
            top_holder_concentration: Fraction held by top 5 holders.
            open_interest: Open interest in USD.
            trader_count: Number of unique traders.

        Returns:
            A validated :class:`MarketFeatures` instance.
        """
        ticks = ticks or []
        trades = trades or []
        now = datetime.now(timezone.utc)

        # -- Price action features -----------------------------------------
        prices = [t.price for t in ticks]
        returns = self._compute_returns(prices) if len(prices) >= 2 else {}

        # Market-implied price (mid of first outcome or raw price)
        market_price = float(market.best_bid or market.best_ask or 0.5)
        if market.outcomes:
            market_price = float(market.outcomes[0].price)

        features: dict[str, float] = {
            "price": market_price,
            "return_1m": returns.get("1m", 0.0),
            "return_5m": returns.get("5m", 0.0),
            "return_1h": returns.get("1h", 0.0),
            "return_1d": returns.get("1d", 0.0),
        }

        # -- Volatility ----------------------------------------------------
        features["volatility_1h"] = self._compute_volatility(prices, window_hours=1)
        features["volatility_1d"] = self._compute_volatility(prices, window_hours=24)

        # -- Momentum / RSI ------------------------------------------------
        features["momentum"] = self._compute_momentum(prices, fast=12, slow=26)
        features["rsi"] = self._compute_rsi(prices, period=14)

        # -- Price velocity & acceleration ---------------------------------
        features["price_velocity_1h"] = self._compute_velocity(prices, hours=1)
        features["price_acceleration_1h"] = self._compute_acceleration(prices, hours=1)

        # -- Orderbook features --------------------------------------------
        if orderbook:
            features["spread_bps"] = orderbook.spread_bps
            features["depth_2pct"] = orderbook.depth_2pct_bid + orderbook.depth_2pct_ask
            features["depth_5pct"] = orderbook.depth_5pct_bid + orderbook.depth_5pct_ask
            features["bid_ask_ratio"] = (
                orderbook.bid_size / max(orderbook.ask_size, 1e-9)
            )
            features["ob_imbalance"] = (
                (orderbook.bid_size - orderbook.ask_size)
                / max(orderbook.bid_size + orderbook.ask_size, 1e-9)
            )
        else:
            features.update(
                spread_bps=0.0,
                depth_2pct=0.0,
                depth_5pct=0.0,
                bid_ask_ratio=1.0,
                ob_imbalance=0.0,
            )

        # -- Volume features -----------------------------------------------
        features["volume_1h"] = self._compute_volume(trades, hours=1)
        features["volume_24h"] = self._compute_volume(trades, hours=24)
        features["avg_trade_size"] = self._compute_avg_trade_size(trades)
        features["large_trade_ratio"] = self._compute_large_trade_ratio(
            trades, threshold=1000.0
        )
        features["volume_weighted_price"] = self._compute_vwap(trades)

        # -- Market structure features -------------------------------------
        features["hours_to_resolution"] = self._compute_hours_to_resolution(
            market.end_date, now
        )
        features["trader_count"] = float(trader_count or 0)
        features["open_interest"] = float(open_interest or 0)
        features["days_since_open"] = self._compute_days_since_open(
            market.created_at, now
        )

        # -- Temporal features ---------------------------------------------
        features["hour_of_day"] = float(now.hour)
        features["day_of_week"] = float(now.weekday())

        # -- Trader behaviour features -------------------------------------
        features["buy_sell_ratio"] = self._compute_buy_sell_ratio(trades)
        features["top_holder_concentration"] = top_holder_concentration or 0.0

        # -- Composite scores ----------------------------------------------
        features["liquidity_score"] = self._compute_liquidity_score(
            market, orderbook
        )
        features["sentiment_score"] = self._compute_sentiment_score(trades, orderbook)

        # -- Category features ---------------------------------------------
        features.update(self._compute_category_features(market.category))

        result = MarketFeatures(
            market_id=market.id,
            features=features,
            feature_version=self.feature_version,
        )
        result.validate()
        return result

    # ------------------------------------------------------------------
    # Internal computation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_returns(prices: list[float]) -> dict[str, float]:
        """Compute returns over different windows (assuming 1-min spacing)."""
        if len(prices) < 2:
            return {}
        latest = prices[-1]
        result: dict[str, float] = {}
        windows = {"1m": 1, "5m": 5, "1h": 60, "1d": 1440}
        for label, w in windows.items():
            if len(prices) >= w + 1:
                prev = prices[-(w + 1)]
                result[label] = float((latest - prev) / max(abs(prev), 1e-9))
            else:
                result[label] = 0.0
        return result

    @staticmethod
    def _compute_volatility(prices: list[float], window_hours: float) -> float:
        """Annualised volatility estimate from price ticks."""
        if len(prices) < 5:
            return 0.0
        log_returns = [
            math.log(max(prices[i], 1e-9) / max(prices[i - 1], 1e-9))
            for i in range(1, len(prices))
            if prices[i] > 0 and prices[i - 1] > 0
        ]
        if len(log_returns) < 4:
            return 0.0
        return float(np.std(log_returns) * math.sqrt(252 * 24 / max(window_hours, 0.01)))

    @staticmethod
    def _compute_momentum(prices: list[float], fast: int, slow: int) -> float:
        """MACD-inspired momentum: fast_ema - slow_ema."""
        if len(prices) < slow + 1:
            return 0.0
        fast_ema = sum(prices[-fast:]) / fast
        slow_ema = sum(prices[-slow:]) / slow
        return float(fast_ema - slow_ema)

    @staticmethod
    def _compute_rsi(prices: list[float], period: int = 14) -> float:
        """Relative Strength Index (RSI) over the lookback period."""
        if len(prices) < period + 1:
            return 50.0
        gains, losses = 0.0, 0.0
        for i in range(-period, 0):
            change = prices[i] - prices[i - 1]
            if change > 0:
                gains += change
            else:
                losses -= change
        avg_gain = gains / period
        avg_loss = max(losses / period, 1e-9)
        rs = avg_gain / avg_loss
        return float(100.0 - (100.0 / (1.0 + rs)))

    @staticmethod
    def _compute_velocity(prices: list[float], hours: int) -> float:
        """Price velocity over the specified window."""
        if len(prices) < 2:
            return 0.0
        steps = min(hours * 60, len(prices) - 1)
        return float((prices[-1] - prices[-steps - 1]) / max(steps, 1))

    @staticmethod
    def _compute_acceleration(prices: list[float], hours: int) -> float:
        """Price acceleration (change in velocity) over the window."""
        if len(prices) < 4:
            return 0.0
        steps = min(hours * 60, len(prices) - 1)
        if len(prices) < 2 * steps + 1:
            return 0.0
        v1 = prices[-1] - prices[-steps - 1]
        v0 = prices[-steps - 1] - prices[-2 * steps - 1]
        return float((v1 - v0) / max(steps, 1))

    @staticmethod
    def _compute_volume(trades: list[TradeRecord], hours: int) -> float:
        """Total trade volume in USD over the window."""
        cutoff = datetime.now(timezone.utc).timestamp() - hours * 3600
        return sum(
            t.size for t in trades if t.timestamp.timestamp() >= cutoff
        )

    @staticmethod
    def _compute_avg_trade_size(trades: list[TradeRecord]) -> float:
        """Average trade size in USD."""
        if not trades:
            return 0.0
        return float(np.mean([t.size for t in trades]))

    @staticmethod
    def _compute_large_trade_ratio(
        trades: list[TradeRecord], threshold: float = 1000.0
    ) -> float:
        """Fraction of trades above ``threshold`` USD."""
        if not trades:
            return 0.0
        large = sum(1 for t in trades if t.size >= threshold)
        return large / len(trades)

    @staticmethod
    def _compute_vwap(trades: list[TradeRecord]) -> float:
        """Volume-weighted average price."""
        if not trades:
            return 0.0
        total_vol = sum(t.size for t in trades)
        if total_vol == 0:
            return 0.0
        return sum(t.price * t.size for t in trades) / total_vol

    @staticmethod
    def _compute_hours_to_resolution(
        end_date: datetime | None, now: datetime
    ) -> float:
        """Hours remaining until market resolution."""
        if end_date is None:
            return 8760.0  # default ~1 year
        delta = (end_date - now).total_seconds() / 3600
        return max(0.0, delta)

    @staticmethod
    def _compute_days_since_open(
        created_at: datetime | None, now: datetime
    ) -> float:
        """Days since market creation."""
        if created_at is None:
            return 0.0
        return max(0.0, (now - created_at).total_seconds() / 86400)

    @staticmethod
    def _compute_buy_sell_ratio(trades: list[TradeRecord]) -> float:
        """Ratio of buy volume to sell volume."""
        buy_vol = sum(t.size for t in trades if t.side == "BUY")
        sell_vol = sum(t.size for t in trades if t.side == "SELL")
        return buy_vol / max(sell_vol, 1e-9)

    @staticmethod
    def _compute_liquidity_score(
        market: Market, orderbook: OrderbookSnapshot | None
    ) -> float:
        """Composite liquidity score in [0, 1]."""
        score = 0.0
        # Volume component
        vol = float(market.volume_usd)
        if vol > 0:
            score += min(vol / 100_000, 1.0) * 0.4
        # Spread component
        if orderbook and orderbook.spread_bps > 0:
            spread_penalty = min(orderbook.spread_bps / 100.0, 1.0)  # 100 bps = max penalty
            score += (1.0 - spread_penalty) * 0.3
        # Depth component
        if orderbook:
            depth = orderbook.depth_2pct_bid + orderbook.depth_2pct_ask
            score += min(depth / 50_000, 1.0) * 0.3
        return min(score, 1.0)

    @staticmethod
    def _compute_sentiment_score(
        trades: list[TradeRecord],
        orderbook: OrderbookSnapshot | None,
    ) -> float:
        """Sentiment score between -1 (bearish) and +1 (bullish)."""
        score = 0.0
        if trades:
            buy_sell = FeatureEngineer._compute_buy_sell_ratio(trades)
            score += (min(buy_sell, 2.0) - 1.0) * 0.6
        if orderbook:
            imbalance = (
                (orderbook.bid_size - orderbook.ask_size)
                / max(orderbook.bid_size + orderbook.ask_size, 1e-9)
            )
            score += imbalance * 0.4
        return max(-1.0, min(1.0, score))

    @staticmethod
    def _compute_category_features(category: str | None) -> dict[str, float]:
        """One-hot-like encoding for market category."""
        categories = [
            "politics", "sports", "crypto", "economics",
            "science", "entertainment", "technology", "other",
        ]
        cat = (category or "other").lower().strip()
        return {f"cat_{c}": 1.0 if c == cat else 0.0 for c in categories}