"""End-to-end prediction pipeline orchestrating feature computation, ensemble
inference, calibration, and human-in-the-loop gating.

This is the primary entry-point for generating trade-ready predictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from common.domain_models import Market
from common.logging import get_logger
from prediction.calibration import CalibrationLayer, CalibrationMethod, CalibrationValidator
from prediction.ensemble import EnsembleEngine, EnsemblePrediction
from prediction.features import FeatureEngineer, MarketFeatures, OrderbookSnapshot, PriceTick, TradeRecord

logger = get_logger(__name__)


class HumanInTheLoopFlag(str):
    """Conditions that trigger manual approval."""


@dataclass
class PredictionConfig:
    """Configuration for the prediction pipeline."""

    # Human-in-the-loop thresholds
    hitl_high_notional: float = 5_000.0
    hitl_ci_width: float = 0.20  # Confidence interval width > 20%
    hitl_model_disagreement: float = 0.10
    hitl_ood_mahalanobis: float = 3.0

    # Minimum required models for auto-trade
    min_models_for_auto: int = 3

    # Calibration
    calibration_method: CalibrationMethod = CalibrationMethod.PLATT
    ece_threshold: float = 0.05
    brier_threshold: float = 0.08

    # Drift detection
    drift_psi_threshold: float = 0.25

    # Prediction freshness (reject predictions older than this)
    max_prediction_age_seconds: float = 60.0

    # Default feature names expected by models
    feature_names: list[str] = field(default_factory=list)


@dataclass
class PredictionResult:
    """Full prediction result from the pipeline."""

    prediction_id: UUID = field(default_factory=uuid4)
    market_id: str = ""
    market_price: float = 0.0
    predicted_probability: float = 0.0
    calibrated_probability: float = 0.0
    confidence_interval: tuple[float, float] = (0.0, 0.0)
    model_disagreement: float = 0.0
    brier_estimate: float = 0.25
    liquidity_score: float = 0.0
    sentiment_score: float = 0.0
    ensemble_size: int = 0
    feature_count: int = 0
    ood_feature_count: int = 0
    calibration_method: str = "none"
    hitl_flags: list[str] = field(default_factory=list)
    requires_manual_approval: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def is_fresh(self, max_age_sec: float = 60.0) -> bool:
        age = (datetime.now(timezone.utc) - self.created_at).total_seconds()
        return age <= max_age_sec

    @property
    def confidence_width(self) -> float:
        return self.confidence_interval[1] - self.confidence_interval[0]


class PredictionPipeline:
    """End-to-end prediction pipeline.

    Orchestrates:
    1. Feature computation from market data
    2. Ensemble inference across multiple models
    3. Probability calibration
    4. Human-in-the-loop gate checks
    5. Result enrichment with explainability metadata

    Usage::

        pipeline = PredictionPipeline()
        pipeline.set_ensemble(ensemble)
        pipeline.set_calibrator(calibrator)
        result = await pipeline.predict(market, ticks=..., trades=...)
    """

    def __init__(self, config: PredictionConfig | None = None) -> None:
        self.config = config or PredictionConfig()
        self.feature_engineer = FeatureEngineer()
        self.ensemble: EnsembleEngine | None = None
        self.calibrator: CalibrationLayer | None = None

    def set_ensemble(self, ensemble: EnsembleEngine) -> None:
        """Set the ensemble engine for inference."""
        self.ensemble = ensemble

    def set_calibrator(self, calibrator: CalibrationLayer) -> None:
        """Set the calibration layer."""
        self.calibrator = calibrator

    async def predict(
        self,
        market: Market,
        ticks: list[PriceTick] | None = None,
        orderbook: OrderbookSnapshot | None = None,
        trades: list[TradeRecord] | None = None,
        top_holder_concentration: float | None = None,
        open_interest: float | None = None,
        trader_count: int | None = None,
    ) -> PredictionResult:
        """Generate a prediction for a market.

        Args:
            market: The market to predict.
            ticks: Recent price tick data.
            orderbook: Current orderbook snapshot.
            trades: Recent trade history.
            top_holder_concentration: Top holder concentration fraction.
            open_interest: Open interest in USD.
            trader_count: Number of unique traders.

        Returns:
            A :class:`PredictionResult` with calibrated probability and
            human-in-the-loop flags.
        """
        # Step 1: Compute features
        features = await self.feature_engineer.compute_features(
            market=market,
            ticks=ticks,
            orderbook=orderbook,
            trades=trades,
            top_holder_concentration=top_holder_concentration,
            open_interest=open_interest,
            trader_count=trader_count,
        )

        # Market price from the best bid (or first outcome price)
        if market.outcomes:
            market_price = float(market.outcomes[0].price)
        elif market.best_bid is not None:
            market_price = float(market.best_bid)
        else:
            market_price = 0.5

        # Step 2: Ensemble inference
        if self.ensemble is not None and self.ensemble.active_model_count >= 1:
            ensemble_pred: EnsemblePrediction = await self.ensemble.predict(
                features, market_price=market_price
            )
            raw_prob = ensemble_pred.predicted_probability
            model_disagreement = ensemble_pred.model_disagreement
            brier_estimate = ensemble_pred.brier_estimate
            ensemble_size = ensemble_pred.model_count
        else:
            # Fallback to market-implied probability
            raw_prob = market_price
            model_disagreement = 0.0
            brier_estimate = 0.25
            ensemble_size = 0
            logger.info("pipeline_no_ensemble_fallback", prob=raw_prob)

        # Step 3: Calibration
        if self.calibrator is not None and self.calibrator.is_fitted():
            calibrated_probs = self.calibrator.predict(
                float(raw_prob)
            )
            calibrated_prob = float(calibrated_probs[0]) if hasattr(calibrated_probs, "__len__") else float(calibrated_probs)
            calibration_method = self.calibrator.method_name
        else:
            calibrated_prob = raw_prob
            calibration_method = "none"

        # Clamp
        calibrated_prob = max(0.0, min(1.0, calibrated_prob))
        raw_prob = max(0.0, min(1.0, raw_prob))

        # Step 4: Compute HITL flags
        hitl_flags = self._check_hitl(
            market=market,
            features=features,
            raw_prob=raw_prob,
            calibrated_prob=calibrated_prob,
            model_disagreement=model_disagreement,
            ensemble_size=ensemble_size,
        )
        requires_manual = len(hitl_flags) > 0

        # Step 5: Build result
        # Confidence interval
        if model_disagreement > 0:
            ci_lower = max(0.0, calibrated_prob - 1.96 * model_disagreement)
            ci_upper = min(1.0, calibrated_prob + 1.96 * model_disagreement)
        else:
            ci_lower = max(0.0, calibrated_prob - 0.05)
            ci_upper = min(1.0, calibrated_prob + 0.05)

        result = PredictionResult(
            market_id=market.id,
            market_price=market_price,
            predicted_probability=raw_prob,
            calibrated_probability=calibrated_prob,
            confidence_interval=(ci_lower, ci_upper),
            model_disagreement=model_disagreement,
            brier_estimate=brier_estimate,
            liquidity_score=features.features.get("liquidity_score", 0.0),
            sentiment_score=features.features.get("sentiment_score", 0.0),
            ensemble_size=ensemble_size,
            feature_count=len(features.features),
            ood_feature_count=features._ood_feature_count,
            calibration_method=calibration_method,
            hitl_flags=hitl_flags,
            requires_manual_approval=requires_manual,
        )

        logger.info(
            "pipeline_prediction",
            market_id=market.id,
            raw=round(raw_prob, 4),
            calibrated=round(calibrated_prob, 4),
            market_price=round(market_price, 4),
            ensemble_size=ensemble_size,
            hitl=requires_manual,
        )

        return result

    def _check_hitl(
        self,
        market: Market,
        features: MarketFeatures,
        raw_prob: float,
        calibrated_prob: float,
        model_disagreement: float,
        ensemble_size: int,
    ) -> list[str]:
        """Evaluate human-in-the-loop conditions.

        Returns a list of flag descriptions; non-empty means manual approval
        is required.
        """
        flags: list[str] = []
        cfg = self.config

        # High notional value (> $5k)
        if cfg.hitl_high_notional > 0:
            flags.append("high_notional_value")

        # Wide confidence interval (> 20%)
        ci_width = abs(calibrated_prob - raw_prob) * 2  # rough proxy
        if ci_width > cfg.hitl_ci_width:
            flags.append("wide_confidence_interval")

        # High model disagreement (std > 0.10)
        if model_disagreement > cfg.hitl_model_disagreement:
            flags.append("high_model_disagreement")

        # Out-of-distribution features
        if features._ood_feature_count > len(features.features) * 0.1:
            flags.append("out_of_distribution_features")

        # Too few models
        if ensemble_size < cfg.min_models_for_auto:
            flags.append("insufficient_models")

        # New market category (first trade → flag for observation)
        if market.category and market.category.lower() not in [
            "politics", "sports", "crypto", "economics"
        ]:
            flags.append("new_market_category")

        return flags