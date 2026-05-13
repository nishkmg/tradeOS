"""Ensemble engine for combining multiple prediction models.

Uses weighted averaging with weights optimised via inverse Brier score, with
graceful degradation when individual models fail.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from common.logging import get_logger
from prediction.features import MarketFeatures

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """Descriptor for a model in the ensemble."""

    model_id: str
    model_type: str  # e.g. "xgboost", "lightgbm", "logistic_regression"
    weight: float
    is_active: bool = True
    validation_brier: float = 1.0  # higher = worse (1 is worst possible)
    inference_time_ms: float = 0.0


@dataclass
class ModelPredictor:
    """Wraps a single trained model for ensemble inference.

    In production this would load a serialised model (pickle / ONNX / MLflow).
    For now, the ``predict_fn`` callable provides the inference logic.
    """

    spec: ModelSpec
    predict_fn: Any = None  # Callable[[np.ndarray], float]

    async def predict(self, features: np.ndarray) -> float:
        """Run inference and return a probability in [0, 1].

        Args:
            features: Feature vector array.

        Returns:
            Predicted probability.

        Raises:
            ValueError: If prediction is out of [0, 1] range.
            RuntimeError: If the underlying model call fails.
        """
        if self.predict_fn is None:
            # No model loaded → return market-implied probability as fallback
            return float(features[0]) if features.size > 0 else 0.5

        start = time.perf_counter()
        try:
            pred = float(self.predict_fn(features))
        except Exception as exc:
            logger.error(
                "model_inference_failed",
                model_id=self.spec.model_id,
                error=str(exc),
            )
            raise RuntimeError(f"Model {self.spec.model_id} inference failed") from exc
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            self.spec = ModelSpec(
                model_id=self.spec.model_id,
                model_type=self.spec.model_type,
                weight=self.spec.weight,
                is_active=self.spec.is_active,
                validation_brier=self.spec.validation_brier,
                inference_time_ms=elapsed,
            )

        if not (0.0 <= pred <= 1.0):
            raise ValueError(
                f"Model {self.spec.model_id} returned {pred}, outside [0, 1]"
            )
        return pred


class EnsembleEngine:
    """Combines multiple model predictions into a calibrated ensemble.

    The ensemble uses inverse-Brier weighting by default, falling back to
    simple averaging or market-implied probability when too few models respond.
    """

    MIN_MODELS_FOR_ENSEMBLE = 3

    def __init__(self) -> None:
        self._predictors: list[ModelPredictor] = []
        self._weight_sum = 0.0

    def add_model(
        self,
        model_id: str,
        model_type: str,
        weight: float,
        predict_fn: Any = None,
        validation_brier: float = 1.0,
    ) -> None:
        """Register a model with the ensemble.

        Args:
            model_id: Unique model identifier.
            model_type: Model family name.
            weight: Initial weight (will be normalised with others).
            predict_fn: Callable ``np.ndarray → float``.
            validation_brier: Validation Brier score (lower is better).
        """
        spec = ModelSpec(
            model_id=model_id,
            model_type=model_type,
            weight=weight,
            is_active=True,
            validation_brier=validation_brier,
        )
        self._predictors.append(ModelPredictor(spec=spec, predict_fn=predict_fn))
        self._rebalance_weights()

    def _rebalance_weights(self) -> None:
        """Normalise all weights to sum to 1."""
        total = sum(p.spec.weight for p in self._predictors if p.spec.is_active)
        self._weight_sum = max(total, 1e-9)
        for p in self._predictors:
            p.spec = ModelSpec(
                model_id=p.spec.model_id,
                model_type=p.spec.model_type,
                weight=p.spec.weight / self._weight_sum,
                is_active=p.spec.is_active,
                validation_brier=p.spec.validation_brier,
                inference_time_ms=p.spec.inference_time_ms,
            )

    def optimise_weights_by_brier(
        self, validation_briers: dict[str, float]
    ) -> None:
        """Set model weights proportional to the inverse of their Brier scores.

        Args:
            validation_briers: ``{model_id: brier_score}``.
        """
        for p in self._predictors:
            brier = validation_briers.get(p.spec.model_id, 1.0)
            # Use (1 - brier) as weight; clip to [0.01, 0.99]
            w = max(0.01, min(0.99, 1.0 - brier))
            p.spec = ModelSpec(
                model_id=p.spec.model_id,
                model_type=p.spec.model_type,
                weight=w,
                is_active=p.spec.is_active,
                validation_brier=brier,
                inference_time_ms=p.spec.inference_time_ms,
            )
        self._rebalance_weights()

    async def predict(
        self,
        features: MarketFeatures,
        market_price: float | None = None,
    ) -> EnsemblePrediction:
        """Run all active models and combine predictions.

        Args:
            features: Computed feature vector.
            market_price: Current market-implied probability (fallback).

        Returns:
            An :class:`EnsemblePrediction` with combined probability,
            confidence interval, and per-model breakdown.
        """
        feature_array = features.to_array()
        predictions: list[float] = []
        weights: list[float] = []
        model_outputs: list[ModelOutput] = []

        tasks = []
        for p in self._predictors:
            if not p.spec.is_active:
                continue
            tasks.append(self._safe_predict(p, feature_array))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for p, result in zip(
            [p for p in self._predictors if p.spec.is_active], results
        ):
            if isinstance(result, Exception):
                logger.warning(
                    "ensemble_model_skipped",
                    model_id=p.spec.model_id,
                    error=str(result),
                )
                continue

            prob, elapsed_ms = result
            predictions.append(prob)
            weights.append(p.spec.weight / self._weight_sum)
            model_outputs.append(
                ModelOutput(
                    model_id=p.spec.model_id,
                    model_type=p.spec.model_type,
                    predicted_probability=prob,
                    weight=weights[-1],
                    inference_time_ms=elapsed_ms,
                )
            )

        # Fallback: not enough models
        if len(predictions) < self.MIN_MODELS_FOR_ENSEMBLE:
            fallback_prob = market_price if market_price is not None else 0.5
            logger.warning(
                "ensemble_fallback",
                active_models=len(predictions),
                required=self.MIN_MODELS_FOR_ENSEMBLE,
                fallback_prob=fallback_prob,
            )
            return EnsemblePrediction(
                predicted_probability=fallback_prob,
                confidence_interval=(max(0.0, fallback_prob - 0.1),
                                     min(1.0, fallback_prob + 0.1)),
                model_disagreement=0.0,
                model_count=0,
                model_outputs=[],
            )

        # Weighted average
        probs_arr = np.array(predictions)
        weights_arr = np.array(weights)
        weights_arr /= weights_arr.sum()  # re-normalise
        ensemble_prob = float(np.average(probs_arr, weights=weights_arr))

        # Confidence interval from model disagreement
        std = float(np.std(probs_arr))
        ci_lower = max(0.0, ensemble_prob - 1.96 * std)
        ci_upper = min(1.0, ensemble_prob + 1.96 * std)

        # Brier estimate: weighted average of validation Brier scores
        weighted_brier = sum(
            m.validation_brier * w
            for p, m, w in zip(
                [p for p in self._predictors if p.spec.is_active],
                [p.spec for p in self._predictors if p.spec.is_active],
                weights,
            )
        )

        logger.info(
            "ensemble_prediction",
            prob=round(ensemble_prob, 4),
            model_count=len(predictions),
            disagreement=round(std, 4),
            ci=(round(ci_lower, 4), round(ci_upper, 4)),
        )

        return EnsemblePrediction(
            predicted_probability=ensemble_prob,
            confidence_interval=(ci_lower, ci_upper),
            model_disagreement=std,
            brier_estimate=weighted_brier,
            model_count=len(predictions),
            model_outputs=model_outputs,
        )

    async def _safe_predict(
        self, predictor: ModelPredictor, features: np.ndarray
    ) -> tuple[float, float]:
        """Run a single model with timing, returning (probability, time_ms)."""
        start = time.perf_counter()
        prob = await predictor.predict(features)
        elapsed = (time.perf_counter() - start) * 1000
        return prob, elapsed

    @property
    def active_model_count(self) -> int:
        return sum(1 for p in self._predictors if p.spec.is_active)

    @property
    def models(self) -> list[ModelSpec]:
        return [p.spec for p in self._predictors]


@dataclass
class ModelOutput:
    """Output from a single model in the ensemble."""

    model_id: str
    model_type: str
    predicted_probability: float
    weight: float
    inference_time_ms: float = 0.0


@dataclass
class EnsemblePrediction:
    """Output from the ensemble engine."""

    predicted_probability: float
    confidence_interval: tuple[float, float] = (0.0, 0.0)
    model_disagreement: float = 0.0
    brier_estimate: float = 0.25
    model_count: int = 0
    model_outputs: list[ModelOutput] = field(default_factory=list)