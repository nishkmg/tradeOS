"""Prediction Engine (Layer 4).

Provides market-outcome probability estimation via an ensemble of ML models
with calibrated outputs.  Designed for 90-95% accuracy (Brier < 0.08).

Public API
---------
- FeatureEngineer: compute feature vectors from market/orderbook/trade data
- EnsembleEngine: combine multiple model predictions with calibrated weights
- CalibrationLayer: Platt / isotonic / beta calibration
- BacktestEngine: walk-forward validation framework
- PredictionPipeline: end-to-end prediction orchestration
"""

from __future__ import annotations

from prediction.features import FeatureEngineer, MarketFeatures
from prediction.ensemble import EnsembleEngine, ModelSpec
from prediction.calibration import (
    CalibrationLayer,
    CalibrationMethod,
    CalibrationValidator,
)
from prediction.backtest import BacktestEngine, BacktestResult
from prediction.pipeline import (
    PredictionPipeline,
    PredictionConfig,
    PredictionResult,
    HumanInTheLoopFlag,
)

__all__ = [
    "FeatureEngineer",
    "MarketFeatures",
    "EnsembleEngine",
    "ModelSpec",
    "CalibrationLayer",
    "CalibrationMethod",
    "CalibrationValidator",
    "BacktestEngine",
    "BacktestResult",
    "PredictionPipeline",
    "PredictionConfig",
    "PredictionResult",
    "HumanInTheLoopFlag",
]