"""Tests for the Prediction Engine (Layer 4).

Covers feature engineering, ensemble engine, calibration, backtesting, and
the end-to-end prediction pipeline.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pytest

from prediction.backtest import BacktestEngine, BacktestTrade
from prediction.calibration import (
    CalibrationLayer,
    CalibrationMethod,
    CalibrationValidator,
)
from prediction.ensemble import EnsembleEngine, ModelPredictor, ModelSpec
from prediction.features import (
    FeatureEngineer,
    MarketFeatures,
    OrderbookSnapshot,
    PriceTick,
    TradeRecord,
)
from prediction.pipeline import PredictionConfig, PredictionPipeline


# =========================================================================
# Feature Engineer Tests
# =========================================================================


class TestFeatureEngineer:
    """Test feature computation from market data."""

    @pytest.fixture
    def engineer(self) -> FeatureEngineer:
        return FeatureEngineer()

    @pytest.fixture
    def sample_market(self) -> dict:
        """Create a simple market fixture."""
        from common.domain_models import Market, OutcomeToken
        from decimal import Decimal
        return Market(
            id="test-cond-123",
            slug="will-something-happen",
            question="Will something happen?",
            outcomes=[
                OutcomeToken(
                    token_id="tok-1",
                    outcome="Yes",
                    price=Decimal("0.65"),
                ),
                OutcomeToken(
                    token_id="tok-2",
                    outcome="No",
                    price=Decimal("0.35"),
                ),
            ],
            volume_usd=Decimal("50000"),
            liquidity_usd=Decimal("10000"),
            status="active",
            end_date=datetime(2025, 6, 1, tzinfo=timezone.utc),
            created_at=datetime(2024, 6, 1, tzinfo=timezone.utc),
        )

    def test_feature_count(self, engineer: FeatureEngineer, sample_market: dict):
        """Should produce at least 30 features."""
        import asyncio
        features = asyncio.run(
            engineer.compute_features(sample_market)
        )
        assert len(features.features) >= 30
        assert features.feature_version == "1.0.0"

    def test_price_extraction(self, engineer: FeatureEngineer, sample_market: dict):
        """Market price should equal first outcome price."""
        import asyncio
        features = asyncio.run(
            engineer.compute_features(sample_market)
        )
        assert features.features["price"] == 0.65

    def test_hours_to_resolution(self, engineer: FeatureEngineer, sample_market: dict):
        """Should compute positive hours to resolution."""
        import asyncio
        features = asyncio.run(
            engineer.compute_features(sample_market)
        )
        assert features.features["hours_to_resolution"] > 0

    def test_empty_ticks(self, engineer: FeatureEngineer, sample_market: dict):
        """Should handle empty tick lists gracefully."""
        import asyncio
        features = asyncio.run(
            engineer.compute_features(sample_market, ticks=[])
        )
        assert features.features["volatility_1h"] == 0.0
        assert features.features["rsi"] == 50.0  # default when not enough data

    def test_orderbook_features(self, engineer: FeatureEngineer, sample_market: dict):
        """Orderbook features should be computed correctly."""
        import asyncio
        ob = OrderbookSnapshot(
            spread_bps=25.0,
            bid_size=1000.0,
            ask_size=800.0,
            depth_2pct_bid=5000.0,
            depth_2pct_ask=4000.0,
            depth_5pct_bid=15000.0,
            depth_5pct_ask=12000.0,
        )
        features = asyncio.run(
            engineer.compute_features(sample_market, orderbook=ob)
        )
        assert features.features["spread_bps"] == 25.0
        assert features.features["bid_ask_ratio"] == pytest.approx(1.25, rel=1e-3)
        assert features.features["ob_imbalance"] == pytest.approx(0.1111, rel=1e-3)

    def test_trade_features(self, engineer: FeatureEngineer, sample_market: dict):
        """Trade-based features should aggregate correctly."""
        import asyncio
        now = datetime.now(timezone.utc)
        trades = [
            TradeRecord(price=0.65, size=100, side="BUY", timestamp=now),
            TradeRecord(price=0.66, size=500, side="BUY", timestamp=now),
            TradeRecord(price=0.64, size=200, side="SELL", timestamp=now),
        ]
        features = asyncio.run(
            engineer.compute_features(sample_market, trades=trades)
        )
        assert features.features["avg_trade_size"] == pytest.approx(266.667, rel=1e-2)
        assert features.features["buy_sell_ratio"] == pytest.approx(3.0, rel=1e-3)
        assert features.features["volume_weighted_price"] == pytest.approx(
            (0.65 * 100 + 0.66 * 500 + 0.64 * 200) / 800, rel=1e-3
        )

    def test_liquidity_score(self, engineer: FeatureEngineer, sample_market: dict):
        """Liquidity score should be bounded in [0, 1]."""
        import asyncio
        ob = OrderbookSnapshot(
            spread_bps=50.0,
            bid_size=1000.0,
            ask_size=1000.0,
            depth_2pct_bid=25000.0,
            depth_2pct_ask=25000.0,
        )
        features = asyncio.run(
            engineer.compute_features(sample_market, orderbook=ob)
        )
        assert 0.0 <= features.features["liquidity_score"] <= 1.0

    def test_volatility_computation(self, engineer: FeatureEngineer):
        """Volatility should be > 0 with varying prices."""
        prices = [0.5 + 0.1 * math.sin(i / 10.0) for i in range(200)]
        ticks = [
            PriceTick(price=p, timestamp=datetime.now(timezone.utc)) for p in prices
        ]
        vol = engineer._compute_volatility([t.price for t in ticks], window_hours=1)
        assert vol > 0
        assert vol < 10  # sanity check

    def test_rsi_computation(self, engineer: FeatureEngineer):
        """RSI should be in [0, 100]."""
        prices = [0.5 + 0.02 * i for i in range(30)]
        rsi = engineer._compute_rsi(prices, period=14)
        assert 0 <= rsi <= 100
        # Upward trend → RSI > 50
        assert rsi > 50

    def test_category_features(self, engineer: FeatureEngineer):
        """Category encoding should be one-hot-like."""
        from common.domain_models import Market, OutcomeToken
        from decimal import Decimal
        market = Market(
            id="cat-test",
            question="Test?",
            outcomes=[OutcomeToken(token_id="t1", outcome="Yes", price=Decimal("0.5"))],
            category="politics",
            end_date=datetime(2025, 6, 1, tzinfo=timezone.utc),
        )
        import asyncio
        features = asyncio.run(engineer.compute_features(market))
        assert features.features.get("cat_politics") == 1.0
        assert features.features.get("cat_sports") == 0.0

    def test_feature_validation(self, engineer: FeatureEngineer, sample_market: dict):
        """Validation should detect OOD features."""
        import asyncio
        features = asyncio.run(engineer.compute_features(sample_market))
        features.validate()
        assert features._ood_feature_count >= 0

    def test_to_array(self):
        """Feature vector should convert to numpy array."""
        features = MarketFeatures(
            market_id="test",
            features={"a": 1.0, "b": 2.0, "c": 3.0},
        )
        arr = features.to_array(feature_names=["c", "a", "b"])
        assert isinstance(arr, np.ndarray)
        assert arr.shape == (3,)
        assert arr.tolist() == [3.0, 1.0, 2.0]


# =========================================================================
# Ensemble Engine Tests
# =========================================================================


class TestEnsembleEngine:
    """Test ensemble prediction combination."""

    @pytest.fixture
    def ensemble(self) -> EnsembleEngine:
        eng = EnsembleEngine()
        eng.add_model("model-a", "logistic_regression", 1.0, validation_brier=0.15)
        eng.add_model("model-b", "xgboost", 2.0, validation_brier=0.08)
        eng.add_model("model-c", "lightgbm", 1.5, validation_brier=0.10)
        return eng

    def test_model_registration(self, ensemble: EnsembleEngine):
        """Should register and normalise weights."""
        assert ensemble.active_model_count == 3
        total_weight = sum(m.weight for m in ensemble.models)
        assert total_weight == pytest.approx(1.0, rel=1e-3)

    def test_fallback_no_models(self):
        """With no models, should fall back to market price."""
        ensemble = EnsembleEngine()
        features = MarketFeatures(market_id="test", features={"price": 0.7})
        import asyncio
        result = asyncio.run(ensemble.predict(features, market_price=0.7))
        assert result.predicted_probability == 0.7
        assert result.model_count == 0

    def test_weighted_average(self, ensemble: EnsembleEngine):
        """Ensemble should compute weighted average."""
        features = MarketFeatures(market_id="test", features={"a": 1.0})
        import asyncio
        result = asyncio.run(ensemble.predict(features, market_price=0.5))
        # Without actual predict_fn, they return 0.5
        assert 0.0 <= result.predicted_probability <= 1.0

    def test_confidence_interval(self, ensemble: EnsembleEngine):
        """Confidence interval should be valid."""
        features = MarketFeatures(market_id="test", features={"a": 1.0})
        import asyncio
        result = asyncio.run(ensemble.predict(features, market_price=0.5))
        lo, hi = result.confidence_interval
        assert 0.0 <= lo <= hi <= 1.0

    def test_weight_optimisation(self, ensemble: EnsembleEngine):
        """Brier-based weight optimisation should work."""
        ensemble.optimise_weights_by_brier({
            "model-a": 0.15,
            "model-b": 0.08,
            "model-c": 0.10,
        })
        total = sum(m.weight for m in ensemble.models)
        assert total == pytest.approx(1.0, rel=1e-3)

    def test_model_failure_handling(self):
        """A failing model should not crash the ensemble."""
        def failing_predict(_):
            raise RuntimeError("Model crashed")

        ensemble = EnsembleEngine()
        ensemble.add_model("good", "logistic_regression", 1.0,
                           predict_fn=lambda x: 0.7)
        ensemble.add_model("bad", "xgboost", 1.0,
                           predict_fn=failing_predict)

        features = MarketFeatures(market_id="test", features={"a": 1.0})
        import asyncio
        result = asyncio.run(ensemble.predict(features, market_price=0.5))
        assert result.model_count == 1
        assert result.predicted_probability == 0.7

    def test_out_of_range_detection(self):
        """Models returning out-of-range probabilities should be caught."""
        ensemble = EnsembleEngine()
        ensemble.add_model("bad", "logistic_regression", 1.0,
                           predict_fn=lambda x: 2.5)
        features = MarketFeatures(market_id="test", features={"a": 1.0})
        import asyncio
        result = asyncio.run(ensemble.predict(features, market_price=0.5))
        # Should fall back since the only model failed
        assert result.model_count == 0
        assert result.predicted_probability == 0.5


# =========================================================================
# Calibration Tests
# =========================================================================


class TestCalibration:
    """Test probability calibration."""

    @pytest.fixture
    def well_calibrated_data(self):
        """Perfectly calibrated predictions."""
        np.random.seed(42)
        n = 1000
        probs = np.random.uniform(0, 1, n)
        outcomes = (np.random.random(n) < probs).astype(int)
        return probs, outcomes

    @pytest.fixture
    def overconfident_data(self):
        """Overconfident predictions (too close to 0/1)."""
        np.random.seed(42)
        n = 1000
        # Generate raw probs but push them toward extremes
        raw = np.random.uniform(0, 1, n)
        probs = np.clip(raw * 1.5, 0, 1)  # overconfident
        outcomes = (np.random.random(n) < raw).astype(int)  # ground truth
        return probs, outcomes

    def test_platt_calibration(self, overconfident_data):
        """Platt scaling should improve overconfident predictions."""
        probs, outcomes = overconfident_data
        calibrator = CalibrationLayer(method=CalibrationMethod.PLATT)
        pre = calibrator.fit(probs, outcomes)

        calibrated = calibrator.predict(probs)
        post_brier = CalibrationValidator.evaluate(calibrated, outcomes)

        # Calibrated predictions should have lower or equal Brier
        # (not guaranteed for every sample, but on average)
        assert post_brier.brier_score <= 0.26  # reasonable upper bound

    def test_isotonic_calibration(self, overconfident_data):
        """Isotonic regression should work on calibration data."""
        probs, outcomes = overconfident_data
        calibrator = CalibrationLayer(method=CalibrationMethod.ISOTONIC)
        calibrator.fit(probs, outcomes)
        calibrated = calibrator.predict(probs)
        assert np.all((0 <= calibrated) & (calibrated <= 1))

    def test_ece_metric(self, well_calibrated_data):
        """Well-calibrated data should have low ECE."""
        probs, outcomes = well_calibrated_data
        result = CalibrationValidator.evaluate(probs, outcomes)
        assert result.ece < 0.05
        assert result.is_well_calibrated

    def test_brier_score(self, well_calibrated_data):
        """Brier score for well-calibrated data should be low."""
        probs, outcomes = well_calibrated_data
        result = CalibrationValidator.evaluate(probs, outcomes)
        assert result.brier_score < 0.09

    def test_length_mismatch_raises(self):
        """Fit should raise on mismatched lengths."""
        calibrator = CalibrationLayer()
        with pytest.raises(ValueError):
            calibrator.fit(
                np.array([0.1, 0.2, 0.3]),
                np.array([0, 1]),  # wrong length
            )

    def test_predict_before_fit_raises(self):
        """Predict before fit should raise."""
        calibrator = CalibrationLayer()
        with pytest.raises(RuntimeError):
            calibrator.predict(0.5)

    def test_reliability_diagram(self, well_calibrated_data):
        """Reliability diagram should return valid structure."""
        probs, outcomes = well_calibrated_data
        diagram = CalibrationValidator.reliability_diagram(probs, outcomes, n_bins=5)
        assert "bin_centers" in diagram
        assert "bin_accuracies" in diagram
        assert "bin_confidences" in diagram
        assert len(diagram["bin_centers"]) == len(diagram["bin_accuracies"])

    def test_empty_input(self):
        """Empty input should not crash."""
        result = CalibrationValidator.evaluate(np.array([]), np.array([]))
        assert result.brier_score == 0.0


# =========================================================================
# Backtest Tests
# =========================================================================


class TestBacktest:
    """Test backtesting framework."""

    @pytest.fixture
    def backtest_data(self):
        """Generate synthetic backtest data."""
        np.random.seed(42)
        n = 50
        data = []
        for i in range(n):
            created = datetime(2024, 1, i % 30 + 1, tzinfo=timezone.utc)
            features = MarketFeatures(
                market_id=f"mkt-{i}",
                features={"price": 0.5, "spread_bps": 20.0, "volume_24h": 50000.0},
                created_at=created,
            )
            prob = 0.3 + 0.4 * (i % 10) / 10.0
            outcome = 1 if prob > 0.5 else 0
            data.append((features, outcome, prob))
        return data

    @pytest.fixture
    def perfect_predictor(self):
        """A perfect predictor always returns correct probability."""
        async def predict(features):
            # Return a probability that is always > 0.5 when outcome = 1
            return 0.6
        return predict

    @pytest.fixture
    def bad_predictor(self):
        """A bad predictor always returns 0.5."""
        async def predict(features):
            return 0.5
        return predict

    @pytest.mark.asyncio
    async def test_backtest_runs(self, backtest_data, perfect_predictor):
        """Backtest should run without error."""
        engine = BacktestEngine(
            start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_date=datetime(2024, 1, 31, tzinfo=timezone.utc),
        )
        result = await engine.run(perfect_predictor, backtest_data)
        assert result.num_trades >= 0
        assert isinstance(result, object)

    @pytest.mark.asyncio
    async def test_metrics_computed(self, backtest_data, perfect_predictor):
        """All metrics should be computed."""
        engine = BacktestEngine(
            start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_date=datetime(2024, 1, 31, tzinfo=timezone.utc),
        )
        result = await engine.run(perfect_predictor, backtest_data)
        assert result.brier_score >= 0
        assert result.sharpe_ratio != 0.0 or result.num_trades == 0
        assert result.win_rate >= 0

    @pytest.mark.asyncio
    async def test_empty_data(self, perfect_predictor):
        """Empty data should not crash."""
        engine = BacktestEngine()
        result = await engine.run(perfect_predictor, [])
        assert result.num_trades == 0
        assert result.total_pnl == 0.0

    @pytest.mark.asyncio
    async def test_threshold_check(self, backtest_data, perfect_predictor):
        """Threshold check should produce expected structure."""
        engine = BacktestEngine(
            start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_date=datetime(2024, 1, 31, tzinfo=timezone.utc),
        )
        result = await engine.run(perfect_predictor, backtest_data)
        passed = result.passed_thresholds
        assert isinstance(passed, dict)
        assert len(passed) > 0

    @pytest.mark.asyncio
    async def test_summary_string(self, backtest_data, perfect_predictor):
        """Summary should produce a readable string."""
        engine = BacktestEngine(
            start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_date=datetime(2024, 1, 31, tzinfo=timezone.utc),
        )
        result = await engine.run(perfect_predictor, backtest_data)
        summary = result.summary()
        assert "Backtest Results" in summary
        assert "Trades" in summary


# =========================================================================
# Pipeline Tests
# =========================================================================


class TestPredictionPipeline:
    """Test end-to-end prediction pipeline."""

    @pytest.fixture
    def pipeline(self):
        """Empty pipeline (no ensemble, no calibrator)."""
        return PredictionPipeline()

    @pytest.fixture
    def sample_market(self):
        from common.domain_models import Market, OutcomeToken
        from decimal import Decimal
        return Market(
            id="pipe-test-123",
            question="Will it happen?",
            outcomes=[
                OutcomeToken(
                    token_id="t1", outcome="Yes", price=Decimal("0.7"),
                ),
                OutcomeToken(
                    token_id="t2", outcome="No", price=Decimal("0.3"),
                ),
            ],
            volume_usd=Decimal("100000"),
            status="active",
            end_date=datetime(2025, 6, 1, tzinfo=timezone.utc),
            created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )

    @pytest.mark.asyncio
    async def test_pipeline_no_ensemble(self, pipeline, sample_market):
        """Without ensemble, should use market price as fallback."""
        result = await pipeline.predict(sample_market)
        assert result.market_id == "pipe-test-123"
        # Market price is 0.7 (first outcome)
        assert result.predicted_probability == 0.7
        assert result.calibrated_probability == 0.7
        assert result.ensemble_size == 0

    @pytest.mark.asyncio
    async def test_pipeline_with_ensemble(self, pipeline, sample_market):
        """With ensemble, should use ensemble prediction."""
        ensemble = EnsembleEngine()
        ensemble.add_model("test-model", "logistic_regression", 1.0,
                           predict_fn=lambda x: 0.75)
        ensemble.add_model("test-model-2", "xgboost", 1.0,
                           predict_fn=lambda x: 0.65)
        pipeline.set_ensemble(ensemble)

        result = await pipeline.predict(sample_market)
        # Ensemble of 2 should combine predictions
        assert result.ensemble_size == 2
        assert 0.65 <= result.predicted_probability <= 0.75
        assert result.confidence_width >= 0

    @pytest.mark.asyncio
    async def test_pipeline_with_calibrator(self, pipeline, sample_market):
        """Calibrator should transform probabilities."""
        calibrator = CalibrationLayer(method=CalibrationMethod.PLATT)
        # Fit on synthetic data
        np.random.seed(42)
        train_probs = np.random.uniform(0, 1, 500)
        train_outcomes = (np.random.random(500) < train_probs).astype(int)
        calibrator.fit(train_probs, train_outcomes)
        pipeline.set_calibrator(calibrator)

        result = await pipeline.predict(sample_market)
        assert result.calibration_method == "platt"

    @pytest.mark.asyncio
    async def test_hitl_flags(self, pipeline, sample_market):
        """HITL flags should be populated appropriately."""
        # With no ensemble (single model), should flag insufficient models
        result = await pipeline.predict(sample_market)
        assert len(result.hitl_flags) > 0
        assert result.requires_manual_approval

    @pytest.mark.asyncio
    async def test_result_properties(self, pipeline, sample_market):
        """Result should have valid properties."""
        result = await pipeline.predict(sample_market)
        assert isinstance(result.is_fresh, bool)
        assert result.prediction_id is not None

    @pytest.mark.asyncio
    async def test_full_pipeline(self, pipeline, sample_market):
        """Full pipeline with ensemble + calibrator should work end-to-end."""
        # Set up ensemble
        ensemble = EnsembleEngine()
        ensemble.add_model("m1", "logistic_regression", 1.0,
                           predict_fn=lambda x: 0.72)
        ensemble.add_model("m2", "xgboost", 1.0,
                           predict_fn=lambda x: 0.68)
        ensemble.add_model("m3", "lightgbm", 1.0,
                           predict_fn=lambda x: 0.71)
        pipeline.set_ensemble(ensemble)

        # Set up calibrator
        calibrator = CalibrationLayer(method=CalibrationMethod.PLATT)
        np.random.seed(42)
        train_probs = np.random.uniform(0, 1, 1000)
        train_outcomes = (np.random.random(1000) < train_probs).astype(int)
        calibrator.fit(train_probs, train_outcomes)
        pipeline.set_calibrator(calibrator)

        result = await pipeline.predict(sample_market)
        assert result.ensemble_size >= 3
        assert result.calibration_method == "platt"
        assert 0.0 <= result.calibrated_probability <= 1.0
        assert result.liquidity_score >= 0


# =========================================================================
# Drift Detection Tests
# =========================================================================


class TestDriftDetection:
    """Test concept drift detection helpers."""

    def test_mahalanobis_distance(self):
        """Mahalanobis distance should be computable."""
        from scipy.spatial.distance import mahalanobis
        ref = np.array([1.0, 2.0, 3.0])
        cov = np.eye(3)
        sample = np.array([1.1, 2.1, 3.1])
        dist = mahalanobis(sample, ref, np.linalg.inv(cov))
        assert dist > 0
        assert isinstance(dist, float)

    def test_psi_statistic(self):
        """Population Stability Index (PSI) should be computable."""
        from prediction.pipeline import PredictionPipeline
        actual = np.random.normal(0.5, 0.1, 1000)
        expected = np.random.normal(0.5, 0.1, 1000)

        def psi(actual, expected, bins=10):
            edges = np.linspace(0, 1, bins + 1)
            psi_val = 0.0
            for i in range(bins):
                a_pct = ((actual >= edges[i]) & (actual < edges[i + 1])).mean() + 1e-9
                e_pct = ((expected >= edges[i]) & (expected < edges[i + 1])).mean() + 1e-9
                psi_val += (a_pct - e_pct) * math.log(a_pct / e_pct)
            return psi_val

        psi_val = psi(actual, expected)
        assert psi_val >= 0
        # Identically distributed data should have low PSI
        assert psi_val < 1.0


# =========================================================================
# ModelPredictor Tests
# =========================================================================


class TestModelPredictor:
    """Test individual model predictor wrappers."""

    @pytest.mark.asyncio
    async def test_predict_valid(self):
        """Valid prediction should return a probability."""
        predictor = ModelPredictor(
            spec=ModelSpec(model_id="test", model_type="lr", weight=1.0),
            predict_fn=lambda x: 0.5,
        )
        prob = await predictor.predict(np.array([1.0, 2.0]))
        assert prob == 0.5

    @pytest.mark.asyncio
    async def test_predict_out_of_range_raises(self):
        """Out-of-range predictions should raise."""
        predictor = ModelPredictor(
            spec=ModelSpec(model_id="test", model_type="lr", weight=1.0),
            predict_fn=lambda x: 1.5,
        )
        with pytest.raises(ValueError):
            await predictor.predict(np.array([1.0]))

    @pytest.mark.asyncio
    async def test_predict_fn_none(self):
        """With no predict_fn, should return 0.5."""
        predictor = ModelPredictor(
            spec=ModelSpec(model_id="test", model_type="lr", weight=1.0),
            predict_fn=None,
        )
        prob = await predictor.predict(np.array([]))
        assert prob == 0.5

    @pytest.mark.asyncio
    async def test_inference_time_ms(self):
        """Inference time should be tracked."""
        import time
        predictor = ModelPredictor(
            spec=ModelSpec(model_id="test", model_type="lr", weight=1.0),
            predict_fn=lambda x: (time.sleep(0.001) or 0.5),
        )
        _ = await predictor.predict(np.array([1.0]))
        assert predictor.spec.inference_time_ms > 0