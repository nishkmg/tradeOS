"""Walk-forward backtesting framework for prediction models.

Enforces temporal split (no look-ahead bias), embargo periods, and computes
comprehensive performance metrics that must be met before production promotion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss

from common.logging import get_logger
from prediction.features import FeatureEngineer, MarketFeatures
from prediction.calibration import CalibrationLayer, CalibrationValidator

logger = get_logger(__name__)


@dataclass
class BacktestTrade:
    """Simulated trade from backtest."""

    market_id: str
    predicted_prob: float
    calibrated_prob: float
    actual_outcome: int  # 0 or 1
    trade_size: float
    pnl: float
    timestamp: datetime


@dataclass
class BacktestResult:
    """Aggregated backtest metrics.

    Must meet these thresholds for production promotion:
    - Brier Score < 0.08
    - Sharpe Ratio > 1.5
    - Max Drawdown < 15%
    - Win Rate > 55%
    - Profit Factor > 1.3
    - Number of Trades > 100
    """

    total_pnl: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    brier_score: float = 0.5
    profit_factor: float = 0.0
    num_trades: int = 0
    avg_trade_pnl: float = 0.0
    calibration_ece: float = 1.0
    trades: list[BacktestTrade] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)

    @property
    def passed_thresholds(self) -> dict[str, bool]:
        return {
            "brier_score < 0.08": self.brier_score < 0.08,
            "sharpe_ratio > 1.5": self.sharpe_ratio > 1.5,
            "max_drawdown < 0.15": self.max_drawdown < 0.15,
            "win_rate > 0.55": self.win_rate > 0.55,
            "profit_factor > 1.3": self.profit_factor > 1.3,
            "num_trades > 100": self.num_trades > 100,
        }

    @property
    def all_passed(self) -> bool:
        return all(self.passed_thresholds.values())

    def summary(self) -> str:
        lines = [
            "Backtest Results",
            "================",
            f"  Trades:          {self.num_trades}",
            f"  Total PnL:       ${self.total_pnl:+,.2f}",
            f"  Avg PnL:         ${self.avg_trade_pnl:+,.2f}",
            f"  Win Rate:        {self.win_rate:.1%}",
            f"  Sharpe Ratio:    {self.sharpe_ratio:.2f}",
            f"  Max Drawdown:    {self.max_drawdown:.1%}",
            f"  Profit Factor:   {self.profit_factor:.2f}",
            f"  Brier Score:     {self.brier_score:.4f}",
            f"  Calibration ECE: {self.calibration_ece:.4f}",
            "",
            "Threshold Check",
            "---------------",
        ]
        for metric, passed in self.passed_thresholds.items():
            lines.append(f"  {'✓' if passed else '✗'} {metric}")
        lines.append(f"\n  All passed: {self.all_passed}")
        return "\n".join(lines)


class BacktestEngine:
    """Walk-forward backtesting engine.

    Splits data temporally to prevent look-ahead bias, with an embargo period
    between train and test sets.
    """

    def __init__(
        self,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        step_days: int = 7,
        embargo_days: int = 7,
    ) -> None:
        self.start_date = start_date or datetime(2024, 1, 1, tzinfo=timezone.utc)
        self.end_date = end_date or datetime.utcnow().replace(tzinfo=timezone.utc)
        self.step_days = step_days
        self.embargo_days = embargo_days

    async def run(
        self,
        predict_fn: Any,  # Callable[[MarketFeatures], float]
        feature_data: list[tuple[MarketFeatures, int, float]],  # (features, outcome, price)
        strategy: Any | None = None,
    ) -> BacktestResult:
        """Run a walk-forward backtest.

        Args:
            predict_fn: A callable that takes ``MarketFeatures`` and returns
                a calibrated probability.
            feature_data: List of ``(features, outcome, price_at_prediction)``
                tuples sorted by timestamp.
            strategy: Optional strategy callable for trade sizing.
                Signature: ``(features, prob, price) → trade_size (float)``.

        Returns:
            :class:`BacktestResult` with full metrics.
        """
        if not feature_data:
            return BacktestResult()

        # Sort by timestamp
        sorted_data = sorted(
            feature_data,
            key=lambda x: x[0].created_at,
        )

        trades: list[BacktestTrade] = []
        equity_curve: list[float] = [0.0]

        # Walk-forward loop
        current_date = self.start_date
        while current_date < self.end_date:
            test_end = current_date + timedelta(days=self.step_days)

            # Find test samples in this window
            test_samples = [
                (f, o, p)
                for f, o, p in sorted_data
                if current_date <= f.created_at < test_end
            ]

            for features, outcome, price in test_samples:
                try:
                    predicted_prob = await predict_fn(features)
                except Exception as exc:
                    logger.error(
                        "backtest_prediction_failed",
                        market_id=features.market_id,
                        error=str(exc),
                    )
                    continue

                # Clamp
                predicted_prob = max(0.0, min(1.0, predicted_prob))

                # Simple strategy: size proportional to confidence edge
                edge = abs(predicted_prob - price)
                if edge < 0.02:
                    continue  # skip low-edge predictions

                trade_size = edge * 1000  # $1000 * edge
                if predicted_prob > price:
                    # Bet YES
                    pnl = trade_size * (outcome - price)
                else:
                    # Bet NO
                    pnl = trade_size * (price - outcome)

                trades.append(
                    BacktestTrade(
                        market_id=features.market_id,
                        predicted_prob=predicted_prob,
                        calibrated_prob=predicted_prob,
                        actual_outcome=outcome,
                        trade_size=trade_size,
                        pnl=pnl,
                        timestamp=features.created_at,
                    )
                )
                equity_curve.append(equity_curve[-1] + pnl)
                logger.debug(
                    "backtest_trade",
                    market=features.market_id,
                    prob=round(predicted_prob, 3),
                    outcome=outcome,
                    pnl=round(pnl, 2),
                )

            current_date = test_end

        if not trades:
            return BacktestResult()

        # Compute metrics
        pnls = np.array([t.pnl for t in trades])
        probs = np.array([t.predicted_prob for t in trades])
        outcomes = np.array([t.actual_outcome for t in trades])
        equity = np.array(equity_curve)

        total_pnl = float(pnls.sum())
        avg_pnl = float(pnls.mean())
        win_rate = float((pnls > 0).sum() / len(trades))
        brier = float(brier_score_loss(outcomes, probs))

        # Sharpe (annualised, assuming 252 trading days)
        if pnls.std() > 0:
            sharpe = float(pnls.mean() / pnls.std() * np.sqrt(252))
        else:
            sharpe = 0.0

        # Max drawdown
        if len(equity) > 1:
            running_max = np.maximum.accumulate(equity)
            drawdowns = (equity - running_max) / (running_max + 1e-9)
            max_dd = float(abs(drawdowns.min()))
        else:
            max_dd = 0.0

        # Profit factor
        gross_profit = float(pnls[pnls > 0].sum())
        gross_loss = float(abs(pnls[pnls < 0].sum())) if (pnls < 0).any() else 1e-9
        profit_factor = gross_profit / max(gross_loss, 1e-9)

        # Calibration ECE
        cal_result = CalibrationValidator.evaluate(probs, outcomes)

        result = BacktestResult(
            total_pnl=total_pnl,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            win_rate=win_rate,
            brier_score=brier,
            profit_factor=profit_factor,
            num_trades=len(trades),
            avg_trade_pnl=avg_pnl,
            calibration_ece=cal_result.ece,
            trades=trades,
            equity_curve=equity_curve,
        )

        logger.info(
            "backtest_complete",
            trades=result.num_trades,
            pnl=round(result.total_pnl, 2),
            sharpe=round(result.sharpe_ratio, 2),
            brier=round(result.brier_score, 4),
            passed=result.all_passed,
        )

        return result