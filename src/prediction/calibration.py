"""Calibration layer for probability outputs.

Transforms raw model probabilities into well-calibrated probability estimates
using Platt scaling, isotonic regression, or beta calibration.

All models with ECE > 0.05 must be recalibrated before production use.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from common.logging import get_logger

logger = get_logger(__name__)


class CalibrationMethod(str, Enum):
    """Supported calibration methods."""

    PLATT = "platt"  # Logistic regression on model outputs
    ISOTONIC = "isotonic"  # Non-parametric monotonic calibration
    BETA = "beta"  # Beta calibration (for predictions near 0/1)
    TEMPERATURE = "temperature"  # Single-parameter scaling
    NONE = "none"  # No calibration (identity mapping)


@dataclass
class CalibrationResult:
    """Result of a calibration evaluation."""

    ece: float  # Expected Calibration Error
    brier_score: float
    method_used: CalibrationMethod
    is_well_calibrated: bool
    n_bins: int = 10


class CalibrationLayer:
    """Probability calibration using sklearn.

    Usage::

        calibrator = CalibrationLayer(method=CalibrationMethod.PLATT)
        calibrator.fit(predicted_probs, actual_outcomes)
        calibrated = calibrator.predict(raw_probs)
    """

    def __init__(
        self,
        method: CalibrationMethod = CalibrationMethod.PLATT,
        ece_threshold: float = 0.05,
        brier_threshold: float = 0.08,
    ) -> None:
        self.method = method
        self.ece_threshold = ece_threshold
        self.brier_threshold = brier_threshold
        self._calibrator: object = None  # sklearn calibrator
        self._fitted: bool = False

    def fit(
        self,
        predicted_probabilities: np.ndarray,
        actual_outcomes: np.ndarray,
    ) -> CalibrationResult:
        """Fit the calibration model.

        Args:
            predicted_probabilities: 1-D array of raw model probabilities.
            actual_outcomes: 1-D array of binary outcomes (0 or 1).

        Returns:
            A :class:`CalibrationResult` with pre-fit evaluation metrics.

        Raises:
            ValueError: If input arrays have mismatched lengths.
        """
        if len(predicted_probabilities) != len(actual_outcomes):
            raise ValueError(
                f"Length mismatch: {len(predicted_probabilities)} vs "
                f"{len(actual_outcomes)}"
            )

        # Evaluate pre-calibration
        pre_result = CalibrationValidator.evaluate(
            predicted_probabilities, actual_outcomes
        )
        logger.info(
            "calibration_pre_fit",
            method=self.method.value,
            pre_ece=round(pre_result.ece, 4),
            pre_brier=round(pre_result.brier_score, 4),
        )

        # Fit calibrator
        X = predicted_probabilities.reshape(-1, 1)

        if self.method == CalibrationMethod.PLATT:
            cal = LogisticRegression(C=1.0, solver="lbfgs")
            cal.fit(X, actual_outcomes)
            self._calibrator = cal

        elif self.method == CalibrationMethod.ISOTONIC:
            cal = IsotonicRegression(out_of_bounds="clip")
            cal.fit(predicted_probabilities, actual_outcomes)
            self._calibrator = cal

        elif self.method == CalibrationMethod.NONE:
            self._calibrator = None

        else:
            # Fall back to Platt for unsupported methods
            logger.warning(
                "calibration_method_fallback",
                requested=self.method.value,
                fallback="platt",
            )
            cal = LogisticRegression(C=1.0, solver="lbfgs")
            cal.fit(X, actual_outcomes)
            self._calibrator = cal
            self.method = CalibrationMethod.PLATT

        self._fitted = True

        return pre_result

    def predict(self, probabilities: np.ndarray | float) -> np.ndarray:
        """Calibrate probabilities.

        Args:
            probabilities: Raw probabilities to calibrate.

        Returns:
            Calibrated probabilities in [0, 1].

        Raises:
            RuntimeError: If calibrator has not been fitted.
        """
        if not self._fitted:
            raise RuntimeError("CalibrationLayer has not been fitted yet")

        if isinstance(probabilities, (int, float)):
            probabilities = np.array([float(probabilities)])

        if self._calibrator is None or self.method == CalibrationMethod.NONE:
            return np.clip(probabilities, 0.0, 1.0)

        if self.method == CalibrationMethod.PLATT:
            cal = self._calibrator  # type: LogisticRegression
            return cal.predict_proba(probabilities.reshape(-1, 1))[:, 1]

        if self.method == CalibrationMethod.ISOTONIC:
            cal = self._calibrator  # type: IsotonicRegression
            return cal.predict(probabilities)

        # Fallback: identity
        return np.clip(probabilities, 0.0, 1.0)

    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def method_name(self) -> str:
        return self.method.value


class CalibrationValidator:
    """Evaluate calibration quality using Brier score and ECE."""

    @staticmethod
    def evaluate(
        predictions: np.ndarray,
        outcomes: np.ndarray,
        n_bins: int = 10,
    ) -> CalibrationResult:
        """Compute calibration metrics.

        Args:
            predictions: Predicted probabilities.
            outcomes: Actual binary outcomes.
            n_bins: Number of equal-width bins for ECE calculation.

        Returns:
            :class:`CalibrationResult`.
        """
        if len(predictions) == 0:
            return CalibrationResult(
                ece=0.0,
                brier_score=0.0,
                method_used=CalibrationMethod.NONE,
                is_well_calibrated=False,
            )

        # Brier score
        brier = float(brier_score_loss(outcomes, predictions))

        # Expected Calibration Error
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            mask = (predictions >= bin_edges[i]) & (predictions < bin_edges[i + 1])
            if mask.sum() == 0:
                continue
            bin_conf = float(predictions[mask].mean())
            bin_acc = float(outcomes[mask].mean())
            ece += mask.sum() / len(predictions) * abs(bin_acc - bin_conf)

        is_well_calibrated = ece < 0.05 and brier < 0.08
        method = (
            CalibrationMethod.NONE if is_well_calibrated else CalibrationMethod.PLATT
        )

        return CalibrationResult(
            ece=ece,
            brier_score=brier,
            method_used=method,
            is_well_calibrated=is_well_calibrated,
            n_bins=n_bins,
        )

    @staticmethod
    def reliability_diagram(
        predictions: np.ndarray,
        outcomes: np.ndarray,
        n_bins: int = 10,
    ) -> dict[str, list[float]]:
        """Return data for plotting a reliability diagram.

        Returns:
            ``{"bin_centers": [...], "bin_accuracies": [...], "bin_confidences": [...]}``
        """
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        centers, accs, confs = [], [], []
        for i in range(n_bins):
            mask = (predictions >= bin_edges[i]) & (predictions < bin_edges[i + 1])
            if mask.sum() < 3:
                continue
            centers.append(float((bin_edges[i] + bin_edges[i + 1]) / 2))
            confs.append(float(predictions[mask].mean()))
            accs.append(float(outcomes[mask].mean()))
        return {
            "bin_centers": centers,
            "bin_accuracies": accs,
            "bin_confidences": confs,
        }