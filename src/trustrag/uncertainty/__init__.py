"""Uncertainty estimation, confidence calibration, and selective refusal modules."""

from trustrag.uncertainty.calibration import (
    ALLOWED_CALIBRATION_TARGETS,
    CalibrationMethod,
    CalibrationTarget,
    GroupedFold,
    IdentityUncalibrated,
    IsotonicCalibrator,
    PlattScaler,
    TemperatureScaler,
    create_calibrator,
    make_question_grouped_folds,
    require_manual_review_for_calibration,
    run_grouped_cv_calibration,
)
from trustrag.uncertainty.estimator import (
    DEFAULT_SIGNAL_WEIGHTS,
    CompositeUncertaintyEstimator,
)
from trustrag.uncertainty.refusal import (
    DecisionAction,
    DecisionPolicy,
    RefusalDecision,
)

__all__ = [
    "ALLOWED_CALIBRATION_TARGETS",
    "DEFAULT_SIGNAL_WEIGHTS",
    "CalibrationMethod",
    "CalibrationTarget",
    "CompositeUncertaintyEstimator",
    "DecisionAction",
    "DecisionPolicy",
    "GroupedFold",
    "IdentityUncalibrated",
    "IsotonicCalibrator",
    "PlattScaler",
    "RefusalDecision",
    "TemperatureScaler",
    "create_calibrator",
    "make_question_grouped_folds",
    "require_manual_review_for_calibration",
    "run_grouped_cv_calibration",
]
