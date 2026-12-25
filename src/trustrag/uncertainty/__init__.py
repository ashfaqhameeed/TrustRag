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
from trustrag.uncertainty.calibration_suite import (
    CIRCULAR_FORBIDDEN_TARGETS,
    NON_CIRCULAR_CALIBRATION_TARGETS,
    VALID_ABLATION_CONFIGS,
    AblationConfigId,
    AggregationFamily,
    CalibrationMode,
    build_offline_feature_rows,
    compute_aggregated_risk,
    run_nested_grouped_cv_calibration,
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
    "CIRCULAR_FORBIDDEN_TARGETS",
    "DEFAULT_SIGNAL_WEIGHTS",
    "NON_CIRCULAR_CALIBRATION_TARGETS",
    "VALID_ABLATION_CONFIGS",
    "AblationConfigId",
    "AggregationFamily",
    "CalibrationMethod",
    "CalibrationMode",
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
    "build_offline_feature_rows",
    "compute_aggregated_risk",
    "create_calibrator",
    "make_question_grouped_folds",
    "require_manual_review_for_calibration",
    "run_grouped_cv_calibration",
    "run_nested_grouped_cv_calibration",
]
