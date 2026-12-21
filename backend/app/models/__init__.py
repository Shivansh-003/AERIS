"""AERIS Machine Learning Baseline Models Package.

Exports baseline model wrappers, sequence loaders, flattening helpers,
and validation-driven tuning engines for XGBoost and LightGBM.
"""

from backend.app.models.baseline_config import (
    BaselineRunConfig,
    LightGBMBaselineConfig,
    TuningGridConfig,
    XGBoostBaselineConfig,
)
from backend.app.models.lightgbm_baseline import LightGBMBaselineModel
from backend.app.models.sequence_loader import (
    BaselineDataset,
    flatten_sequences,
    generate_flattened_feature_names,
    load_baseline_sequences,
)
from backend.app.models.tuning import (
    TuningSummary,
    TuningTrialResult,
    tune_lightgbm_baseline,
    tune_xgboost_baseline,
)
from backend.app.models.xgboost_baseline import XGBoostBaselineModel

__all__ = [
    "XGBoostBaselineConfig",
    "LightGBMBaselineConfig",
    "TuningGridConfig",
    "BaselineRunConfig",
    "BaselineDataset",
    "flatten_sequences",
    "generate_flattened_feature_names",
    "load_baseline_sequences",
    "XGBoostBaselineModel",
    "LightGBMBaselineModel",
    "TuningSummary",
    "TuningTrialResult",
    "tune_xgboost_baseline",
    "tune_lightgbm_baseline",
]
