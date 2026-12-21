"""AERIS Validation-Based Hyperparameter Tuning Engine.

Provides small, controlled hyperparameter search over discrete candidate grids
for XGBoost and LightGBM baselines, strictly using the validation split
for parameter selection and preventing any test-set leakage.
"""

import logging
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from backend.app.evaluation.metrics import calculate_regression_metrics
from backend.app.models.baseline_config import (
    LightGBMBaselineConfig,
    TuningGridConfig,
    XGBoostBaselineConfig,
)
from backend.app.models.lightgbm_baseline import LightGBMBaselineModel
from backend.app.models.xgboost_baseline import XGBoostBaselineModel

logger = logging.getLogger("aeris.models.tuning")


@dataclass
class TuningTrialResult:
    """Record of a single hyperparameter evaluation trial."""

    trial_idx: int
    params: Dict[str, Any]
    val_rmse: float
    val_mae: float
    val_r2: float
    best_iteration: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TuningSummary:
    """Summary report of hyperparameter tuning."""

    model_type: str
    num_trials: int
    best_params: Dict[str, Any]
    best_val_rmse: float
    best_val_mae: float
    trial_history: List[TuningTrialResult]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_type": self.model_type,
            "num_trials": self.num_trials,
            "best_params": self.best_params,
            "best_val_rmse": self.best_val_rmse,
            "best_val_mae": self.best_val_mae,
            "trial_history": [t.to_dict() for t in self.trial_history],
        }


def tune_xgboost_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    candidate_grid: Optional[List[Dict[str, Any]]] = None,
    base_config: Optional[XGBoostBaselineConfig] = None,
    feature_names: Optional[List[str]] = None,
) -> Tuple[XGBoostBaselineModel, TuningSummary]:
    """Execute validation-driven hyperparameter search for XGBoost baseline.

    Args:
        X_train: Flattened training features (N_train, 2460).
        y_train: Continuous training target AQI.
        X_val: Flattened validation features (N_val, 2460).
        y_val: Continuous validation target AQI.
        candidate_grid: Optional list of parameter override dictionaries.
        base_config: Optional base XGBoost config.
        feature_names: Optional feature column names.

    Returns:
        Tuple of (best_fitted_model, tuning_summary).
    """
    if candidate_grid is None:
        candidate_grid = TuningGridConfig().xgboost_grid
    if base_config is None:
        base_config = XGBoostBaselineConfig()

    logger.info(
        f"Starting XGBoost validation tuning across {len(candidate_grid)} candidates..."
    )

    history: List[TuningTrialResult] = []
    best_model: Optional[XGBoostBaselineModel] = None
    best_rmse = float("inf")
    best_params: Dict[str, Any] = {}
    best_mae = float("inf")

    for idx, param_override in enumerate(candidate_grid):
        cfg_dict = base_config.model_dump()
        cfg_dict.update(param_override)
        trial_cfg = XGBoostBaselineConfig(**cfg_dict)

        trial_model = XGBoostBaselineModel(
            config=trial_cfg, feature_names=feature_names
        )
        trial_model.fit(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            verbose=False,
        )

        preds_val = trial_model.predict(X_val)
        reg_metrics = calculate_regression_metrics(y_true=y_val, y_pred=preds_val)

        trial_res = TuningTrialResult(
            trial_idx=idx + 1,
            params=param_override,
            val_rmse=reg_metrics.rmse,
            val_mae=reg_metrics.mae,
            val_r2=reg_metrics.r2,
            best_iteration=trial_model._best_iteration,
        )
        history.append(trial_res)

        logger.info(
            f"Trial {idx + 1}/{len(candidate_grid)}: "
            f"Val RMSE={reg_metrics.rmse:.4f}, MAE={reg_metrics.mae:.4f} | "
            f"Params: {param_override}"
        )

        if reg_metrics.rmse < best_rmse:
            best_rmse = reg_metrics.rmse
            best_mae = reg_metrics.mae
            best_params = param_override
            best_model = trial_model

    if best_model is None:
        raise RuntimeError("Hyperparameter tuning yielded no valid models.")

    summary = TuningSummary(
        model_type="xgboost",
        num_trials=len(candidate_grid),
        best_params=best_params,
        best_val_rmse=best_rmse,
        best_val_mae=best_mae,
        trial_history=history,
    )

    logger.info(
        f"XGBoost tuning complete. Best Val RMSE: {best_rmse:.4f} with {best_params}"
    )
    return best_model, summary


def tune_lightgbm_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    candidate_grid: Optional[List[Dict[str, Any]]] = None,
    base_config: Optional[LightGBMBaselineConfig] = None,
    feature_names: Optional[List[str]] = None,
) -> Tuple[LightGBMBaselineModel, TuningSummary]:
    """Execute validation-driven hyperparameter search for LightGBM baseline.

    Args:
        X_train: Flattened training features (N_train, 2460).
        y_train: Continuous training target AQI.
        X_val: Flattened validation features (N_val, 2460).
        y_val: Continuous validation target AQI.
        candidate_grid: Optional list of parameter override dictionaries.
        base_config: Optional base LightGBM config.
        feature_names: Optional feature column names.

    Returns:
        Tuple of (best_fitted_model, tuning_summary).
    """
    if candidate_grid is None:
        candidate_grid = TuningGridConfig().lightgbm_grid
    if base_config is None:
        base_config = LightGBMBaselineConfig()

    logger.info(
        f"Starting LightGBM tuning across {len(candidate_grid)} candidates..."
    )

    history: List[TuningTrialResult] = []
    best_model: Optional[LightGBMBaselineModel] = None
    best_rmse = float("inf")
    best_params: Dict[str, Any] = {}
    best_mae = float("inf")

    for idx, param_override in enumerate(candidate_grid):
        cfg_dict = base_config.model_dump()
        cfg_dict.update(param_override)
        trial_cfg = LightGBMBaselineConfig(**cfg_dict)

        trial_model = LightGBMBaselineModel(
            config=trial_cfg, feature_names=feature_names
        )
        trial_model.fit(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            verbose=False,
        )

        preds_val = trial_model.predict(X_val)
        reg_metrics = calculate_regression_metrics(y_true=y_val, y_pred=preds_val)

        trial_res = TuningTrialResult(
            trial_idx=idx + 1,
            params=param_override,
            val_rmse=reg_metrics.rmse,
            val_mae=reg_metrics.mae,
            val_r2=reg_metrics.r2,
            best_iteration=trial_model._best_iteration,
        )
        history.append(trial_res)

        logger.info(
            f"Trial {idx + 1}/{len(candidate_grid)}: "
            f"Val RMSE={reg_metrics.rmse:.4f}, MAE={reg_metrics.mae:.4f} | "
            f"Params: {param_override}"
        )

        if reg_metrics.rmse < best_rmse:
            best_rmse = reg_metrics.rmse
            best_mae = reg_metrics.mae
            best_params = param_override
            best_model = trial_model

    if best_model is None:
        raise RuntimeError("Hyperparameter tuning yielded no valid models.")

    summary = TuningSummary(
        model_type="lightgbm",
        num_trials=len(candidate_grid),
        best_params=best_params,
        best_val_rmse=best_rmse,
        best_val_mae=best_mae,
        trial_history=history,
    )

    logger.info(
        f"LightGBM tuning complete. Best Val RMSE: {best_rmse:.4f} with {best_params}"
    )
    return best_model, summary
