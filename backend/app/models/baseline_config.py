"""AERIS Baseline Model Configurations.

Defines Pydantic configuration schemas for tabular GBDT baselines
(XGBoost and LightGBM) and validation-driven hyperparameter tuning.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class XGBoostBaselineConfig(BaseModel):
    """Configuration schema for XGBoost Regressor baseline."""

    n_estimators: int = Field(
        default=300,
        ge=1,
        le=5000,
        description="Number of gradient boosted trees.",
    )
    learning_rate: float = Field(
        default=0.03,
        gt=0.0,
        le=1.0,
        description="Boosting learning rate (shrinkage).",
    )
    max_depth: int = Field(
        default=6,
        ge=1,
        le=20,
        description="Maximum tree depth for base learners.",
    )
    min_child_weight: float = Field(
        default=3.0,
        ge=0.0,
        description="Minimum sum of instance weight (hessian) in a child.",
    )
    subsample: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        description="Subsample ratio of the training instances.",
    )
    colsample_bytree: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        description="Subsample ratio of columns when constructing each tree.",
    )
    reg_alpha: float = Field(
        default=0.1,
        ge=0.0,
        description="L1 regularization term on weights.",
    )
    reg_lambda: float = Field(
        default=1.0,
        ge=0.0,
        description="L2 regularization term on weights.",
    )
    random_state: int = Field(
        default=42,
        description="Deterministic random seed for reproducibility.",
    )
    tree_method: str = Field(
        default="hist",
        description="Tree construction algorithm (e.g. 'hist' for high performance).",
    )
    early_stopping_rounds: Optional[int] = Field(
        default=25,
        ge=1,
        description="Rounds without validation loss improvement before stopping.",
    )
    eval_metric: str = Field(
        default="rmse",
        description="Evaluation metric for validation monitoring.",
    )
    n_jobs: int = Field(
        default=-1,
        description="Number of parallel threads (-1 to use all cores).",
    )

    def to_model_params(self) -> Dict[str, Any]:
        """Convert config to dictionary of keyword arguments for XGBRegressor."""
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
            "tree_method": self.tree_method,
            "early_stopping_rounds": self.early_stopping_rounds,
            "eval_metric": self.eval_metric,
            "n_jobs": self.n_jobs,
        }


class LightGBMBaselineConfig(BaseModel):
    """Configuration schema for LightGBM Regressor baseline."""

    n_estimators: int = Field(
        default=400,
        ge=1,
        le=5000,
        description="Number of boosting iterations.",
    )
    learning_rate: float = Field(
        default=0.03,
        gt=0.0,
        le=1.0,
        description="Boosting learning rate.",
    )
    num_leaves: int = Field(
        default=31,
        ge=2,
        le=1024,
        description="Maximum tree leaves for base learners.",
    )
    max_depth: int = Field(
        default=-1,
        ge=-1,
        description="Maximum tree depth (-1 for unconstrained).",
    )
    min_child_samples: int = Field(
        default=20,
        ge=1,
        description="Minimum number of data points needed in a leaf.",
    )
    subsample: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        description="Subsample ratio of the training instances.",
    )
    subsample_freq: int = Field(
        default=1,
        ge=0,
        description="Frequency of subsampling.",
    )
    colsample_bytree: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        description="Subsample ratio of columns when constructing each tree.",
    )
    reg_alpha: float = Field(
        default=0.1,
        ge=0.0,
        description="L1 regularization term on weights.",
    )
    reg_lambda: float = Field(
        default=1.0,
        ge=0.0,
        description="L2 regularization term on weights.",
    )
    random_state: int = Field(
        default=42,
        description="Deterministic random seed for reproducibility.",
    )
    early_stopping_rounds: Optional[int] = Field(
        default=25,
        ge=1,
        description="Rounds without validation loss improvement before stopping.",
    )
    n_jobs: int = Field(
        default=-1,
        description="Number of parallel threads (-1 to use all cores).",
    )
    verbose: int = Field(
        default=-1,
        description="Controls LightGBM verbosity (-1 for silent).",
    )

    def to_model_params(self) -> Dict[str, Any]:
        """Convert config to dictionary of keyword arguments for LGBMRegressor."""
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "subsample_freq": self.subsample_freq,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "verbose": self.verbose,
        }


class TuningGridConfig(BaseModel):
    """Small, controlled validation-based hyperparameter tuning candidate space."""

    xgboost_grid: List[Dict[str, Any]] = Field(
        default_factory=lambda: [
            {
                "max_depth": 4,
                "learning_rate": 0.05,
                "n_estimators": 300,
                "subsample": 0.8,
            },
            {
                "max_depth": 6,
                "learning_rate": 0.03,
                "n_estimators": 400,
                "subsample": 0.8,
            },
            {
                "max_depth": 8,
                "learning_rate": 0.02,
                "n_estimators": 500,
                "subsample": 0.7,
            },
            {
                "max_depth": 6,
                "learning_rate": 0.05,
                "n_estimators": 300,
                "subsample": 0.9,
                "reg_alpha": 0.5,
            },
        ],
        description="Candidate parameter dictionaries for XGBoost tuning.",
    )
    lightgbm_grid: List[Dict[str, Any]] = Field(
        default_factory=lambda: [
            {
                "num_leaves": 15,
                "learning_rate": 0.05,
                "n_estimators": 300,
                "min_child_samples": 20,
            },
            {
                "num_leaves": 31,
                "learning_rate": 0.03,
                "n_estimators": 400,
                "min_child_samples": 20,
            },
            {
                "num_leaves": 63,
                "learning_rate": 0.02,
                "n_estimators": 500,
                "min_child_samples": 30,
            },
            {
                "num_leaves": 31,
                "learning_rate": 0.05,
                "n_estimators": 300,
                "min_child_samples": 15,
                "reg_alpha": 0.5,
            },
        ],
        description="Candidate parameter dictionaries for LightGBM tuning.",
    )


class BaselineRunConfig(BaseModel):
    """Full execution configuration for manual baseline training runs."""

    sequences_dir: str = Field(
        default="data/processed/sequences",
        description="Path to local generated sequence directory.",
    )
    metadata_path: str = Field(
        default="data/artifacts/sequences/sequence_metadata.json",
        description="Path to sequence metadata JSON.",
    )
    output_model_dir: str = Field(
        default="artifacts/checkpoints/baselines",
        description="Directory where trained model weights (.joblib) will be saved.",
    )
    output_metrics_dir: str = Field(
        default="artifacts/metrics/baselines",
        description="Directory where evaluation metrics JSON/CSV will be saved.",
    )
    output_predictions_dir: str = Field(
        default="outputs/baselines/predictions",
        description="Directory where prediction CSV tables will be saved.",
    )
    output_plots_dir: str = Field(
        default="outputs/baselines/figures",
        description="Directory where baseline evaluation plots will be saved.",
    )
    model_type: Literal["xgboost", "lightgbm", "both"] = Field(
        default="both",
        description="Target model(s) to evaluate.",
    )
    run_tuning: bool = Field(
        default=False,
        description="Whether to perform validation-based hyperparameter tuning.",
    )
    evaluate_test: bool = Field(
        default=True,
        description="Whether to evaluate on held-out test split.",
    )
    random_seed: int = Field(
        default=42,
        description="Global random seed.",
    )
    xgboost_config: XGBoostBaselineConfig = Field(
        default_factory=XGBoostBaselineConfig,
        description="XGBoost model configuration.",
    )
    lightgbm_config: LightGBMBaselineConfig = Field(
        default_factory=LightGBMBaselineConfig,
        description="LightGBM model configuration.",
    )
