"""AERIS XGBoost Baseline Regressor Module.

Encapsulates XGBoost model initialization, leak-free training with validation
early stopping, continuous AQI inference, and artifact persistence.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import xgboost as xgb
from backend.app.models.baseline_config import XGBoostBaselineConfig

logger = logging.getLogger("aeris.models.xgboost")


class XGBoostBaselineModel:
    """Production wrapper for XGBoost Regressor baseline."""

    def __init__(
        self,
        config: Optional[XGBoostBaselineConfig] = None,
        feature_names: Optional[List[str]] = None,
    ):
        """Initialize XGBoost Baseline model with configuration.

        Args:
            config: Optional XGBoostBaselineConfig instance.
            feature_names: Optional list of flattened feature column names.
        """
        self.config = config or XGBoostBaselineConfig()
        self.feature_names = feature_names or []
        self._model: Optional[xgb.XGBRegressor] = None
        self._is_fitted: bool = False
        self._best_iteration: Optional[int] = None
        self._evals_result: Dict[str, Dict[str, List[float]]] = {}

    @property
    def is_fitted(self) -> bool:
        """Return True if model has been trained."""
        return self._is_fitted

    @property
    def model(self) -> Optional[xgb.XGBRegressor]:
        """Access underlying XGBRegressor object."""
        return self._model

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: bool = False,
    ) -> "XGBoostBaselineModel":
        """Fit XGBoost baseline model with strict validation early stopping.

        Args:
            X_train: 2D array of flattened training features (N_train, 2460).
            y_train: 1D array of training continuous target AQI.
            X_val: Optional 2D array of validation features for early stopping.
            y_val: Optional 1D array of validation target AQI.
            verbose: Whether to log training iterations.

        Returns:
            Self instance.
        """
        params = self.config.to_model_params()
        early_stopping_rounds = params.pop("early_stopping_rounds", None)
        eval_metric = params.pop("eval_metric", "rmse")

        has_val = X_val is not None and y_val is not None
        eval_set: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        if has_val:
            eval_set = [(X_train, y_train), (X_val, y_val)]

        # Instantiate XGBRegressor (eval_metric & early_stopping_rounds are
        # accepted via XGBModel.__init__ in XGBoost 2.x/3.x).
        init_kwargs = dict(params)
        init_kwargs["eval_metric"] = eval_metric
        if has_val and early_stopping_rounds:
            init_kwargs["early_stopping_rounds"] = early_stopping_rounds

        self._model = xgb.XGBRegressor(**init_kwargs)

        logger.info(
            f"Training XGBoost Regressor on {X_train.shape[0]} samples with "
            f"{X_train.shape[1]} features (tree_method={self.config.tree_method})..."
        )

        self._model.fit(
            X=X_train,
            y=y_train,
            eval_set=eval_set,
            verbose=verbose,
        )

        self._is_fitted = True
        self._best_iteration = getattr(self._model, "best_iteration", None)
        if eval_set is not None and hasattr(self._model, "evals_result"):
            try:
                self._evals_result = self._model.evals_result() or {}
            except Exception as exc:
                logger.warning(f"XGBoost evaluation history unavailable: {exc}")
                self._evals_result = {}
        else:
            self._evals_result = {}

        logger.info(
            f"XGBoost training complete. Best iteration: {self._best_iteration}"
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate continuous AQI predictions.

        Args:
            X: 2D array of flattened features (N, 2460).

        Returns:
            1D array of predicted continuous AQI values.

        Raises:
            RuntimeError: If called prior to fitting or loading weights.
        """
        if not self._is_fitted or self._model is None:
            raise RuntimeError("Cannot predict: XGBoost baseline model is not fitted.")

        preds = self._model.predict(X)
        # Ensure predictions are non-negative
        return np.clip(preds, 0.0, None).astype(np.float32)

    def save(self, filepath: Union[str, Path]) -> str:
        """Serialize model bundle, parameters, and feature names to disk.

        Args:
            filepath: Target file path (.joblib).

        Returns:
            Standardized string path of saved artifact.
        """
        if not self._is_fitted or self._model is None:
            raise RuntimeError("Cannot save unfitted XGBoost model.")

        save_p = Path(filepath)
        save_p.parent.mkdir(parents=True, exist_ok=True)

        bundle = {
            "model_type": "xgboost_baseline",
            "config": self.config.model_dump(),
            "feature_names": self.feature_names,
            "best_iteration": self._best_iteration,
            "evals_result": self._evals_result,
            "model": self._model,
        }

        joblib.dump(bundle, save_p)
        logger.info(f"Saved XGBoost model checkpoint to {save_p}")
        return str(save_p).replace("\\", "/")

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "XGBoostBaselineModel":
        """Load serialized XGBoost baseline model bundle.

        Args:
            filepath: Path to saved .joblib bundle.

        Returns:
            Instantiated and fitted XGBoostBaselineModel.
        """
        load_p = Path(filepath)
        if not load_p.exists():
            raise FileNotFoundError(f"Model file not found: {load_p}")

        bundle = joblib.load(load_p)
        config = XGBoostBaselineConfig(**bundle["config"])
        instance = cls(config=config, feature_names=bundle.get("feature_names", []))
        instance._model = bundle["model"]
        instance._is_fitted = True
        instance._best_iteration = bundle.get("best_iteration")
        instance._evals_result = bundle.get("evals_result", {})
        return instance
