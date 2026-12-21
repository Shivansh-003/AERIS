"""AERIS LightGBM Baseline Regressor Module.

Encapsulates LightGBM model initialization, leaf-wise gradient boosting,
validation-based early stopping, continuous AQI inference, and artifact persistence.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import lightgbm as lgb
import numpy as np
from backend.app.models.baseline_config import LightGBMBaselineConfig

logger = logging.getLogger("aeris.models.lightgbm")


class LightGBMBaselineModel:
    """Production wrapper for LightGBM Regressor baseline."""

    def __init__(
        self,
        config: Optional[LightGBMBaselineConfig] = None,
        feature_names: Optional[List[str]] = None,
    ):
        """Initialize LightGBM Baseline model with configuration.

        Args:
            config: Optional LightGBMBaselineConfig instance.
            feature_names: Optional list of flattened feature column names.
        """
        self.config = config or LightGBMBaselineConfig()
        self.feature_names = feature_names or []
        self._model: Optional[lgb.LGBMRegressor] = None
        self._is_fitted: bool = False
        self._best_iteration: Optional[int] = None
        self._evals_result: Dict[str, Dict[str, List[float]]] = {}

    @property
    def is_fitted(self) -> bool:
        """Return True if model has been trained."""
        return self._is_fitted

    @property
    def model(self) -> Optional[lgb.LGBMRegressor]:
        """Access underlying LGBMRegressor object."""
        return self._model

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: bool = False,
    ) -> "LightGBMBaselineModel":
        """Fit LightGBM baseline model with strict validation early stopping.

        Args:
            X_train: 2D array of flattened training features (N_train, 2460).
            y_train: 1D array of training continuous target AQI.
            X_val: Optional 2D array of validation features for early stopping.
            y_val: Optional 1D array of validation target AQI.
            verbose: Whether to log boosting iterations.

        Returns:
            Self instance.
        """
        params = self.config.to_model_params()
        early_stopping_rounds = self.config.early_stopping_rounds

        self._model = lgb.LGBMRegressor(**params)

        callbacks: List[Any] = []
        eval_set: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None

        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]
            if early_stopping_rounds:
                callbacks.append(
                    lgb.early_stopping(
                        stopping_rounds=early_stopping_rounds,
                        verbose=verbose,
                    )
                )
        if not verbose:
            callbacks.append(lgb.log_evaluation(period=0))

        logger.info(
            f"Training LightGBM Regressor on {X_train.shape[0]} samples with "
            f"{X_train.shape[1]} features (num_leaves={self.config.num_leaves})..."
        )

        self._model.fit(
            X=X_train,
            y=y_train,
            eval_set=eval_set,
            eval_metric="rmse",
            callbacks=callbacks if callbacks else None,
        )

        self._is_fitted = True
        self._best_iteration = getattr(self._model, "best_iteration_", None)
        self._evals_result = getattr(self._model, "evals_result_", {})

        logger.info(
            f"LightGBM training complete. Best iteration: {self._best_iteration}"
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
            raise RuntimeError("Cannot predict: LightGBM baseline model is not fitted.")

        preds = self._model.predict(X)
        # Non-negative AQI constraint
        return np.clip(preds, 0.0, None).astype(np.float32)

    def save(self, filepath: Union[str, Path]) -> str:
        """Serialize model bundle, parameters, and feature names to disk.

        Args:
            filepath: Target file path (.joblib).

        Returns:
            Standardized string path of saved artifact.
        """
        if not self._is_fitted or self._model is None:
            raise RuntimeError("Cannot save unfitted LightGBM model.")

        save_p = Path(filepath)
        save_p.parent.mkdir(parents=True, exist_ok=True)

        bundle = {
            "model_type": "lightgbm_baseline",
            "config": self.config.model_dump(),
            "feature_names": self.feature_names,
            "best_iteration": self._best_iteration,
            "evals_result": self._evals_result,
            "model": self._model,
        }

        joblib.dump(bundle, save_p)
        logger.info(f"Saved LightGBM model checkpoint to {save_p}")
        return str(save_p).replace("\\", "/")

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "LightGBMBaselineModel":
        """Load serialized LightGBM baseline model bundle.

        Args:
            filepath: Path to saved .joblib bundle.

        Returns:
            Instantiated and fitted LightGBMBaselineModel.
        """
        load_p = Path(filepath)
        if not load_p.exists():
            raise FileNotFoundError(f"Model file not found: {load_p}")

        bundle = joblib.load(load_p)
        config = LightGBMBaselineConfig(**bundle["config"])
        instance = cls(config=config, feature_names=bundle.get("feature_names", []))
        instance._model = bundle["model"]
        instance._is_fitted = True
        instance._best_iteration = bundle.get("best_iteration")
        instance._evals_result = bundle.get("evals_result", {})
        return instance
