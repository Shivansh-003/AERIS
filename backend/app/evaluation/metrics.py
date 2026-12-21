"""AERIS Evaluation Metrics Suite.

Computes continuous regression metrics (RMSE, MAE, R2, MAPE) and
official CPCB NAQI category-level classification metrics (Accuracy, Macro F1,
Severe Bucket Recall) derived from continuous AQI forecasts.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, Sequence, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

# Official Central Pollution Control Board (CPCB) NAQI Category Taxonomy & Breakpoints
AQI_CATEGORIES = [
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe",
]

AQI_CATEGORY_BOUNDS = [
    (0.0, 50.0, "Good"),
    (50.0, 100.0, "Satisfactory"),
    (100.0, 200.0, "Moderate"),
    (200.0, 300.0, "Poor"),
    (300.0, 400.0, "Very Poor"),
    (400.0, float("inf"), "Severe"),
]


@dataclass
class RegressionMetrics:
    """Continuous air quality index regression metrics."""

    rmse: float
    mae: float
    r2: float
    mape: float
    sample_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CategoricalMetrics:
    """Secondary discrete AQI category metrics derived from continuous forecasts."""

    category_accuracy: float
    category_macro_f1: float
    category_macro_precision: float
    category_macro_recall: float
    severe_bucket_recall: float
    per_category_metrics: Dict[str, Dict[str, float]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelEvaluationReport:
    """Consolidated model performance evaluation report."""

    model_name: str
    split_name: str
    regression: RegressionMetrics
    classification: CategoricalMetrics
    sample_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "split_name": self.split_name,
            "sample_count": self.sample_count,
            "regression": self.regression.to_dict(),
            "classification": self.classification.to_dict(),
            "summary": {
                "rmse": self.regression.rmse,
                "mae": self.regression.mae,
                "r2": self.regression.r2,
                "aqi_category_accuracy": self.classification.category_accuracy,
                "aqi_category_macro_f1": self.classification.category_macro_f1,
                "severe_bucket_recall": self.classification.severe_bucket_recall,
            },
        }


def aqi_to_category_single(aqi: float) -> str:
    """Map a single continuous AQI scalar to its official CPCB NAQI category.

    Args:
        aqi: Non-negative floating point AQI value.

    Returns:
        One of 'Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe'.
    """
    if not np.isfinite(aqi):
        return "Unknown"
    # Clip negative predictions to 0.0 for domain validity
    val = max(0.0, float(aqi))

    if val <= 50.0:
        return "Good"
    elif val <= 100.0:
        return "Satisfactory"
    elif val <= 200.0:
        return "Moderate"
    elif val <= 300.0:
        return "Poor"
    elif val <= 400.0:
        return "Very Poor"
    else:
        return "Severe"


def aqi_to_category(
    aqi_array: Union[np.ndarray, Sequence[float]],
) -> np.ndarray:
    """Vectorized conversion of continuous AQI array to discrete CPCB categories.

    Args:
        aqi_array: 1D array or list of continuous AQI values.

    Returns:
        1D numpy array of string category labels.
    """
    arr = np.asarray(aqi_array, dtype=np.float64)
    categories = np.full(arr.shape, "Unknown", dtype=object)

    # Standard CPCB Breakpoints:
    # Good: <= 50
    # Satisfactory: (50, 100]
    # Moderate: (100, 200]
    # Poor: (200, 300]
    # Very Poor: (300, 400]
    # Severe: > 400
    valid_mask = np.isfinite(arr)
    if np.any(valid_mask):
        clipped = np.clip(arr[valid_mask], 0.0, None)
        valid_cats = np.full(clipped.shape, "Unknown", dtype=object)

        valid_cats[clipped <= 50.0] = "Good"
        valid_cats[(clipped > 50.0) & (clipped <= 100.0)] = "Satisfactory"
        valid_cats[(clipped > 100.0) & (clipped <= 200.0)] = "Moderate"
        valid_cats[(clipped > 200.0) & (clipped <= 300.0)] = "Poor"
        valid_cats[(clipped > 300.0) & (clipped <= 400.0)] = "Very Poor"
        valid_cats[clipped > 400.0] = "Severe"
        categories[valid_mask] = valid_cats

    return categories


def _validate_finite_pair(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Validate matching lengths and absence of NaN/Inf values."""
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Shape mismatch: y_true ({len(y_true)}) vs y_pred ({len(y_pred)})"
        )
    if not np.isfinite(y_true).all():
        bad_count = int((~np.isfinite(y_true)).sum())
        raise ValueError(f"y_true contains {bad_count} NaN or infinite values.")
    if not np.isfinite(y_pred).all():
        bad_count = int((~np.isfinite(y_pred)).sum())
        raise ValueError(f"y_pred contains {bad_count} NaN or infinite values.")


def calculate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 1e-6,
) -> RegressionMetrics:
    """Compute primary continuous regression evaluation metrics.

    Args:
        y_true: 1D ground truth continuous AQI array.
        y_pred: 1D model predicted continuous AQI array.
        eps: Small numerical epsilon to prevent zero division in MAPE.

    Returns:
        RegressionMetrics dataclass containing RMSE, MAE, R2, MAPE, and count.
    """
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()

    _validate_finite_pair(y_t, y_p)
    if len(y_t) == 0:
        return RegressionMetrics(rmse=0.0, mae=0.0, r2=0.0, mape=0.0, sample_count=0)

    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p)) if len(y_t) > 1 and np.var(y_t) > 0 else 0.0

    # Mask zero/near-zero actual targets to avoid division explosion in MAPE.
    # Returns NaN when no valid nonzero targets remain.
    nonzero_mask = np.abs(y_t) > eps
    if np.any(nonzero_mask):
        mape = float(
            np.mean(
                np.abs((y_t[nonzero_mask] - y_p[nonzero_mask]) / y_t[nonzero_mask])
            )
            * 100.0
        )
    else:
        mape = float("nan")

    return RegressionMetrics(
        rmse=rmse,
        mae=mae,
        r2=r2,
        mape=mape,
        sample_count=len(y_t),
    )


def calculate_category_metrics(
    y_true_continuous: np.ndarray,
    y_pred_continuous: np.ndarray,
) -> CategoricalMetrics:
    """Compute secondary discrete AQI category evaluation metrics.

    Args:
        y_true_continuous: 1D continuous ground-truth AQI values.
        y_pred_continuous: 1D continuous predicted AQI values.

    Returns:
        CategoricalMetrics dataclass with accuracy, macro F1, and per-class stats.
    """
    y_t = np.asarray(y_true_continuous, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred_continuous, dtype=np.float64).ravel()
    _validate_finite_pair(y_t, y_p)

    cat_true = aqi_to_category(y_t)
    cat_pred = aqi_to_category(y_p)

    acc = float(accuracy_score(cat_true, cat_pred))
    macro_f1 = float(
        f1_score(
            cat_true,
            cat_pred,
            labels=AQI_CATEGORIES,
            average="macro",
            zero_division=0,
        )
    )
    macro_prec = float(
        precision_score(
            cat_true,
            cat_pred,
            labels=AQI_CATEGORIES,
            average="macro",
            zero_division=0,
        )
    )
    macro_rec = float(
        recall_score(
            cat_true,
            cat_pred,
            labels=AQI_CATEGORIES,
            average="macro",
            zero_division=0,
        )
    )

    # Compute Severe bucket recall (index where true category is "Severe")
    severe_mask = cat_true == "Severe"
    if np.any(severe_mask):
        severe_recall = float(
            recall_score(
                severe_mask.astype(int),
                (cat_pred == "Severe").astype(int),
                zero_division=0,
            )
        )
    else:
        severe_recall = 0.0

    # Detailed per-category metrics
    report_dict = classification_report(
        cat_true,
        cat_pred,
        labels=AQI_CATEGORIES,
        output_dict=True,
        zero_division=0,
    )

    per_cat: Dict[str, Dict[str, float]] = {}
    for cat in AQI_CATEGORIES:
        if cat in report_dict:
            per_cat[cat] = {
                "precision": float(report_dict[cat]["precision"]),
                "recall": float(report_dict[cat]["recall"]),
                "f1_score": float(report_dict[cat]["f1-score"]),
                "support": int(report_dict[cat]["support"]),
            }
        else:
            per_cat[cat] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "support": 0,
            }

    return CategoricalMetrics(
        category_accuracy=acc,
        category_macro_f1=macro_f1,
        category_macro_precision=macro_prec,
        category_macro_recall=macro_rec,
        severe_bucket_recall=severe_recall,
        per_category_metrics=per_cat,
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "BaselineModel",
    split_name: str = "val",
) -> ModelEvaluationReport:
    """Generate consolidated regression and categorical evaluation report.

    Args:
        y_true: 1D ground truth continuous AQI array.
        y_pred: 1D model predicted continuous AQI array.
        model_name: Name identifier for the model.
        split_name: Dataset split evaluated ('val', 'test', 'train').

    Returns:
        ModelEvaluationReport dataclass.
    """
    reg_metrics = calculate_regression_metrics(y_true, y_pred)
    cat_metrics = calculate_category_metrics(y_true, y_pred)

    return ModelEvaluationReport(
        model_name=model_name,
        split_name=split_name,
        regression=reg_metrics,
        classification=cat_metrics,
        sample_count=len(y_true),
    )
