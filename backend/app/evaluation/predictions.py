"""AERIS Prediction Output Formatting and Schema Engine.

Builds standardized, auditable prediction dataframes linking model outputs
with exact temporal sequences, city locations, and categorical classifications.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from backend.app.evaluation.metrics import aqi_to_category


def build_predictions_dataframe(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metadata_list: Optional[List[Dict[str, Any]]] = None,
    model_name: str = "BaselineModel",
    split_name: str = "val",
) -> pd.DataFrame:
    """Construct structured, auditable prediction DataFrame with full metadata context.

    Schema:
        - city (str)
        - input_start_date (str)
        - input_end_date (str)
        - target_date (str)
        - split (str)
        - model (str)
        - actual_aqi (float)
        - predicted_aqi (float)
        - residual (float: actual - predicted)
        - actual_category (str: CPCB category)
        - predicted_category (str: CPCB category)
        - category_match (bool: actual_category == predicted_category)

    Args:
        y_true: 1D array of ground truth continuous AQI targets.
        y_pred: 1D array of model continuous predicted AQI.
        metadata_list: Optional list of sample metadata dictionaries.
        model_name: Identifier name of the model.
        split_name: Dataset split name ('val', 'test', 'train').

    Returns:
        pd.DataFrame containing formatted predictions and classification labels.
    """
    y_t = np.asarray(y_true, dtype=np.float32).ravel()
    y_p = np.asarray(y_pred, dtype=np.float32).ravel()
    n_samples = len(y_t)

    if len(y_p) != n_samples:
        raise ValueError(
            f"Length mismatch: y_true ({n_samples}) vs y_pred ({len(y_p)})"
        )

    residuals = y_t - y_p
    actual_cats = aqi_to_category(y_t).tolist()
    pred_cats = aqi_to_category(y_p).tolist()
    matches = [a == b for a, b in zip(actual_cats, pred_cats)]

    # Extract or infer temporal & location metadata
    cities: List[str] = []
    input_starts: List[str] = []
    input_ends: List[str] = []
    target_dates: List[str] = []
    splits: List[str] = []

    if metadata_list and len(metadata_list) == n_samples:
        for m in metadata_list:
            cities.append(str(m.get("city", "Unknown")))
            input_starts.append(str(m.get("input_start_date", "")))
            input_ends.append(str(m.get("input_end_date", "")))
            target_dates.append(str(m.get("target_date", "")))
            splits.append(str(m.get("split", split_name)))
    else:
        cities = ["Unknown"] * n_samples
        input_starts = [""] * n_samples
        input_ends = [""] * n_samples
        target_dates = [""] * n_samples
        splits = [split_name] * n_samples

    df_preds = pd.DataFrame(
        {
            "city": cities,
            "input_start_date": input_starts,
            "input_end_date": input_ends,
            "target_date": target_dates,
            "split": splits,
            "model": model_name,
            "actual_aqi": y_t.astype(float).round(2),
            "predicted_aqi": y_p.astype(float).round(2),
            "residual": residuals.astype(float).round(2),
            "actual_category": actual_cats,
            "predicted_category": pred_cats,
            "category_match": matches,
        }
    )

    return df_preds
