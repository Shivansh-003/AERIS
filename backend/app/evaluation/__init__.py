"""AERIS Evaluation Package.

Exports metrics calculation, prediction schema, and plotting tools.
"""

from backend.app.evaluation.metrics import (
    AQI_CATEGORIES,
    AQI_CATEGORY_BOUNDS,
    CategoricalMetrics,
    ModelEvaluationReport,
    RegressionMetrics,
    aqi_to_category,
    calculate_category_metrics,
    calculate_regression_metrics,
    evaluate_predictions,
)
from backend.app.evaluation.plotting import (
    plot_actual_vs_predicted_timeseries,
    plot_category_confusion_matrix,
    plot_model_comparison,
    plot_predicted_vs_actual_scatter,
    plot_residuals_distribution,
)
from backend.app.evaluation.predictions import build_predictions_dataframe

__all__ = [
    "AQI_CATEGORIES",
    "AQI_CATEGORY_BOUNDS",
    "RegressionMetrics",
    "CategoricalMetrics",
    "ModelEvaluationReport",
    "aqi_to_category",
    "calculate_regression_metrics",
    "calculate_category_metrics",
    "evaluate_predictions",
    "build_predictions_dataframe",
    "plot_model_comparison",
    "plot_actual_vs_predicted_timeseries",
    "plot_residuals_distribution",
    "plot_predicted_vs_actual_scatter",
    "plot_category_confusion_matrix",
]
