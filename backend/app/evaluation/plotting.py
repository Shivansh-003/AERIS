"""AERIS Model Evaluation Plotting Engine.

Generates publication-quality figures for regression baselines, including
model comparison bar charts, actual vs predicted time series, scatter diagrams,
residual distributions, and categorical confusion matrices.
"""

from pathlib import Path
from typing import Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from backend.app.evaluation.metrics import AQI_CATEGORIES
from sklearn.metrics import confusion_matrix

# Clean styling configuration
plt.style.use(
    "seaborn-v0_8-whitegrid"
    if "seaborn-v0_8-whitegrid" in plt.style.available
    else "default"
)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def plot_model_comparison(
    metrics_summary_df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Generate side-by-side bar chart comparing RMSE and MAE across models.

    Args:
        metrics_summary_df: DataFrame with columns ['model', 'split', 'rmse', 'mae'].
        output_path: Optional file path to save the generated figure.
        dpi: Resolution of saved figure.

    Returns:
        Matplotlib Figure object.
    """
    if metrics_summary_df is None or metrics_summary_df.empty:
        raise ValueError("metrics_summary_df cannot be empty.")
    required_cols = {"model", "rmse", "mae"}
    missing = required_cols - set(metrics_summary_df.columns)
    if missing:
        raise ValueError(
            f"metrics_summary_df missing required columns: {sorted(missing)}"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    has_split = (
        "split" in metrics_summary_df.columns
        and len(metrics_summary_df["split"].unique()) > 1
    )

    # RMSE Comparison
    sns.barplot(
        data=metrics_summary_df,
        x="model",
        y="rmse",
        hue="split" if has_split else None,
        ax=ax1,
        palette="muted" if has_split else None,
    )
    ax1.set_title(
        "Validation / Test RMSE Comparison (Lower is Better)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Root Mean Squared Error (AQI)", fontsize=10)
    ax1.set_xlabel("Model", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.6)

    # MAE Comparison
    sns.barplot(
        data=metrics_summary_df,
        x="model",
        y="mae",
        hue="split" if has_split else None,
        ax=ax2,
        palette="muted" if has_split else None,
    )
    ax2.set_title(
        "Validation / Test MAE Comparison (Lower is Better)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax2.set_ylabel("Mean Absolute Error (AQI)", fontsize=10)
    ax2.set_xlabel("Model", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_actual_vs_predicted_timeseries(
    df_preds: pd.DataFrame,
    city_name: Optional[str] = None,
    output_path: Optional[Union[str, Path]] = None,
    max_days: int = 180,
    dpi: int = 300,
) -> plt.Figure:
    """Plot temporal actual vs predicted AQI trajectory for a selected city or subset.

    Args:
        df_preds: Prediction DataFrame containing target_date, actual_aqi,
            predicted_aqi, and city columns.
        city_name: Optional specific city to filter; if None, uses first city.
        output_path: Optional path to save figure.
        max_days: Maximum consecutive target dates to render.
        dpi: Figure DPI.

    Returns:
        Matplotlib Figure object.
    """
    if df_preds is None or df_preds.empty:
        raise ValueError("df_preds cannot be empty.")
    required_cols = {"actual_aqi", "predicted_aqi"}
    missing = required_cols - set(df_preds.columns)
    if missing:
        raise ValueError(f"df_preds missing required columns: {sorted(missing)}")

    df_sub = df_preds.copy()
    if city_name is not None and "city" in df_sub.columns:
        df_sub = df_sub[df_sub["city"] == city_name]
        if df_sub.empty:
            raise ValueError(f"No prediction records found for city '{city_name}'.")
    elif "city" in df_sub.columns and len(df_sub["city"].unique()) > 0:
        city_name = df_sub["city"].iloc[0]
        df_sub = df_sub[df_sub["city"] == city_name]

    if "target_date" in df_sub.columns:
        df_sub = df_sub.sort_values(by="target_date").tail(max_days)

    if df_sub.empty:
        raise ValueError("Filtered prediction DataFrame is empty.")

    fig, ax = plt.subplots(figsize=(14, 6))

    x_vals = range(len(df_sub))
    ax.plot(
        x_vals,
        df_sub["actual_aqi"],
        label="Actual Observed AQI",
        color="#2b5c8f",
        linewidth=2.0,
        marker="o",
        markersize=3,
        alpha=0.85,
    )
    model_tag = df_sub["model"].iloc[0] if "model" in df_sub else "Model"
    ax.plot(
        x_vals,
        df_sub["predicted_aqi"],
        label=f"Predicted AQI ({model_tag})",
        color="#e05d44",
        linewidth=1.8,
        linestyle="--",
        marker="x",
        markersize=3,
        alpha=0.85,
    )

    # Threshold horizontal reference bands (Severe = 400, Poor = 200)
    ax.axhline(
        400, color="darkred", linestyle=":", alpha=0.5, label="Severe Threshold (400)"
    )
    ax.axhline(
        200, color="orange", linestyle=":", alpha=0.4, label="Poor Threshold (200)"
    )

    ax.set_title(
        f"Actual vs. Predicted AQI Forecast Horizon — {city_name or 'Aggregate City'}",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Observation Step (Chronological Days)", fontsize=10)
    ax.set_ylabel("Air Quality Index (AQI)", fontsize=10)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_residuals_distribution(
    df_preds: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot residual error distribution (Actual - Predicted) with zero reference.

    Args:
        df_preds: Prediction DataFrame containing 'residual'.
        output_path: Optional save path.
        dpi: Figure resolution.

    Returns:
        Matplotlib Figure.
    """
    if df_preds is None or df_preds.empty or "residual" not in df_preds.columns:
        raise ValueError("df_preds must be non-empty and contain a 'residual' column.")

    residuals = df_preds["residual"].to_numpy(dtype=np.float64)
    residuals = residuals[np.isfinite(residuals)]
    if len(residuals) == 0:
        raise ValueError("No finite residual values available to plot.")

    mean_res = float(np.mean(residuals))
    std_res = float(np.std(residuals))

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(
        residuals,
        kde=bool(len(residuals) > 1 and std_res > 0.0),
        ax=ax,
        color="#1f77b4",
        bins=40,
        stat="density",
        edgecolor="white",
        alpha=0.6,
    )

    ax.axvline(
        0, color="black", linestyle="--", linewidth=1.2, label="Zero Bias (Ideal)"
    )
    ax.axvline(
        mean_res,
        color="red",
        linestyle="-",
        linewidth=1.2,
        label=f"Mean Error ({mean_res:+.2f})",
    )

    ax.set_title(
        f"Residual Error Distribution (Mean={mean_res:+.2f}, Std={std_res:.2f})",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Residual Error (Actual AQI - Predicted AQI)", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_predicted_vs_actual_scatter(
    df_preds: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Generate Predicted vs Actual AQI scatter diagram with 1:1 identity line.

    Args:
        df_preds: Prediction DataFrame with ['actual_aqi', 'predicted_aqi'].
        output_path: Optional save path.
        dpi: Figure resolution.

    Returns:
        Matplotlib Figure.
    """
    if df_preds is None or df_preds.empty:
        raise ValueError("df_preds cannot be empty.")
    required_cols = {"actual_aqi", "predicted_aqi"}
    missing = required_cols - set(df_preds.columns)
    if missing:
        raise ValueError(f"df_preds missing required columns: {sorted(missing)}")

    y_true = df_preds["actual_aqi"].to_numpy(dtype=np.float64)
    y_pred = df_preds["predicted_aqi"].to_numpy(dtype=np.float64)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    if len(y_true) == 0:
        raise ValueError("No finite actual/predicted pairs available to plot.")

    fig, ax = plt.subplots(figsize=(7, 7))
    max_val = max(float(np.max(y_true)), float(np.max(y_pred)), 1.0) + 20

    ax.scatter(y_true, y_pred, alpha=0.3, s=15, color="#2b5c8f", edgecolor="none")
    ax.plot(
        [0, max_val], [0, max_val], "r--", linewidth=1.5, label="1:1 Perfect Forecast"
    )

    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.set_xlabel("Actual AQI", fontsize=10)
    ax.set_ylabel("Predicted AQI", fontsize=10)
    ax.set_title(
        "Predicted vs. Actual AQI Scatter", fontsize=12, fontweight="bold", pad=10
    )
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_category_confusion_matrix(
    df_preds: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Generate confusion matrix heatmap for discrete CPCB AQI categories.

    Args:
        df_preds: Prediction DataFrame with ['actual_category', 'predicted_category'].
        output_path: Optional save path.
        dpi: Resolution.

    Returns:
        Matplotlib Figure.
    """
    if df_preds is None or df_preds.empty:
        raise ValueError("df_preds cannot be empty.")
    required_cols = {"actual_category", "predicted_category"}
    missing = required_cols - set(df_preds.columns)
    if missing:
        raise ValueError(f"df_preds missing required columns: {sorted(missing)}")

    cm = confusion_matrix(
        df_preds["actual_category"],
        df_preds["predicted_category"],
        labels=AQI_CATEGORIES,
    )

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=AQI_CATEGORIES,
        yticklabels=AQI_CATEGORIES,
        cbar=True,
        ax=ax,
    )

    ax.set_title(
        "NAQI Category Confusion Matrix", fontsize=12, fontweight="bold", pad=12
    )
    ax.set_xlabel("Predicted AQI Category", fontsize=10)
    ax.set_ylabel("Actual Observed Category", fontsize=10)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    return fig
