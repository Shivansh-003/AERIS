"""AERIS Baseline Evaluation Visualizer CLI.

Generates evaluation figures (comparison bar charts, time series forecasts,
residual density distributions, scatter plots, confusion matrices) from
saved prediction CSV tables and metric reports.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.logging import setup_logging
from backend.app.evaluation.plotting import (
    plot_actual_vs_predicted_timeseries,
    plot_category_confusion_matrix,
    plot_model_comparison,
    plot_predicted_vs_actual_scatter,
    plot_residuals_distribution,
)

logger = logging.getLogger("aeris.scripts.plot_baselines")


def parse_args() -> argparse.Namespace:
    """Parse CLI options for plotting script."""
    parser = argparse.ArgumentParser(
        description="AERIS Baseline Plotting CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--metrics-path",
        type=str,
        default="artifacts/metrics/baselines/baseline_comparison.csv",
        help="Path to baseline comparison CSV.",
    )
    parser.add_argument(
        "--predictions-dir",
        type=str,
        default="outputs/baselines/predictions",
        help="Directory containing prediction CSV files.",
    )
    parser.add_argument(
        "--output-plots-dir",
        type=str,
        default="outputs/baselines/figures",
        help="Output directory to save figures.",
    )
    parser.add_argument(
        "--city",
        type=str,
        default=None,
        help="Optional city to filter time series plots.",
    )
    return parser.parse_args()


def derive_plot_prefix(pred_file: Path) -> str:
    """Derive plot filename prefix matching scripts/train_baseline.py conventions.

    Example: 'xgboost_test_predictions.csv' -> 'xgboost_test'
    """
    stem = pred_file.stem
    suffix = "_predictions"
    if stem.endswith(suffix):
        return stem[: -len(suffix)]
    return stem


def main() -> int:
    """Run plotting routine."""
    setup_logging()
    args = parse_args()
    plots_dir = Path(args.output_plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model comparison plot
    metrics_p = Path(args.metrics_path)
    if metrics_p.exists():
        df_comp = pd.read_csv(metrics_p)
        try:
            plot_model_comparison(
                metrics_summary_df=df_comp,
                output_path=plots_dir / "baseline_model_comparison.png",
            )
            logger.info(f"Generated comparison plot from {metrics_p}")
        except ValueError as exc:
            logger.warning(f"Skipping comparison plot for {metrics_p}: {exc}")
    else:
        logger.warning(f"Metrics comparison file not found: {metrics_p}")

    # 2. Individual model prediction plots
    preds_dir = Path(args.predictions_dir)
    if preds_dir.exists():
        for pred_file in sorted(preds_dir.glob("*_predictions.csv")):
            prefix = derive_plot_prefix(pred_file)
            df_preds = pd.read_csv(pred_file)
            logger.info(
                f"Processing prediction file: {pred_file} ({len(df_preds)} rows)"
            )

            try:
                plot_actual_vs_predicted_timeseries(
                    df_preds=df_preds,
                    city_name=args.city,
                    output_path=plots_dir / f"{prefix}_timeseries.png",
                )
                plot_residuals_distribution(
                    df_preds=df_preds,
                    output_path=plots_dir / f"{prefix}_residuals.png",
                )
                plot_predicted_vs_actual_scatter(
                    df_preds=df_preds,
                    output_path=plots_dir / f"{prefix}_scatter.png",
                )
                plot_category_confusion_matrix(
                    df_preds=df_preds,
                    output_path=plots_dir / f"{prefix}_confusion_matrix.png",
                )
                logger.info(f"Generated diagnostics for {prefix}")
            except ValueError as exc:
                logger.warning(f"Skipping diagnostics for {pred_file}: {exc}")
    else:
        logger.warning(f"Predictions directory not found: {preds_dir}")

    logger.info(f"All available baseline figures generated at: {plots_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
