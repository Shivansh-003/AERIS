"""AERIS Baseline Machine Learning Training and Evaluation CLI.

Executes reproducible, leak-free training, validation early stopping,
hyperparameter tuning, metric computation, and artifact persistence for
XGBoost and LightGBM 30-day lookback tabular forecasting baselines.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.logging import setup_logging
from backend.app.evaluation.metrics import (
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
from backend.app.models.baseline_config import (
    LightGBMBaselineConfig,
    XGBoostBaselineConfig,
)
from backend.app.models.lightgbm_baseline import LightGBMBaselineModel
from backend.app.models.sequence_loader import load_baseline_sequences
from backend.app.models.tuning import (
    tune_lightgbm_baseline,
    tune_xgboost_baseline,
)
from backend.app.models.xgboost_baseline import XGBoostBaselineModel

logger = logging.getLogger("aeris.scripts.train_baseline")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI command-line arguments for baseline training."""
    parser = argparse.ArgumentParser(
        description="AERIS Baseline ML Experimentation Pipeline (XGBoost & LightGBM)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Core experiment selection
    parser.add_argument(
        "--model",
        type=str,
        choices=["xgboost", "lightgbm", "both"],
        default="both",
        help="Target baseline model(s) to train and evaluate.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        default=False,
        help="Execute validation-driven hyperparameter search over candidate grid.",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        default=False,
        help="Opt-in: evaluate on held-out test split after validation evaluation.",
    )
    parser.add_argument(
        "--no-evaluate-test",
        dest="evaluate_test",
        action="store_false",
        help="Explicitly skip held-out test split evaluation (default behavior).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Deterministic random seed.",
    )

    # File and Directory paths
    parser.add_argument(
        "--sequences-dir",
        type=str,
        default="data/processed/sequences",
        help="Path to directory containing local sequence datasets (.pt / .npz).",
    )
    parser.add_argument(
        "--metadata-path",
        type=str,
        default="data/artifacts/sequences/sequence_metadata.json",
        help="Path to sequence metadata JSON.",
    )
    parser.add_argument(
        "--output-model-dir",
        type=str,
        default="artifacts/checkpoints/baselines",
        help="Directory to store serialized model checkpoints (.joblib).",
    )
    parser.add_argument(
        "--output-metrics-dir",
        type=str,
        default="artifacts/metrics/baselines",
        help="Directory to store evaluation metrics JSON and CSV reports.",
    )
    parser.add_argument(
        "--output-predictions-dir",
        type=str,
        default="outputs/baselines/predictions",
        help="Directory to store prediction CSV tables.",
    )
    parser.add_argument(
        "--output-plots-dir",
        type=str,
        default="outputs/baselines/figures",
        help="Directory to save evaluation figures.",
    )

    # Model Hyperparameter Overrides
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=None,
        help="Override number of boosting estimators.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override boosting learning rate.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="Override maximum tree depth.",
    )
    parser.add_argument(
        "--num-leaves",
        type=int,
        default=None,
        help="Override LightGBM num_leaves.",
    )
    parser.add_argument(
        "--early-stopping-rounds",
        type=int,
        default=25,
        help="Early stopping patience rounds on validation split.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel CPU threads (-1 to use all cores).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose iteration logging.",
    )

    return parser.parse_args(argv)


def validate_cli_args(args: argparse.Namespace) -> None:
    """Reject conflicting CLI combinations instead of silently ignoring flags."""
    if not args.tune:
        return

    override_flags = []
    if args.n_estimators is not None:
        override_flags.append("--n-estimators")
    if args.learning_rate is not None:
        override_flags.append("--learning-rate")
    if args.max_depth is not None:
        override_flags.append("--max-depth")
    if args.num_leaves is not None:
        override_flags.append("--num-leaves")

    if override_flags:
        joined = ", ".join(override_flags)
        raise ValueError(
            f"Cannot combine --tune with explicit hyperparameter override flag(s): "
            f"{joined}. Tuning uses the validation candidate grid and would replace "
            "those overrides. Remove --tune to run with fixed overrides, or omit the "
            "override flag(s) to execute validation tuning."
        )


def run_baseline_pipeline(args: argparse.Namespace) -> int:
    """Run baseline training, evaluation, artifact export, and plotting."""
    setup_logging()
    try:
        validate_cli_args(args)
    except ValueError as exc:
        logger.error(str(exc))
        return 2

    logger.info("================================================================")
    logger.info("AERIS Milestone 6: Baseline Machine Learning Models Pipeline")
    logger.info("================================================================")

    # 1. Load sequence datasets and flattened tabular features
    logger.info(f"Loading sequence datasets from '{args.sequences_dir}'...")
    datasets, feature_names, flat_names = load_baseline_sequences(
        sequences_dir=args.sequences_dir,
        metadata_path=args.metadata_path,
    )

    train_ds = datasets["train"]
    val_ds = datasets["val"]
    test_ds = datasets["test"]
    lookback_window = int(train_ds.original_shape[1])

    logger.info(f"Loaded Train: X_flat={train_ds.X_flat.shape}, y={train_ds.y.shape}")
    logger.info(f"Loaded Val:   X_flat={val_ds.X_flat.shape}, y={val_ds.y.shape}")
    logger.info(f"Loaded Test:  X_flat={test_ds.X_flat.shape}, y={test_ds.y.shape}")
    logger.info(
        f"Lookback window: {lookback_window} | "
        f"Total flattened features per sample: {len(flat_names)}"
    )

    # Prepare output directories
    model_dir = Path(args.output_model_dir)
    metrics_dir = Path(args.output_metrics_dir)
    preds_dir = Path(args.output_predictions_dir)
    plots_dir = Path(args.output_plots_dir)

    for p in [model_dir, metrics_dir, preds_dir, plots_dir]:
        p.mkdir(parents=True, exist_ok=True)

    # Save flattened feature names list
    feat_names_path = model_dir / "baseline_feature_names.json"
    with open(feat_names_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "original_feature_count": len(feature_names),
                "lookback_window": lookback_window,
                "flattened_feature_count": len(flat_names),
                "original_feature_names": feature_names,
                "flattened_feature_names": flat_names,
            },
            f,
            indent=2,
        )

    models_to_run: List[str] = []
    if args.model in ("xgboost", "both"):
        models_to_run.append("xgboost")
    if args.model in ("lightgbm", "both"):
        models_to_run.append("lightgbm")

    all_metrics_reports: Dict[str, Dict[str, Any]] = {}
    comparison_records: List[Dict[str, Any]] = []

    for m_type in models_to_run:
        logger.info("----------------------------------------------------------------")
        logger.info(f"Executing pipeline for model: {m_type.upper()}")
        logger.info("----------------------------------------------------------------")

        model_inst: Any = None
        tuning_info: Optional[Dict[str, Any]] = None

        if m_type == "xgboost":
            xgb_cfg = XGBoostBaselineConfig(
                random_state=args.random_seed,
                early_stopping_rounds=args.early_stopping_rounds,
                n_jobs=args.n_jobs,
            )
            if args.n_estimators is not None:
                xgb_cfg.n_estimators = args.n_estimators
            if args.learning_rate is not None:
                xgb_cfg.learning_rate = args.learning_rate
            if args.max_depth is not None:
                xgb_cfg.max_depth = args.max_depth

            if args.tune:
                logger.info("Running validation tuning for XGBoost...")
                model_inst, tune_sum = tune_xgboost_baseline(
                    X_train=train_ds.X_flat,
                    y_train=train_ds.y,
                    X_val=val_ds.X_flat,
                    y_val=val_ds.y,
                    base_config=xgb_cfg,
                    feature_names=flat_names,
                )
                tuning_info = tune_sum.to_dict()
            else:
                model_inst = XGBoostBaselineModel(
                    config=xgb_cfg, feature_names=flat_names
                )
                model_inst.fit(
                    X_train=train_ds.X_flat,
                    y_train=train_ds.y,
                    X_val=val_ds.X_flat,
                    y_val=val_ds.y,
                    verbose=args.verbose,
                )

            # Save model checkpoint
            ckpt_path = model_dir / "xgboost_baseline.joblib"
            model_inst.save(ckpt_path)

        elif m_type == "lightgbm":
            lgb_cfg = LightGBMBaselineConfig(
                random_state=args.random_seed,
                early_stopping_rounds=args.early_stopping_rounds,
                n_jobs=args.n_jobs,
            )
            if args.n_estimators is not None:
                lgb_cfg.n_estimators = args.n_estimators
            if args.learning_rate is not None:
                lgb_cfg.learning_rate = args.learning_rate
            if args.max_depth is not None:
                lgb_cfg.max_depth = args.max_depth
            if args.num_leaves is not None:
                lgb_cfg.num_leaves = args.num_leaves

            if args.tune:
                logger.info("Running validation tuning for LightGBM...")
                model_inst, tune_sum = tune_lightgbm_baseline(
                    X_train=train_ds.X_flat,
                    y_train=train_ds.y,
                    X_val=val_ds.X_flat,
                    y_val=val_ds.y,
                    base_config=lgb_cfg,
                    feature_names=flat_names,
                )
                tuning_info = tune_sum.to_dict()
            else:
                model_inst = LightGBMBaselineModel(
                    config=lgb_cfg, feature_names=flat_names
                )
                model_inst.fit(
                    X_train=train_ds.X_flat,
                    y_train=train_ds.y,
                    X_val=val_ds.X_flat,
                    y_val=val_ds.y,
                    verbose=args.verbose,
                )

            # Save model checkpoint
            ckpt_path = model_dir / "lightgbm_baseline.joblib"
            model_inst.save(ckpt_path)

        # 2. Validation Set Evaluation
        val_preds = model_inst.predict(val_ds.X_flat)
        val_report = evaluate_predictions(
            y_true=val_ds.y,
            y_pred=val_preds,
            model_name=f"{m_type.upper()} Baseline",
            split_name="validation",
        )
        val_df = build_predictions_dataframe(
            y_true=val_ds.y,
            y_pred=val_preds,
            metadata_list=val_ds.metadata,
            model_name=m_type,
            split_name="val",
        )
        val_preds_path = preds_dir / f"{m_type}_val_predictions.csv"
        val_df.to_csv(val_preds_path, index=False)

        comparison_records.append(
            {
                "model": m_type,
                "split": "validation",
                "rmse": val_report.regression.rmse,
                "mae": val_report.regression.mae,
                "r2": val_report.regression.r2,
                "mape": val_report.regression.mape,
                "category_accuracy": val_report.classification.category_accuracy,
                "category_macro_f1": val_report.classification.category_macro_f1,
                "severe_bucket_recall": val_report.classification.severe_bucket_recall,
                "sample_count": val_report.sample_count,
            }
        )

        model_reports_dict: Dict[str, Any] = {
            "validation": val_report.to_dict(),
            "tuning": tuning_info,
        }

        # 3. Held-out Test Set Evaluation (if enabled)
        if args.evaluate_test:
            logger.info(
                f"Evaluating {m_type} on held-out test split (N={len(test_ds.y)})..."
            )
            test_preds = model_inst.predict(test_ds.X_flat)
            test_report = evaluate_predictions(
                y_true=test_ds.y,
                y_pred=test_preds,
                model_name=f"{m_type.upper()} Baseline",
                split_name="test",
            )
            test_df = build_predictions_dataframe(
                y_true=test_ds.y,
                y_pred=test_preds,
                metadata_list=test_ds.metadata,
                model_name=m_type,
                split_name="test",
            )
            test_preds_path = preds_dir / f"{m_type}_test_predictions.csv"
            test_df.to_csv(test_preds_path, index=False)

            model_reports_dict["test"] = test_report.to_dict()
            comparison_records.append(
                {
                    "model": m_type,
                    "split": "test",
                    "rmse": test_report.regression.rmse,
                    "mae": test_report.regression.mae,
                    "r2": test_report.regression.r2,
                    "mape": test_report.regression.mape,
                    "category_accuracy": (
                        test_report.classification.category_accuracy
                    ),
                    "category_macro_f1": (
                        test_report.classification.category_macro_f1
                    ),
                    "severe_bucket_recall": (
                        test_report.classification.severe_bucket_recall
                    ),
                    "sample_count": test_report.sample_count,
                }
            )

            # Generate individual model diagnostic plots on test set
            plot_actual_vs_predicted_timeseries(
                df_preds=test_df,
                output_path=plots_dir / f"{m_type}_test_timeseries.png",
            )
            plot_residuals_distribution(
                df_preds=test_df,
                output_path=plots_dir / f"{m_type}_test_residuals.png",
            )
            plot_predicted_vs_actual_scatter(
                df_preds=test_df,
                output_path=plots_dir / f"{m_type}_test_scatter.png",
            )
            plot_category_confusion_matrix(
                df_preds=test_df,
                output_path=plots_dir / f"{m_type}_test_confusion_matrix.png",
            )
        else:
            logger.info(
                f"Held-out test evaluation skipped for {m_type} "
                "(pass --evaluate-test to evaluate on test split)."
            )

        all_metrics_reports[m_type] = model_reports_dict

    # 4. Save consolidated metrics and comparison tables
    comp_df = pd.DataFrame(comparison_records)
    comp_csv_path = metrics_dir / "baseline_comparison.csv"
    comp_df.to_csv(comp_csv_path, index=False)

    metrics_json_path = metrics_dir / "baseline_metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "input_features_per_step": len(feature_names),
                "lookback_window": lookback_window,
                "flattened_features_total": len(flat_names),
                "models": all_metrics_reports,
            },
            f,
            indent=2,
        )

    # 5. Generate overall comparison plots
    if len(comp_df) > 0:
        plot_model_comparison(
            metrics_summary_df=comp_df,
            output_path=plots_dir / "baseline_model_comparison.png",
        )

    logger.info("================================================================")
    logger.info("Baseline Training and Evaluation Pipeline Completed Successfully!")
    logger.info(f"Comparison Table Saved:  {comp_csv_path}")
    logger.info(f"Metrics Report Saved:    {metrics_json_path}")
    logger.info(f"Plots Saved:             {plots_dir}")
    logger.info("================================================================")
    print("\n--- BASELINE EVALUATION SUMMARY ---")
    print(comp_df.to_string(index=False))
    return 0


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    sys.exit(run_baseline_pipeline(args))


if __name__ == "__main__":
    main()
