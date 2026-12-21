"""AERIS Baseline Machine Learning Unit and Integration Test Suite.

Verifies sequence loading, deterministic flattening, train/val/test split isolation,
continuous regression metrics, CPCB NAQI category conversions, prediction schemas,
and model wrapper save/load utilities without running full training.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from backend.app.evaluation.metrics import (
    AQI_CATEGORIES,
    aqi_to_category,
    aqi_to_category_single,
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
from backend.app.models.baseline_config import (
    LightGBMBaselineConfig,
    XGBoostBaselineConfig,
)
from backend.app.models.lightgbm_baseline import LightGBMBaselineModel
from backend.app.models.sequence_loader import (
    flatten_sequences,
    generate_flattened_feature_names,
    load_baseline_sequences,
)
from backend.app.models.tuning import (
    tune_lightgbm_baseline,
    tune_xgboost_baseline,
)
from backend.app.models.xgboost_baseline import XGBoostBaselineModel

# -----------------------------------------------------------------------------
# 1. FLATTENING & FEATURE NAMING TESTS
# -----------------------------------------------------------------------------


def test_generate_flattened_feature_names() -> None:
    """Verify deterministic flattened feature name generation."""
    dummy_feats = [f"feat_{i}" for i in range(82)]
    flat_names = generate_flattened_feature_names(dummy_feats, lookback_window=30)

    assert len(flat_names) == 30 * 82  # 2,460 features
    assert flat_names[0] == "t-29__feat_0"
    assert flat_names[81] == "t-29__feat_81"
    assert flat_names[82] == "t-28__feat_0"
    assert flat_names[-1] == "t-0__feat_81"
    assert len(set(flat_names)) == 2460  # Unique names


def test_flatten_sequences_determinism_and_ordering() -> None:
    """Verify that flattening is deterministic and preserves temporal order."""
    np.random.seed(42)
    n_samples = 20
    lookback = 30
    n_feats = 82

    dummy_feats = [f"col_{i}" for i in range(n_feats)]
    x_3d = np.random.randn(n_samples, lookback, n_feats).astype(np.float32)

    # Flatten twice to verify determinism
    x_flat_1, names_1 = flatten_sequences(x_3d, dummy_feats, lookback_window=lookback)
    x_flat_2, names_2 = flatten_sequences(x_3d, dummy_feats, lookback_window=lookback)

    assert x_flat_1.shape == (n_samples, 2460)
    assert np.array_equal(x_flat_1, x_flat_2)
    assert names_1 == names_2

    # Verify temporal index mapping:
    # First 82 elements belong to step 0 (t-29)
    np.testing.assert_allclose(x_flat_1[:, :82], x_3d[:, 0, :])
    # Next 82 elements belong to step 1 (t-28)
    np.testing.assert_allclose(x_flat_1[:, 82:164], x_3d[:, 1, :])
    # Last 82 elements belong to step 29 (t-0)
    np.testing.assert_allclose(x_flat_1[:, -82:], x_3d[:, 29, :])


def test_flatten_sequences_invalid_dimensions() -> None:
    """Verify exception raising on invalid input tensor shapes."""
    dummy_feats = ["f1", "f2"]
    with pytest.raises(ValueError, match="Expected 3D array"):
        flatten_sequences(np.zeros((10, 20)), dummy_feats, lookback_window=30)

    with pytest.raises(ValueError, match="Feature count mismatch"):
        flatten_sequences(np.zeros((10, 30, 5)), dummy_feats, lookback_window=30)


# -----------------------------------------------------------------------------
# 2. SEQUENCE LOADING & DATASET SPLIT ISOLATION TESTS
# -----------------------------------------------------------------------------


def test_load_baseline_sequences_real_artifacts() -> None:
    """Verify loading and shape consistency of real sequence datasets."""
    seq_dir = Path("data/processed/sequences")
    if not seq_dir.exists():
        pytest.skip("Local sequences directory not found.")

    datasets, base_feats, flat_feats = load_baseline_sequences(
        sequences_dir="data/processed/sequences",
        metadata_path="data/artifacts/sequences/sequence_metadata.json",
    )

    assert len(base_feats) == 82
    assert len(flat_feats) == 2460

    train_ds = datasets["train"]
    val_ds = datasets["val"]
    test_ds = datasets["test"]

    # Verify exact sample dimensions
    assert train_ds.X_flat.shape == (15852, 2460)
    assert train_ds.y.shape == (15852,)
    assert train_ds.y_scaled.shape == (15852,)

    assert val_ds.X_flat.shape == (4261, 2460)
    assert val_ds.y.shape == (4261,)
    assert val_ds.y_scaled.shape == (4261,)

    assert test_ds.X_flat.shape == (4312, 2460)
    assert test_ds.y.shape == (4312,)
    assert test_ds.y_scaled.shape == (4312,)


def test_train_val_test_isolation() -> None:
    """Verify strict chronological isolation across dataset splits."""
    seq_dir = Path("data/processed/sequences")
    if not seq_dir.exists():
        pytest.skip("Local sequences directory not found.")

    datasets, _, _ = load_baseline_sequences(
        sequences_dir="data/processed/sequences",
        metadata_path="data/artifacts/sequences/sequence_metadata.json",
    )

    tr_meta = datasets["train"].metadata
    va_meta = datasets["val"].metadata
    te_meta = datasets["test"].metadata

    if tr_meta and va_meta and te_meta:
        # Group dates per city to check isolation
        tr_city_dates = {}
        for m in tr_meta:
            tr_city_dates.setdefault(m["city"], []).append(m["target_date"])

        va_city_dates = {}
        for m in va_meta:
            va_city_dates.setdefault(m["city"], []).append(m["target_date"])

        te_city_dates = {}
        for m in te_meta:
            te_city_dates.setdefault(m["city"], []).append(m["target_date"])

        for city in set(tr_city_dates.keys()) & set(va_city_dates.keys()):
            max_tr = max(tr_city_dates[city])
            min_va = min(va_city_dates[city])
            assert min_va > max_tr, f"Leakage detected between train and val in {city}"

        for city in set(va_city_dates.keys()) & set(te_city_dates.keys()):
            max_va = max(va_city_dates[city])
            min_te = min(te_city_dates[city])
            assert min_te > max_va, f"Leakage detected between val and test in {city}"


# -----------------------------------------------------------------------------
# 3. METRIC CALCULATION & AQI CATEGORY TESTS
# -----------------------------------------------------------------------------


def test_regression_metrics_calculations() -> None:
    """Verify regression metrics on deterministic mathematical vectors."""
    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    y_pred = np.array([110.0, 190.0, 310.0, 390.0])  # Error is +/- 10 for each sample

    metrics = calculate_regression_metrics(y_true, y_pred)

    assert metrics.sample_count == 4
    assert metrics.mae == 10.0
    assert metrics.rmse == 10.0
    assert metrics.r2 > 0.95


def test_aqi_to_category_exact_cpcb_boundaries() -> None:
    """Verify exact CPCB NAQI category breakpoints."""
    # Boundary edge values
    test_values = [
        0.0,
        25.0,
        50.0,
        50.01,
        100.0,
        100.01,
        200.0,
        200.01,
        300.0,
        300.01,
        400.0,
        400.01,
        650.0,
    ]
    expected_categories = [
        "Good",
        "Good",
        "Good",
        "Satisfactory",
        "Satisfactory",
        "Moderate",
        "Moderate",
        "Poor",
        "Poor",
        "Very Poor",
        "Very Poor",
        "Severe",
        "Severe",
    ]

    cats = aqi_to_category(test_values)
    assert list(cats) == expected_categories


def test_categorical_metrics_calculations() -> None:
    """Verify category classification metrics and Severe bucket recall."""
    y_true = np.array([40.0, 80.0, 150.0, 250.0, 350.0, 450.0])  # 1 of each category
    y_pred = np.array(
        [45.0, 85.0, 160.0, 260.0, 360.0, 460.0]
    )  # All correctly classified

    cat_metrics = calculate_category_metrics(y_true, y_pred)

    assert cat_metrics.category_accuracy == 1.0
    assert cat_metrics.category_macro_f1 == 1.0
    assert cat_metrics.severe_bucket_recall == 1.0
    assert len(cat_metrics.per_category_metrics) == 6


def test_evaluate_predictions_report() -> None:
    """Verify consolidated evaluation report formatting."""
    y_true = np.array([100.0, 200.0, 300.0, 450.0])
    y_pred = np.array([105.0, 195.0, 305.0, 460.0])

    report = evaluate_predictions(
        y_true, y_pred, model_name="TestModel", split_name="val"
    )

    rep_dict = report.to_dict()
    assert rep_dict["model_name"] == "TestModel"
    assert rep_dict["split_name"] == "val"
    assert "regression" in rep_dict
    assert "classification" in rep_dict
    assert "summary" in rep_dict
    assert rep_dict["summary"]["rmse"] < 10.0


# -----------------------------------------------------------------------------
# 4. PREDICTION SCHEMA TESTS
# -----------------------------------------------------------------------------


def test_build_predictions_dataframe_schema() -> None:
    """Verify prediction dataframe column presence and data types."""
    y_true = np.array([150.0, 450.0])
    y_pred = np.array([140.0, 420.0])
    dummy_meta = [
        {
            "city": "Delhi",
            "input_start_date": "2020-01-01",
            "input_end_date": "2020-01-30",
            "target_date": "2020-01-31",
            "split": "val",
        },
        {
            "city": "Delhi",
            "input_start_date": "2020-01-02",
            "input_end_date": "2020-01-31",
            "target_date": "2020-02-01",
            "split": "val",
        },
    ]

    df_preds = build_predictions_dataframe(
        y_true=y_true,
        y_pred=y_pred,
        metadata_list=dummy_meta,
        model_name="xgboost",
        split_name="val",
    )

    required_cols = [
        "city",
        "input_start_date",
        "input_end_date",
        "target_date",
        "split",
        "model",
        "actual_aqi",
        "predicted_aqi",
        "residual",
        "actual_category",
        "predicted_category",
        "category_match",
    ]

    for col in required_cols:
        assert col in df_preds.columns, f"Missing required column: {col}"

    assert len(df_preds) == 2
    assert df_preds["city"].iloc[0] == "Delhi"
    assert df_preds["actual_category"].iloc[0] == "Moderate"
    assert df_preds["actual_category"].iloc[1] == "Severe"
    assert bool(df_preds["category_match"].iloc[0]) is True


# -----------------------------------------------------------------------------
# 5. MODEL WRAPPER CONFIG & SERIALIZATION SMOKE TESTS (TINY SYNTHETIC)
# -----------------------------------------------------------------------------


def test_xgboost_model_wrapper_smoke(tmp_path: Path) -> None:
    """Verify XGBoostBaselineModel configuration, fitting, predict, and persistence."""
    np.random.seed(42)
    x_synth = np.random.randn(20, 10).astype(np.float32)
    y_synth = np.random.uniform(50, 300, size=20).astype(np.float32)
    x_val_synth = np.random.randn(10, 10).astype(np.float32)
    y_val_synth = np.random.uniform(50, 300, size=10).astype(np.float32)

    cfg = XGBoostBaselineConfig(
        n_estimators=3,
        max_depth=2,
        early_stopping_rounds=2,
        random_state=42,
    )
    feature_names = [f"f_{i}" for i in range(10)]

    model = XGBoostBaselineModel(config=cfg, feature_names=feature_names)
    assert not model.is_fitted

    # Fit smoke test
    model.fit(
        X_train=x_synth,
        y_train=y_synth,
        X_val=x_val_synth,
        y_val=y_val_synth,
    )
    assert model.is_fitted

    preds = model.predict(x_val_synth)
    assert preds.shape == (10,)
    assert (preds >= 0).all()

    # Save and Load
    save_file = tmp_path / "xgb_smoke.joblib"
    saved_path = model.save(save_file)
    assert Path(saved_path).exists()

    loaded_model = XGBoostBaselineModel.load(save_file)
    assert loaded_model.is_fitted
    loaded_preds = loaded_model.predict(x_val_synth)
    np.testing.assert_allclose(preds, loaded_preds)


def test_lightgbm_model_wrapper_smoke(tmp_path: Path) -> None:
    """Verify LightGBMBaselineModel configuration, fitting, predict, and persistence."""
    np.random.seed(42)
    x_synth = np.random.randn(20, 10).astype(np.float32)
    y_synth = np.random.uniform(50, 300, size=20).astype(np.float32)
    x_val_synth = np.random.randn(10, 10).astype(np.float32)
    y_val_synth = np.random.uniform(50, 300, size=10).astype(np.float32)

    cfg = LightGBMBaselineConfig(
        n_estimators=3,
        num_leaves=7,
        min_child_samples=2,
        early_stopping_rounds=2,
        random_state=42,
    )
    feature_names = [f"f_{i}" for i in range(10)]

    model = LightGBMBaselineModel(config=cfg, feature_names=feature_names)
    assert not model.is_fitted

    # Fit smoke test
    model.fit(
        X_train=x_synth,
        y_train=y_synth,
        X_val=x_val_synth,
        y_val=y_val_synth,
    )
    assert model.is_fitted

    preds = model.predict(x_val_synth)
    assert preds.shape == (10,)
    assert (preds >= 0).all()

    # Save and Load
    save_file = tmp_path / "lgb_smoke.joblib"
    saved_path = model.save(save_file)
    assert Path(saved_path).exists()

    loaded_model = LightGBMBaselineModel.load(save_file)
    assert loaded_model.is_fitted
    loaded_preds = loaded_model.predict(x_val_synth)
    np.testing.assert_allclose(preds, loaded_preds)


def test_tuning_smoke() -> None:
    """Verify validation-based tuning mechanics on synthetic candidate grid."""
    np.random.seed(42)
    x_synth = np.random.randn(25, 10).astype(np.float32)
    y_synth = np.random.uniform(50, 300, size=25).astype(np.float32)
    x_val = np.random.randn(10, 10).astype(np.float32)
    y_val = np.random.uniform(50, 300, size=10).astype(np.float32)

    mini_grid = [
        {"n_estimators": 2, "max_depth": 2},
        {"n_estimators": 3, "max_depth": 3},
    ]

    best_xgb, summary_xgb = tune_xgboost_baseline(
        X_train=x_synth,
        y_train=y_synth,
        X_val=x_val,
        y_val=y_val,
        candidate_grid=mini_grid,
    )
    assert best_xgb.is_fitted
    assert summary_xgb.num_trials == 2
    assert summary_xgb.best_val_rmse > 0

    best_lgb, summary_lgb = tune_lightgbm_baseline(
        X_train=x_synth,
        y_train=y_synth,
        X_val=x_val,
        y_val=y_val,
        candidate_grid=[
            {"n_estimators": 2, "num_leaves": 4, "min_child_samples": 2},
            {"n_estimators": 3, "num_leaves": 7, "min_child_samples": 2},
        ],
    )
    assert best_lgb.is_fitted
    assert summary_lgb.num_trials == 2


# -----------------------------------------------------------------------------
# 6. PLOTTING SMOKE TESTS
# -----------------------------------------------------------------------------


def test_plotting_smoke(tmp_path: Path) -> None:
    """Verify plotting functions execute cleanly and generate image files."""
    df_comp = pd.DataFrame(
        [
            {"model": "xgboost", "split": "validation", "rmse": 45.2, "mae": 28.1},
            {"model": "lightgbm", "split": "validation", "rmse": 44.8, "mae": 27.9},
        ]
    )
    plot_model_comparison(df_comp, output_path=tmp_path / "comp.png")
    assert (tmp_path / "comp.png").exists()

    df_preds = pd.DataFrame(
        {
            "city": ["Delhi", "Delhi", "Mumbai", "Mumbai"],
            "target_date": ["2020-01-01", "2020-01-02", "2020-01-01", "2020-01-02"],
            "actual_aqi": [250.0, 450.0, 80.0, 120.0],
            "predicted_aqi": [240.0, 430.0, 85.0, 110.0],
            "residual": [10.0, 20.0, -5.0, 10.0],
            "actual_category": ["Poor", "Severe", "Satisfactory", "Moderate"],
            "predicted_category": ["Poor", "Severe", "Satisfactory", "Moderate"],
            "model": ["xgboost"] * 4,
        }
    )

    plot_actual_vs_predicted_timeseries(
        df_preds, city_name="Delhi", output_path=tmp_path / "ts.png"
    )
    assert (tmp_path / "ts.png").exists()

    plot_residuals_distribution(df_preds, output_path=tmp_path / "res.png")
    assert (tmp_path / "res.png").exists()

    plot_predicted_vs_actual_scatter(df_preds, output_path=tmp_path / "sc.png")
    assert (tmp_path / "sc.png").exists()

    plot_category_confusion_matrix(df_preds, output_path=tmp_path / "cm.png")
    assert (tmp_path / "cm.png").exists()


# -----------------------------------------------------------------------------
# 7. STAGE 1 CRITICAL BUG-FIX REGRESSION TESTS
# -----------------------------------------------------------------------------


def test_xgboost_evals_result_history(tmp_path: Path) -> None:
    """Verify XGBoost captures and persists train/val evals_result() history."""
    np.random.seed(42)
    x_tr = np.random.randn(20, 6).astype(np.float32)
    y_tr = np.random.uniform(50, 300, size=20).astype(np.float32)
    x_va = np.random.randn(10, 6).astype(np.float32)
    y_va = np.random.uniform(50, 300, size=10).astype(np.float32)

    # With early stopping
    cfg_es = XGBoostBaselineConfig(
        n_estimators=4, max_depth=2, early_stopping_rounds=2, random_state=42
    )
    model = XGBoostBaselineModel(
        config=cfg_es, feature_names=[f"f{i}" for i in range(6)]
    )
    model.fit(x_tr, y_tr, X_val=x_va, y_val=y_va)
    assert "validation_0" in model._evals_result
    assert "validation_1" in model._evals_result
    assert "rmse" in model._evals_result["validation_0"]
    assert len(model._evals_result["validation_1"]["rmse"]) > 0

    ckpt = tmp_path / "xgb_hist.joblib"
    model.save(ckpt)
    loaded = XGBoostBaselineModel.load(ckpt)
    assert loaded._evals_result == model._evals_result

    # Without early stopping, eval_set is still recorded when validation is provided
    cfg_no_es = XGBoostBaselineConfig(
        n_estimators=3, max_depth=2, early_stopping_rounds=None, random_state=42
    )
    model_no_es = XGBoostBaselineModel(config=cfg_no_es)
    model_no_es.fit(x_tr, y_tr, X_val=x_va, y_val=y_va)
    assert "validation_0" in model_no_es._evals_result
    assert "validation_1" in model_no_es._evals_result

    # Without validation data, evals_result defaults cleanly to empty dict
    model_no_val = XGBoostBaselineModel(config=cfg_no_es)
    model_no_val.fit(x_tr, y_tr)
    assert model_no_val._evals_result == {}


def test_aqi_to_category_handles_nan_and_inf() -> None:
    """Verify vectorized and scalar AQI converters map NaN/Inf to 'Unknown'."""
    values = [np.nan, np.inf, -np.inf, -5.0, 50.0, 450.0]
    cats = list(aqi_to_category(values))
    assert cats == ["Unknown", "Unknown", "Unknown", "Good", "Good", "Severe"]
    assert aqi_to_category_single(float("nan")) == "Unknown"
    assert aqi_to_category_single(float("inf")) == "Unknown"
    assert aqi_to_category_single(float("-inf")) == "Unknown"


def test_category_metrics_missing_classes_uses_all_labels() -> None:
    """Verify macro metrics consistently average across all 6 CPCB labels."""
    # Only 'Good' and 'Satisfactory' are present; remaining 4 buckets are absent.
    y_true = np.array([30.0, 40.0, 70.0, 80.0])
    y_pred = np.array([35.0, 45.0, 75.0, 85.0])

    cat_metrics = calculate_category_metrics(y_true, y_pred)
    assert cat_metrics.category_accuracy == 1.0
    # 2 perfect classes + 4 zero-support classes => macro avg = 2 / 6 = 1/3
    expected_macro = 2.0 / len(AQI_CATEGORIES)
    assert cat_metrics.category_macro_f1 == pytest.approx(expected_macro)
    assert cat_metrics.category_macro_precision == pytest.approx(expected_macro)
    assert cat_metrics.category_macro_recall == pytest.approx(expected_macro)
    assert cat_metrics.severe_bucket_recall == 0.0


def test_regression_metrics_mape_zero_mask_and_validation() -> None:
    """Verify MAPE masks zero targets, returns NaN if none remain, rejects NaN/Inf."""
    y_true = np.array([0.0, 100.0, 200.0])
    y_pred = np.array([15.0, 110.0, 180.0])
    metrics = calculate_regression_metrics(y_true, y_pred)
    # Only nonzero entries (100->110 is 10%, 200->180 is 10%) => MAPE = 10.0%
    assert metrics.mape == pytest.approx(10.0)
    # Full precision preserved (no premature 4-decimal rounding)
    assert metrics.r2 == pytest.approx(
        1.0 - (15**2 + 10**2 + 20**2) / np.sum((y_true - y_true.mean()) ** 2)
    )

    all_zero = calculate_regression_metrics(np.array([0.0, 0.0]), np.array([5.0, 10.0]))
    assert np.isnan(all_zero.mape)

    with pytest.raises(ValueError, match="NaN or infinite"):
        calculate_regression_metrics(np.array([np.nan, 100.0]), np.array([10.0, 100.0]))
    with pytest.raises(ValueError, match="NaN or infinite"):
        calculate_regression_metrics(np.array([10.0, 100.0]), np.array([np.inf, 100.0]))


def test_sequence_loader_validation_and_non_30_lookback(tmp_path: Path) -> None:
    """Verify metadata-driven lookback window, shape checks, and NaN/Inf rejection."""
    import torch

    seq_dir = tmp_path / "sequences"
    seq_dir.mkdir(parents=True)
    feat_names = ["f1", "f2", "f3"]
    lookback = 10
    meta_path = tmp_path / "sequence_metadata.json"

    shapes = {
        split: {"X": [4, lookback, 3], "y": [4]} for split in ("train", "val", "test")
    }
    meta_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "lookback_window": lookback,
                    "feature_count_per_timestep": 3,
                    "tensor_shapes": shapes,
                },
                "feature_count": 3,
                "feature_names": feat_names,
            }
        ),
        encoding="utf-8",
    )

    for split in ("train", "val", "test"):
        torch.save(
            {
                "X": torch.zeros((4, lookback, 3), dtype=torch.float32),
                "y": torch.full((4,), 100.0, dtype=torch.float32),
                "y_scaled": torch.zeros((4,), dtype=torch.float32),
                "feature_names": feat_names,
                "metadata": [
                    {"city": "Delhi", "target_date": f"2020-01-0{i+1}"}
                    for i in range(4)
                ],
            },
            seq_dir / f"{split}_sequences.pt",
        )

    datasets, base_feats, flat_feats = load_baseline_sequences(
        sequences_dir=seq_dir, metadata_path=meta_path
    )
    assert base_feats == feat_names
    assert len(flat_feats) == lookback * 3
    assert flat_feats[0] == "t-9__f1"
    assert datasets["train"].X_flat.shape == (4, lookback * 3)

    # Sample-count mismatch rejected
    torch.save(
        {
            "X": torch.zeros((4, lookback, 3), dtype=torch.float32),
            "y": torch.full((3,), 100.0, dtype=torch.float32),
            "y_scaled": torch.zeros((4,), dtype=torch.float32),
            "feature_names": feat_names,
            "metadata": [],
        },
        seq_dir / "train_sequences.pt",
    )
    with pytest.raises(ValueError, match="Sample count mismatch"):
        load_baseline_sequences(sequences_dir=seq_dir, metadata_path=meta_path)

    # NaN rejected
    bad_x = torch.zeros((4, lookback, 3), dtype=torch.float32)
    bad_x[0, 0, 0] = float("nan")
    torch.save(
        {
            "X": bad_x,
            "y": torch.full((4,), 100.0, dtype=torch.float32),
            "y_scaled": torch.zeros((4,), dtype=torch.float32),
            "feature_names": feat_names,
            "metadata": [],
        },
        seq_dir / "train_sequences.pt",
    )
    with pytest.raises(ValueError, match="NaN values detected"):
        load_baseline_sequences(sequences_dir=seq_dir, metadata_path=meta_path)


def test_sequence_loader_npz_fallback_metadata(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify .npz fallback preserves sidecar metadata and warns when absent."""
    seq_dir = tmp_path / "npz_seqs"
    seq_dir.mkdir(parents=True)
    feat_names = ["f1", "f2"]
    lookback = 5
    meta_path = tmp_path / "sequence_metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "metadata": {"lookback_window": lookback},
                "feature_count": 2,
                "feature_names": feat_names,
            }
        ),
        encoding="utf-8",
    )

    for split in ("train", "val", "test"):
        np.savez_compressed(
            seq_dir / f"{split}_sequences.npz",
            X=np.zeros((2, lookback, 2), dtype=np.float32),
            y=np.array([100.0, 120.0], dtype=np.float32),
            y_scaled=np.array([0.0, 0.1], dtype=np.float32),
        )

    # Sidecar metadata preserved for train only; val/test should emit warnings
    (seq_dir / "train_metadata.json").write_text(
        json.dumps(
            [
                {"city": "Delhi", "target_date": "2020-01-01"},
                {"city": "Delhi", "target_date": "2020-01-02"},
            ]
        ),
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING, logger="aeris.models.sequence_loader"):
        datasets, _, flat_feats = load_baseline_sequences(
            sequences_dir=seq_dir, metadata_path=meta_path, preferred_format="npz"
        )

    assert len(flat_feats) == lookback * 2
    assert len(datasets["train"].metadata) == 2
    assert datasets["train"].metadata[0]["city"] == "Delhi"
    assert datasets["val"].metadata == []
    assert any(
        "Metadata unavailable for 'val'" in rec.message for rec in caplog.records
    )


def test_cli_tune_override_conflict_and_opt_in_test_eval() -> None:
    """Verify --evaluate-test is opt-in and --tune rejects conflicting overrides."""
    from scripts.train_baseline import parse_args, validate_cli_args

    default_args = parse_args([])
    assert default_args.evaluate_test is False

    opt_in_args = parse_args(["--evaluate-test"])
    assert opt_in_args.evaluate_test is True

    opt_out_args = parse_args(["--no-evaluate-test"])
    assert opt_out_args.evaluate_test is False

    valid_tune = parse_args(["--tune"])
    validate_cli_args(valid_tune)

    conflict_args = parse_args(["--tune", "--max-depth", "5", "--n-estimators", "100"])
    with pytest.raises(ValueError) as exc_info:
        validate_cli_args(conflict_args)
    error_message = str(exc_info.value)
    assert "--max-depth" in error_message
    assert "--n-estimators" in error_message


def test_plot_baselines_filename_consistency() -> None:
    """Verify plot_baselines.py derives prefixes matching train_baseline.py."""
    from scripts.plot_baselines import derive_plot_prefix

    assert derive_plot_prefix(Path("xgboost_test_predictions.csv")) == "xgboost_test"
    assert derive_plot_prefix(Path("lightgbm_val_predictions.csv")) == "lightgbm_val"
    assert derive_plot_prefix(Path("custom_run.csv")) == "custom_run"


def test_plotting_empty_input_raises() -> None:
    """Verify plotting functions fail cleanly on empty DataFrames."""
    empty_df = pd.DataFrame()
    with pytest.raises(ValueError, match="cannot be empty"):
        plot_model_comparison(empty_df)
    with pytest.raises(ValueError, match="cannot be empty"):
        plot_actual_vs_predicted_timeseries(empty_df)
    with pytest.raises(ValueError, match="non-empty"):
        plot_residuals_distribution(empty_df)
    with pytest.raises(ValueError, match="cannot be empty"):
        plot_predicted_vs_actual_scatter(empty_df)
    with pytest.raises(ValueError, match="cannot be empty"):
        plot_category_confusion_matrix(empty_df)
