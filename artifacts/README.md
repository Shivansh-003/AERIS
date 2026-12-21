# AERIS Model & Preprocessing Artifacts

This directory stores serialized model checkpoints, scalers, and evaluation metrics produced across modeling and preprocessing workflows.

## Subdirectories

* `scalers/`: Backup copy of the raw feature `StandardScaler` (`scaler.joblib`, git-ignored).
  * **Canonical Preprocessing Scaler:** `data/artifacts/preprocessing/scaler.joblib` (bundle dict containing both feature `StandardScaler` and `target_scaler`, feature metadata, and training statistics).
* `checkpoints/`: Serialized model weights and feature manifests (git-ignored).
  * `checkpoints/baselines/`: Milestone 6 XGBoost & LightGBM checkpoints (`xgboost_baseline.joblib`, `lightgbm_baseline.joblib`, `baseline_feature_names.json`).
  * *(Planned for Milestone 7)*: PyTorch deep-learning checkpoints (`*.pt`).
* `metrics/`: Evaluation summaries and ablation outputs (git-ignored).
  * `metrics/baselines/`: Milestone 6 `baseline_metrics.json` and `baseline_comparison.csv`.
  * *(Planned for Milestone 8)*: Multi-model `benchmark_summary.json` and `ablation_study.json`.

> **Note:** Prediction CSV tables and diagnostic figures for baselines are stored under `outputs/baselines/predictions/` and `outputs/baselines/figures/` (git-ignored). Existing artifacts under `data/artifacts/` are retained until a future cleanup explicitly consolidates legacy mirrors.
