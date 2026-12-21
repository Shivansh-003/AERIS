# AERIS Automation & Utility Scripts

This directory contains standalone execution and development utility scripts:

* `ingest_city_day.py`: Ingests, validates, profiles, and converts raw historical air quality data (`city_day.csv`) into structured Parquet and metadata profile JSON (Data Acquisition & Validation).
* `run_eda.py`: Computes statistical distributions, missingness topology, IQR outliers, correlations, and generates publication-grade figures in `outputs/eda/figures/` and `outputs/eda/eda_report.json`.
* `run_preprocessing.py`: Executes leak-free chronological partitioning, city-aware forward-fill, training median imputation, and StandardScaler fitting strictly on the training partition (Data Preparation).
* `build_sequences.py`: Executes feature engineering (lag, rolling, ROC, volatility, calendar) and generates 30-day sliding lookback sequence tensors and next-day targets.
* `train_baseline.py`: Executes training, validation early stopping, hyperparameter tuning, evaluation metrics, and artifact saving for XGBoost and LightGBM tabular baselines.
* `plot_baselines.py`: Generates publication figures (comparison bar charts, time series forecasts, residual densities, scatter plots, confusion matrices) from saved prediction outputs.
* `build_notebook.py`: Generates structured Jupyter notebooks.

## Script Usage

### Ingestion & Validation Pipeline
```bash
python scripts/ingest_city_day.py [--raw-path PATH] [--output-parquet PATH] [--metadata-path PATH]
```

### Exploratory Data Analysis Pipeline
```bash
python scripts/run_eda.py [--parquet-path PATH] [--report-output PATH] [--figures-output PATH]
```

### Preprocessing & Splitting Pipeline
```bash
python scripts/run_preprocessing.py [--input-path PATH] [--output-dir PATH] [--artifacts-dir PATH]
```

### Feature Engineering & Sequence Generation Pipeline (Milestone 5)
```bash
python scripts/build_sequences.py [--save-format both] [--output-dir data/processed/sequences]
```

### Baseline Model Training Pipeline (Milestone 6: XGBoost & LightGBM)
```bash
python scripts/train_baseline.py --model both --early-stopping-rounds 25
```
Default output locations:
* Checkpoints: `artifacts/checkpoints/baselines/`
* Metrics: `artifacts/metrics/baselines/`
* Predictions: `outputs/baselines/predictions/`
* Figures: `outputs/baselines/figures/`

### Baseline Evaluation Figures
```bash
python scripts/plot_baselines.py [--metrics-path artifacts/metrics/baselines/baseline_comparison.csv]
```
