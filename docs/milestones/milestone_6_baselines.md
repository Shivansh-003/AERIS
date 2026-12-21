# Milestone 6 — Baseline Machine Learning Models

## 1. Overview & Baseline Rationale

As part of the empirical modeling benchmark for AERIS, gradient boosted decision tree (GBDT) algorithms serve as the primary non-sequential tabular baselines:
1. **XGBoost Regressor (Extreme Gradient Boosting)**: Implements exact/histogram-based split finding with second-order gradient approximations and $L_1$/$L_2$ regularization.
2. **LightGBM Regressor (Light Gradient Boosted Machine)**: Uses leaf-wise (best-first) tree growth with histogram-based binning for computational efficiency and strong gradient-based splitting across high-dimensional feature spaces.

These tabular baselines establish a rigorous benchmark against which subsequent recurrent, convolutional, and attention-based deep learning architectures will be compared.

---

## 2. 30-Day Lookback Sequence Flattening

To apply tree-based gradient boosting models to temporal time-series observations, each 30-consecutive-day sequence tensor $(N, 30, 82)$ is deterministically flattened into a 2,460-dimensional tabular row vector $(N, 2460)$:

$$\mathbf{X}_{3D} \in \mathbb{R}^{N \times 30 \times 82} \longrightarrow \mathbf{X}_{\text{flat}} \in \mathbb{R}^{N \times 2460}$$

### Deterministic Column Naming Convention
Columns are ordered chronologically from lookback step $t-29$ (earliest day in window) to $t-0$ (current day $t$), across each of the 82 engineered base features:

- `t-29__scaled_PM2.5`, `t-29__scaled_PM10`, ..., `t-29__AQI_volatility_14`
- `t-28__scaled_PM2.5`, `t-28__scaled_PM10`, ..., `t-28__AQI_volatility_14`
- ...
- `t-0__scaled_PM2.5`, `t-0__scaled_PM10`, ..., `t-0__AQI_volatility_14`

### Partition Dimensions
- **Training Set**: $(15852, 2460)$ with targets $(15852,)$
- **Validation Set**: $(4261, 2460)$ with targets $(4261,)$
- **Held-Out Test Set**: $(4312, 2460)$ with targets $(4312,)$

---

## 3. Strict Split Isolation & Anti-Leakage Protocol

To ensure empirical validity and prevent data leakage:
1. **Training Split**: Used strictly for parameter fitting.
2. **Validation Split**: Used strictly for early stopping monitoring and hyperparameter selection.
3. **Held-Out Test Split**: Strictly unobserved during feature scaling, model fitting, and hyperparameter tuning. Evaluated only during final manual experimentation.

---

## 4. Evaluation Metrics & Categorical Mapping

### Primary Regression Metrics
The primary supervised objective is continuous next-day AQI prediction:
- **Root Mean Squared Error (RMSE)**: Penalizes large forecasting errors.
- **Mean Absolute Error (MAE)**: Measures average absolute magnitude of errors.
- **Coefficient of Determination ($R^2$)**: Evaluates variance explained.
- **Mean Absolute Percentage Error (MAPE)**: Measures relative percentage error.

### Secondary Categorical Classification Metrics
Continuous AQI forecasts ($\widehat{\text{AQI}}_{t+1}$) are mapped post-hoc into official Central Pollution Control Board (CPCB) NAQI categories:

| AQI Range | Category |
| :--- | :--- |
| $[0, 50]$ | Good |
| $(50, 100]$ | Satisfactory |
| $(100, 200]$ | Moderate |
| $(200, 300]$ | Poor |
| $(300, 400]$ | Very Poor |
| $> 400$ | Severe |

From this conversion, secondary public health hazard metrics are computed:
- **AQI Category Accuracy**
- **AQI Category Macro F1**
- **Severe Bucket Recall** (Sensitivity to hazardous $> 400$ AQI episodes)

---

## 5. Manual Training Workflow & Commands

All training execution is manual and reproducible via `scripts/train_baseline.py`.

### Train Both Baselines with Default Configurations
```bash
python scripts/train_baseline.py --model both --early-stopping-rounds 25
```

### Train Only XGBoost Regressor
```bash
python scripts/train_baseline.py --model xgboost --n-estimators 300 --learning-rate 0.03 --max-depth 6
```

### Train Only LightGBM Regressor
```bash
python scripts/train_baseline.py --model lightgbm --n-estimators 400 --learning-rate 0.03 --num-leaves 31
```

### Execute Validation-Based Hyperparameter Tuning
```bash
python scripts/train_baseline.py --model both --tune
```

---

## 6. Output Artifacts & Reports

Execution of the training scripts populates the following standardized local (git-ignored) directories:

- **Model Checkpoints**: `artifacts/checkpoints/baselines/`
  - `xgboost_baseline.joblib`
  - `lightgbm_baseline.joblib`
  - `baseline_feature_names.json`
- **Evaluation Metrics**: `artifacts/metrics/baselines/`
  - `baseline_metrics.json`
  - `baseline_comparison.csv`
- **Predictions**: `outputs/baselines/predictions/`
  - `xgboost_val_predictions.csv`
  - `xgboost_test_predictions.csv`
  - `lightgbm_val_predictions.csv`
  - `lightgbm_test_predictions.csv`
- **Diagnostic Figures**: `outputs/baselines/figures/`
  - `baseline_model_comparison.png`
  - `<model>_test_timeseries.png`
  - `<model>_test_residuals.png`
  - `<model>_test_scatter.png`
  - `<model>_test_confusion_matrix.png`

> **Execution Status:** Implemented but **not yet executed**. None of the output directories or files above exist until `scripts/train_baseline.py` is run manually.

---

## 7. Baseline Limitations

1. **Loss of Temporal Topology**: Flattening $30 \times 82$ into $2460$ dimensions treats temporal steps as independent tabular features, without inductive biases for temporal continuity or sequential order.
2. **High Dimensionality**: 2,460 features increase memory footprints and tree depth requirements compared to compact recurrent networks.
3. **Inability to Learn Dynamical Representation**: Tree splits cannot dynamically modulate historical time steps based on non-linear rate-of-change dynamics, highlighting the need for attention mechanisms.
