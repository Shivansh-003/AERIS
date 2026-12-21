# AERIS: Engineering Roadmap & Milestones
**Adaptive Environmental Risk & Intelligence System**

---

## 1. Roadmap Overview & Execution Strategy

AERIS is organized into nine sequential engineering milestones. Each milestone defines explicit prerequisites, deliverables, and verification criteria to ensure systematic progress from foundational research to application deployment.

```mermaid
flowchart TD
    M1["Milestone 1: Project Foundation\n(Specifications & Research Design)"] --> M2["Milestone 2: Application Infrastructure\n(Monorepo, API, Dev Environment)"]
    M2 --> M3["Milestone 3: Data Acquisition & Validation\n(Dataset Ingestion & Quality Checks)"]
    M3 --> M4["Milestone 4: Data Cleaning & Preprocessing\n(Splits, Imputation & StandardScaler)"]
    M4 --> M5["Milestone 5: Feature Engineering & Sequences\n(82 Features & 30-Day Lookback Tensors)"]
    M5 --> M6["Milestone 6: Baseline ML Models\n(XGBoost & LightGBM on 2,460 Features)"]
    M6 --> M7["Milestone 7: Advanced Forecasting Models\n(LSTM, BiLSTM, Transformer, CNN-BiLSTM & Fuzzy Attn)"]
    M7 --> M8["Milestone 8: Evaluation & Explainability\n(Benchmarks, Ablations, SHAP & Attention XAI)"]
    M8 --> M9["Milestone 9: Application Integration & Deployment\n(API, 9-Page Dashboard, E2E & Docker)"]
```

---

## 2. Milestone Breakdown

---

### Milestone 1 — Project Foundation
* **Status:** `Complete`
* **Objective:** Establish the comprehensive technical requirements, system architecture, research baseline, mathematical formulations, API contracts, and user interface designs.
* **Key Tasks:**
  1. Author foundational project specification (`PROJECT_SPEC.md`).
  2. Design complete system architecture and data pipelines (`ARCHITECTURE.md`).
  3. Formulate research baseline and anti-leakage evaluation protocols (`RESEARCH_BASELINE.md`).
  4. Specify deep learning and tabular model mathematics (`MODEL_SPECIFICATION.md`).
  5. Define OpenAPI 3.1 REST contracts (`API_SPECIFICATION.md`).
  6. Blueprint user interface layouts and analytical views (`DASHBOARD_SPECIFICATION.md`).
* **Deliverables:** Complete root technical documentation suite.
* **Completion Criteria:** All specifications authored, peer-reviewed, and cross-consistent.

---

### Milestone 2 — Application Infrastructure
* **Status:** `Complete`
* **Objective:** Establish a clean, maintainable development environment for Python backend services and Next.js frontend clients.
* **Key Tasks:**
  1. Initialize Python environment with FastAPI, PyTorch, Pydantic, Scikit-learn, XGBoost, and LightGBM.
  2. Initialize Next.js 14 frontend with TypeScript, Tailwind CSS, and headless components.
  3. Configure code quality tools (`ruff`, `pytest`, `eslint`, `prettier`).
  4. Implement application core (`config`, `logging`, RFC 7807 error handling).
  5. Implement and verify `/api/v1/health` endpoint.
  6. Configure multi-stage Dockerfiles and Docker Compose.
* **Deliverables:** Operational backend API, frontend dev shell, and container definitions.
* **Completion Criteria:** Backend unit tests pass (`pytest`); frontend compiles (`next build`); health endpoint returns HTTP 200.

---

### Milestone 3 — Data Acquisition and Validation
* **Status:** `Complete`
* **Objective:** Ingest, validate, and store the historical multi-city Indian air quality dataset.
* **Key Tasks:**
  1. Ingest `city_day.csv` into `data/raw/`.
  2. Build schema validation engine to enforce column types and structure.
  3. Profile missing data distributions and temporal continuity across cities.
  4. Save validated, city-partitioned Parquet tables in `data/processed/`.
* **Deliverables:** `backend/app/data/ingestion.py`, `backend/app/data/schema.py`, `backend/app/data/eda.py`, validation test suite, `data/metadata/dataset_profile.json`, `outputs/eda/`.
* **Dependencies:** Milestone 2.
* **Completion Criteria:** Ingestion pipeline parses 100% of rows without unhandled exceptions; missingness distributions documented.

---

### Milestone 4 — Data Cleaning and Preprocessing
* **Status:** `Complete`
* **Objective:** Implement leak-free chronological partitioning, city-aware missing-value imputation, target-validity preservation, and `StandardScaler` normalization.
* **Key Tasks:**
  1. Partition data chronologically (70% Train, 15% Validation, 15% Test) strictly within individual cities.
  2. Derive `aqi_target_valid` mask strictly prior to imputation so imputed AQI is never used as ground truth.
  3. Apply per-city forward-fill followed by train-only median imputation (`city_forward_fill_then_train_median`).
  4. Fit `StandardScaler` (12 pollutants + separate `target_scaler` for `AQI`) strictly on the training partition; serialize canonical bundle to `data/artifacts/preprocessing/scaler.joblib` (with raw feature scaler backup in `artifacts/scalers/scaler.joblib`).
* **Deliverables:** `backend/app/data/preprocessing*.py`, `scripts/run_preprocessing.py`, `data/processed/{train,val,test}_city_day.parquet`, and preprocessing metadata/scaler artifacts.
* **Dependencies:** Milestone 3.
* **Completion Criteria:** Zero temporal leakage within city timelines; zero post-imputation NaNs across all splits; `aqi_target_valid` preserved.

---

### Milestone 5 — Feature Engineering and Sequence Generation
* **Status:** `Complete` *(known boundary-reset & calendar-continuity caveats documented in `data/README.md`)*
* **Objective:** Build the 82-feature engineering pipeline and construct 30-day supervised lookback sequences mapped to authentic next-day AQI targets.
* **Key Tasks:**
  1. Compute 8 cyclical calendar features, 12 lags, 28 rolling stats, 15 rates of change (ROC), and 6 volatility features alongside 13 base standardized channels (**82 features total**).
  2. Fit `StandardScaler` on the 61 continuous engineered features strictly on the training partition.
  3. Generate 30-day lookback windows ($T=30$) mapped to $\text{AQI}_{t+1}$ using `continuous_history` boundary mode and strict `aqi_target_valid == True` filtering.
  4. Export `.pt` and `.npz` sequence bundles plus `feature_scaler.joblib`, `sequence_features.json`, and `sequence_metadata.json`.
* **Deliverables:** `backend/app/data/feature*.py`, `backend/app/data/sequence*.py`, `scripts/build_sequences.py`, `data/processed/sequences/*.{pt,npz}`, and `data/artifacts/sequences/`.
* **Dependencies:** Milestone 4.
* **Completion Criteria:** Tensor shapes verified (`(15852, 30, 82)`, `(4261, 30, 82)`, `(4312, 30, 82)`); zero NaNs/Infs; all targets verified authentic.

---

### Milestone 6 — Baseline Machine Learning Models
* **Status:** `Implemented (Not Executed)`
* **Objective:** Implement, tune (validation only), and evaluate XGBoost and LightGBM tabular baselines on flattened 30×82 sequences (**2,460 features**).
* **Key Tasks:**
  1. Load 30-day tensors and deterministically flatten `(N, 30, 82)` → `(N, 2460)` (`t-29__...` through `t-0__...`).
  2. Implement XGBoost and LightGBM wrappers with validation early stopping and joblib persistence.
  3. Implement controlled validation-only hyperparameter tuning.
  4. Evaluate regression (RMSE, MAE, $R^2$, MAPE) and CPCB NAQI metrics (Accuracy, Macro F1, Severe Recall) and generate diagnostic plots.
* **Deliverables:** `backend/app/models/`, `backend/app/evaluation/`, `scripts/train_baseline.py`, `scripts/plot_baselines.py`, `docs/milestones/milestone_6_baselines.md`.
* **Standardized Outputs (on execution):** `artifacts/checkpoints/baselines/`, `artifacts/metrics/baselines/`, `outputs/baselines/predictions/`, `outputs/baselines/figures/`.
* **Dependencies:** Milestone 5.
* **Completion Criteria:** Both baselines trained, tuned, and evaluated with reproducible artifacts saved.

---

### Milestone 7 — Advanced Forecasting Models
* **Status:** `Not Started`
* **Objective:** Implement and train sequential deep-learning baselines, temporal attention, and the proposed fuzzy logic-modulated attention hybrid.
* **Key Tasks:**
  1. Implement PyTorch `Dataset`/`DataLoader` pipeline and reusable training/checkpointing loop.
  2. Implement and train LSTM, BiLSTM, Transformer Encoder, and hybrid 1D-CNN + BiLSTM baselines.
  3. Implement Bahdanau-style temporal attention over BiLSTM hidden states.
  4. Implement fuzzy membership functions (Gaussian, Trapezoidal) and rule aggregation over pollutant ROC dynamics *(requires raw/unstandardized ROC or recalibrated thresholds — see `data/README.md`)*.
  5. Train and serialize `cnn_bilstm_fuzzy_attn.pt` into `artifacts/checkpoints/`.
* **Deliverables:** PyTorch model modules under `backend/app/models/`, `backend/app/fuzzy/`, and trained checkpoints in `artifacts/checkpoints/`.
* **Dependencies:** Milestone 6.
* **Completion Criteria:** All 6 DL architectures converge cleanly; attention weights satisfy $\sum \alpha_t = 1.0$; fuzzy multipliers respond dynamically to ROC surges.

---

### Milestone 8 — Evaluation and Explainability
* **Status:** `Partially Complete` *(shared regression/NAQI metrics & plotting utilities exist from M6; XAI & ablations not started)*
* **Objective:** Conduct rigorous 8-model benchmarking, systematic ablation experiments, error analysis, and explainability attribution.
* **Key Tasks:**
  1. Evaluate all 8 model families on the held-out test partition using unified metrics (RMSE, MAE, $R^2$, MAPE, NAQI Accuracy, Macro F1, Severe Recall).
  2. Execute ablation grid isolating Conv1D, BiLSTM, Temporal Attention, and Fuzzy ROC contributions.
  3. Implement SHAP / Integrated Gradients / permutation importance, attention weight extraction, and subgroup error analysis (by city and NAQI bucket).
  4. Implement counterfactual What-If scenario simulation engine.
* **Deliverables:** `backend/app/xai/`, `artifacts/metrics/benchmark_summary.json`, `artifacts/metrics/ablation_study.json`, and analysis reports under `outputs/`.
* **Dependencies:** Milestone 7.
* **Completion Criteria:** Complete 8-model benchmark and ablation matrix generated with zero missing test evaluations.

---

### Milestone 9 — Application Integration and Deployment
* **Status:** `Not Started` *(FastAPI core + Next.js dev shell exist from M2)*
* **Objective:** Expose trained models through FastAPI endpoints, connect all 9 analytical dashboard views, run E2E validation, and verify containerized deployment.
* **Key Tasks:**
  1. Implement in-memory `ModelRegistry` and prediction, forecast, metrics, explainability, fuzzy analysis, and simulation endpoints under `/api/v1`.
  2. Build full Next.js UI views (Overview, Map, Forecast Studio, Model Lab, Explainability, Fuzzy Intelligence, What-If Simulator, Data Explorer, System).
  3. Connect frontend components via typed API client and integrate map engine.
  4. Author end-to-end integration tests (`tests/test_e2e.py`) and verify `docker compose up --build`.
* **Deliverables:** Fully integrated web dashboard, operational REST API, validated Docker Compose stack, and E2E test suite.
* **Dependencies:** Milestone 8.
* **Completion Criteria:** All 9 dashboard pages render live backend data; `docker compose up --build` starts healthy services; all E2E tests pass.

---

## 3. Engineering Decisions & Empirical Validation Tracker

The following architectural and methodological choices are tracked for empirical resolution during development:

| Decision ID | Topic | Options Evaluated | Target Milestone | Rationale & Resolution Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **DEC-01** | Feature Scaler Selection | `StandardScaler` (implemented) vs `RobustScaler` / `MinMaxScaler` | Milestone 4 | Currently implemented with `StandardScaler` (train-only). Revisit empirically if extreme outliers (e.g., `AQI` max 2049) degrade DL training. |
| **DEC-02** | Imputation Strategy | `city_forward_fill_then_train_median` (implemented) vs Interpolation / MICE | Milestone 4 | Currently implemented with per-city ffill + train median; evaluate boundary continuity and high-missingness volatiles (`Xylene` 61%). |
| **DEC-03** | Loss Function Selection | MSE vs Huber Loss vs Quantile Loss | Milestone 7 | Huber loss provides robust quadratic behavior for standard errors and linear penalty for extreme outliers, preventing gradient explosion. |
| **DEC-04** | Fuzzy Membership Adaptation | Fixed Expert Curves vs Learnable Parameters (raw vs scaled ROC) | Milestone 7 | Benchmark fixed vs learnable curves; requires unstandardized ROC inputs or recalibrated thresholds. |
| **DEC-05** | Map Rendering Engine | MapLibre GL JS vs Leaflet | Milestone 9 | MapLibre provides superior vector performance for national coordinates; Leaflet offers zero-dependency simplicity. |
| **DEC-06** | Scenario State Storage | In-memory cache vs Embedded SQLite | Milestone 9 | SQLite provides zero-configuration local persistence for user-created What-If scenarios without external database daemons. |
| **DEC-07** | M5 Boundary & Continuity | Per-split features vs continuous pre-split backward features; calendar gaps | Milestone 5 / 7 | Documented in `data/README.md`; decide whether to regenerate sequences with continuous backward history and calendar-gap checks before DL training. |
