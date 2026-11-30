# Retail Demand Intelligence

## Retail Demand Forecasting and Analytics Platform

- **Project:** Retail Demand Forecasting and Analytics Platform
- **Project Owner:** Raj Namdev
- **Primary Developer and Maintainer:** Raj Namdev

This portfolio project incorporates an acquired source baseline. The existing
MIT notice for inherited work is retained; no copyright transfer is asserted.

## Ownership and contributions

Contributions by Raj Namdev to this portfolio version include:

- Point-in-time-safe feature engineering and chronological expanding-window CV.
- Seasonal-naive baselines and the forecasting evaluation framework.
- XGBoost, LightGBM, and HistGradientBoosting comparison and Stage 6 evaluation.
- Validation-based LightGBM champion selection and serving integration.
- FastAPI, Streamlit, and Docker integration and validation.
- Tests, provenance/reproducibility improvements, and project documentation.

These credits describe the portfolio work and do not claim authorship of
inherited components. The original copyright notice remains in [LICENSE](LICENSE).

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A daily retail-demand forecasting project for 500 store-item series. It compares
three global gradient-boosting models, selects a champion using a chronological
validation window, and serves forecasts through FastAPI and Streamlit.

The Streamlit application supports individual and CSV batch forecasts,
historical context, and model intelligence based on native LightGBM gain
importance and saved Stage 6 evaluation reports. It does not calculate or
display SHAP explanations.

## Project and data

The dataset is the Kaggle [Store Item Demand Forecasting
Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only): 913,000
daily observations from 2013-01-01 through 2017-12-31, covering 10 stores,
50 items, and 500 complete store-item series. Each date contains 500 rows.

The Stage 6 run used the included
`data/raw/store-item-demand-train.csv`, acquired from the Kaggle competition
data page, with SHA-256
`038f25690a65149c94f86ddd3deceda20c037a5cfd754cafdfc539a72992f2ed`. The
notebook requires that file and verifies its hash before analysis; it does not
download the configured GitHub fallback URL. The project owner has confirmed
that the necessary permissions have been obtained to distribute the dataset,
trained models, source code, and associated project materials. The dataset
remains subject to applicable Kaggle competition rules and terms; the
repository's MIT license covers the project code, not third-party data.

The included `dashboard/` folder contains the historical Power BI project,
workbook, and static CSV snapshots. These are legacy XGBoost-era, point-in-time
assets rather than a live connection to the Stage 6 LightGBM service. Some
Power Query definitions retain source-machine paths; see
[`dashboard/README.md`](dashboard/README.md) before refreshing them elsewhere.

## Stage 6 results

The completed Stage 6 run metadata and evaluation results are under
[`reports/stage6/20261129T122534Z/`](reports/stage6/20261129T122534Z/) and its
model metadata is under
[`models/stage6/20261129T122534Z/`](models/stage6/20261129T122534Z/).
The repository includes the trained pipeline, feature names, metadata,
row-level evaluation report, model-comparison results, figures, and recorded
Stage 6 MLflow runs. Model files are stored using Git LFS. Install Git LFS and
fetch its objects (`git lfs pull`) if the checkout contains pointer files.
Before deserialization, the API and dashboard verify the pipeline and
feature-name SHA-256 values recorded in Stage 6 metadata and reject metadata
identifying another model family.

| Artifact | SHA-256 |
|---|---|
| Training dataset | `038f25690a65149c94f86ddd3deceda20c037a5cfd754cafdfc539a72992f2ed` |
| `final_pipeline.joblib` | `7a511499ba797c48f678eb8aae0b3976f825a9b14b1fd25b3d4ee3f5e33d066b` |
| `feature_names.joblib` | `c9c90d5f02cbef396ac2bb2e7d18bf1d32032deeacc4b1db1e99d29a25b4b57e` |
The table reports mean CV SMAPE and validation SMAPE for the selected search
configuration from each model family. Lower SMAPE is better.

| Model | CV SMAPE | Validation SMAPE |
|---|---:|---:|
| LightGBM | 12.2960 | **10.8656** |
| HistGradientBoosting | 12.2775 | 10.8719 |
| XGBoost | 12.2729 | 10.8771 |

LightGBM was selected using validation SMAPE, refitted on all pre-test data
(867,000 rows through 2017-09-30), then evaluated on the 92-day test period.
The test metrics are **SMAPE 12.2348**, **MAE 5.8045**, **RMSE 7.5356**,
**R² 0.9300**, and **bias −1.1948%**.

**Evaluation limitation:** the October–December 2017 period had been used in
historical comparisons before the approved Stage 6 run. Stage 6 did not use
test metrics to tune or select its champion, but this is not a pristine,
never-before-seen test set. See [the methodology and limitations](docs/methodology.md).

## Method and architecture

The notebook uses a single pooled model across all 500 series. Its scikit-learn
pipeline creates calendar/cyclical features and historical demand aggregates.
Training-row aggregates use strictly earlier dates; validation, test, and
future transforms use only the fitted training history. The search compares
LightGBM, XGBoost, and HistGradientBoosting with eight sampled configurations
per model and three date-grouped expanding folds. The detailed folds, feature
availability rules, metrics, and test-set caveat are documented in
[`docs/methodology.md`](docs/methodology.md).

The served pipeline is persisted with the custom `FeatureEngineer` in
[`pipeline_lib.py`](pipeline_lib.py). FastAPI and Streamlit load the same
run-specific artifact directory. Model Intelligence uses native LightGBM gain
importance from the loaded champion and the saved Stage 6 validation comparison;
it does not calculate SHAP values.

```text
Local Kaggle CSV → hash/structure checks → notebook EDA and feature pipeline
                  → three-model CV and validation selection → MLflow/results
                  → versioned pipeline artifacts → FastAPI and Streamlit
```

The validation comparison and test metrics above are aggregate results.
Detailed evaluation outputs and run-specific plots are retained under the
Stage 6 report and figure directories.

## Setup and local use

Requirements: Python 3.11 or later and [uv](https://docs.astral.sh/uv/).
The Stage 6 artifact was fitted with Python 3.12.16; use Python 3.12 when
serving this serialized pipeline to stay aligned with its recorded runtime.
Install Git LFS before cloning, then run `git lfs pull` after clone to ensure
large data and model files are materialized rather than left as pointer files.

```powershell
uv sync --python 3.12.16
```

### Re-run the experiment

The training dataset and canonical model artifacts are included. Verify the
dataset SHA-256 in PowerShell:

```powershell
(Get-FileHash data/raw/store-item-demand-train.csv -Algorithm SHA256).Hash.ToLower()
```

It must match the value above. The notebook verifies this before reading the
CSV. To inspect the historical experiment:

```powershell
uv run jupyter lab notebooks/demand_analysis.ipynb
```

Executing the notebook trains models and writes run outputs; it is not
required to use the included model artifact.

### Run the API and dashboard

Serving uses `final_pipeline.joblib`, `feature_names.joblib`, and
`model_metadata.json` from the included canonical Stage 6 directory:
`models/stage6/20261129T122534Z/`. This is the default; `MODEL_ARTIFACT_DIR`
is optional and any custom directory must contain a hash-verified LightGBM
bundle.

In one PowerShell terminal:

```powershell
uv run uvicorn app.api:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
$env:API_URL = "http://127.0.0.1:8000"
uv run streamlit run app/streamlit_app.py --server.port 8501
```

Open the dashboard at <http://localhost:8501>. The API provides:

| Route | Purpose |
|---|---|
| `GET /health` | Process liveness and model status |
| `GET /ready` | Forecast readiness; requires a verified model |
| `GET /metrics` | Basic in-process request counters |
| `POST /predict` | One `{date, store, item}` forecast |
| `POST /predict/batch` | CSV upload with `date,store,item` columns |

`date` must be a valid `YYYY-MM-DD` date; `store` must be 1–10 and `item`
1–50. A single prediction returns `predicted_sales` and `demand_level`.
Interactive request schemas are available at <http://localhost:8000/docs>.

### Docker Compose

The Compose configuration builds both images from the included code, data,
and model artifacts. The API and dashboard default to the Stage 6 artifact
directory above:

```powershell
docker compose up --build
```

The API is at <http://localhost:8000>, the dashboard at
<http://localhost:8501>. Compose uses `/health` as a process-liveness
dependency, so the dashboard still starts if model files are missing or fail
verification; forecast endpoints report not-ready while saved model insights
remain available. `/ready` remains the forecast-readiness check.
Stop the services with `docker compose down`.

The Docker build and Compose configuration include the verified model and
training data. The manual GitHub container workflow checks out Git LFS objects,
builds and smoke-tests the included model, and publishes only when its explicit
input is enabled. No public container image or live service is asserted here.
The Render manifest does not provision the current run artifacts, and a public
Render deployment has not been validated.

## Supporting assets and historical integrations

The legacy Power BI report is an historical XGBoost-era artifact, not
connected to the Stage 6 LightGBM pipeline. Its report definition and
data-bearing snapshots are included as supporting project material. Power BI
refresh may require updating machine-specific paths documented in
[`dashboard/README.md`](dashboard/README.md).

The historical `reports/model_comparison.csv`, `docs/model_metrics.png`,
`docs/dashboard.gif`, and `docs/demand_ui.gif` depict the earlier XGBoost-era
project. They are retained for historical context and are **not** Stage 6
LightGBM results or screenshots of the redesigned Streamlit application. Use only
`reports/stage6/20261129T122534Z/` for the current model comparison and
evaluation.

The AWS Lambda exporter in [`aws/`](aws/) describes an earlier XGBoost model.
It rejects non-XGBoost models and does not support the Stage 6 champion. The
historical deployment evidence containing account/resource identifiers is not
included; the recorded AWS resources were torn down. Details and limitations
are in the [AWS
notes](aws/README.md).

The root-level `models/model_metadata.json` is a legacy XGBoost record and is
not used for serving or the optional/manual model-quality gate. Both use the
canonical Stage 6 LightGBM metadata.

## Repository map

```text
app/                         FastAPI API and Streamlit application
aws/                         Historical XGBoost Lambda export/deployment
dashboard/                   Historical Power BI project, workbook and data
data/raw/                     SHA-256-verified training dataset (Git LFS)
docs/methodology.md          Experiment protocol and limitations
figures/stage6/<run-id>/     Stage 6 evaluation figures
mlruns/stage6/<run-id>/      Recorded experiment runs and logged artifacts
models/stage6/<run-id>/      Hash-verified model artifacts (Git LFS)
notebooks/demand_analysis.ipynb
pipeline_lib.py              Shared features, metrics, splits, provenance
reports/stage6/<run-id>/     Run-specific reports and execution records
reports/executive_summary.md Project summary
tests/                       Pytest suite
```

CI fetches Git LFS objects, runs Ruff and the test suite including a real
Stage 6 model-serving smoke test, and performs an advisory dependency audit.
The Docker Compose validation workflow also checks the LFS artifact hashes,
builds and starts both services, and exercises API readiness, single and batch
forecasts, dashboard HTTP, and dashboard-to-API connectivity. It does not
publish images. Container publishing remains manual and gated by its own image
build and forecast smoke test; no separate model release is required.

## License

The [MIT License](LICENSE) retains the original copyright notice and separately
identifies Raj Namdev's contributions to this portfolio version. It does not
transfer rights in inherited material or cover Kaggle data. The project owner
reports having obtained the additional permissions for the included
distribution; third-party dataset terms still apply.
