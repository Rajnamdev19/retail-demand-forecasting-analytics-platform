# Retail Demand Forecasting and Analytics Platform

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

The Streamlit application supports individual forecasts, CSV batch forecasts,
historical context, and per-prediction explanations.

## Project and data

The dataset is the Kaggle [Store Item Demand Forecasting
Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only): 913,000
daily observations from 2013-01-01 through 2017-12-31, covering 10 stores,
50 items, and 500 complete store-item series. Each date contains 500 rows.

The Stage 6 run used the local
`data/raw/store-item-demand-train.csv`, acquired from the Kaggle competition
data page, with SHA-256
`038f25690a65149c94f86ddd3deceda20c037a5cfd754cafdfc539a72992f2ed`. The
notebook requires that local file and verifies its hash before analysis; it
does not download the configured GitHub fallback URL.

Obtain the data through Kaggle and follow the [competition
rules](https://www.kaggle.com/c/demand-forecasting-kernels-only/rules) and
[Kaggle Terms of Use](https://www.kaggle.com/terms). The repository's MIT
license covers its original code and documentation, not the competition data.
This project does not claim data redistribution rights.

The original working tree also contains historical Power BI CSV/workbook
snapshots and other data-derived outputs. Their redistribution rights have not
been established. The sanitized portfolio copy excludes datasets, these
row-level/dashboard outputs, generated evaluation figures, and model binaries.
Do not distribute the original working tree as a ZIP or repository snapshot.

## Stage 6 results

The completed Stage 6 run metadata and aggregate results in this worktree are under
[`reports/stage6/20261129T122534Z/`](reports/stage6/20261129T122534Z/) and its
model metadata is under
[`models/stage6/20261129T122534Z/`](models/stage6/20261129T122534Z/).
The sanitized portfolio copy retains metadata and aggregate JSON results only;
it excludes fitted model binaries, row-level evaluation outputs, and generated
figures. To serve predictions, provision the verified model artifacts
separately after confirming their distribution rights. Historical MLflow run
identities and provenance are preserved as recorded; the logged model binary
is not included in the sanitized copy.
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
run-specific artifact directory. The Streamlit app calculates per-record SHAP
waterfall explanations; the Stage 6 global importance graphic is native model
feature importance, not a SHAP summary.

```text
Local Kaggle CSV → hash/structure checks → notebook EDA and feature pipeline
                  → three-model CV and validation selection → MLflow/results
                  → versioned pipeline artifacts → FastAPI and Streamlit
```

The validation comparison and test metrics above are aggregate results. The
run-specific plots and row-level reports are retained only in the original
working tree and are excluded from the sanitized portfolio copy.

## Setup and local use

Requirements: Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
```

### Re-run the experiment

Place the Kaggle training file at
`data/raw/store-item-demand-train.csv`. Confirm the SHA-256 in PowerShell:

```powershell
(Get-FileHash data/raw/store-item-demand-train.csv -Algorithm SHA256).Hash.ToLower()
```

It must match the value above. The notebook verifies this before reading the
CSV. To inspect or deliberately rerun the analysis:

```powershell
uv run jupyter lab notebooks/demand_analysis.ipynb
```

Running the notebook trains models and writes run outputs; it is not required
to use an already available model artifact.

### Run the API and dashboard

Serving requires `final_pipeline.joblib`, `feature_names.joblib`, and
`model_metadata.json` in the same model artifact directory. The Stage 6
artifacts are currently at
`models/stage6/20261129T122534Z/`. A clean clone may not include these local
run artifacts; provide them separately before starting either application.

In one PowerShell terminal:

```powershell
$env:MODEL_ARTIFACT_DIR = "models/stage6/20261129T122534Z"
uv run uvicorn app.api:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
$env:MODEL_ARTIFACT_DIR = "models/stage6/20261129T122534Z"
$env:API_URL = "http://127.0.0.1:8000"
uv run streamlit run app/streamlit_app.py --server.port 8501
```

Open the dashboard at <http://localhost:8501>. The API provides:

| Route | Purpose |
|---|---|
| `GET /health` | Process/model health information |
| `GET /ready` | Readiness; returns success only when the model loads |
| `GET /metrics` | Basic in-process request counters |
| `POST /predict` | One `{date, store, item}` forecast |
| `POST /predict/batch` | CSV upload with `date,store,item` columns |

`date` must be a valid `YYYY-MM-DD` date; `store` must be 1–10 and `item`
1–50. A single prediction returns `predicted_sales` and `demand_level`.
Interactive request schemas are available at <http://localhost:8000/docs>.

### Docker Compose

The Compose configuration builds the API and dashboard images locally, mounts
the local `models/` directory, and defaults both services to the Stage 6
artifact directory above. With those model files present:

```powershell
docker compose up --build
```

The API is at <http://localhost:8000>, the dashboard at
<http://localhost:8501>, and the API container's health check uses `/ready`.
Stop the services with `docker compose down`.

The Stage 7 local validation built both images and exercised the Compose
services with the Stage 6 LightGBM model. This is not a claim that a public
service or published container image is currently available. The Render
manifest exists but does not provision the current run artifacts, and a public
Render deployment has not been validated. The GitHub container workflow is
configured to fetch a `models-v1` release; availability of a compatible
published model release or image is not asserted here.

## Supporting assets and historical integrations

The legacy Power BI report is an historical XGBoost-era artifact, not
connected to the Stage 6 LightGBM pipeline. Its report definition and
data-bearing snapshots are excluded from the sanitized portfolio copy because
the source paths are machine-specific and redistribution rights have not been
established.

The AWS Lambda exporter in [`aws/`](aws/) describes an earlier XGBoost model.
It rejects non-XGBoost models and does not support the Stage 6 champion. The
historical deployment evidence is retained only in the original working tree
pending review of its resource identifiers; details about the legacy code are
in the [AWS notes](aws/README.md).

The root-level `models/model_metadata.json` is also a legacy XGBoost record.
The Stage 6 LightGBM metadata is run-scoped under `models/stage6/`. The
optional/manual model-quality script reads the legacy root metadata and is not
a quality gate for the current champion.

## Repository map

```text
app/                         FastAPI API and Streamlit application
aws/                         Historical XGBoost Lambda export/deployment
Historical Power BI assets   Omitted from the sanitized portfolio copy
data/raw/                     Local-only training data (gitignored)
docs/methodology.md          Experiment protocol and limitations
figures/stage6/<run-id>/     Local figures; excluded from sanitized copy
models/stage6/<run-id>/      Run-specific model artifacts
notebooks/demand_analysis.ipynb
pipeline_lib.py              Shared features, metrics, splits, provenance
reports/stage6/<run-id>/     Run-specific reports and execution records
reports/executive_summary.md Project summary
tests/                       Pytest suite
```

CI runs Ruff and the test suite. The dependency audit is advisory. Container
publishing is defined in a separate workflow and depends on a compatible,
authorized model artifact release.

## License

The [MIT License](LICENSE) retains the original copyright notice and separately
identifies Raj Namdev's contributions to this portfolio version. It does not
transfer rights in inherited material or cover Kaggle data. See the data and
attribution notes above before redistributing any artifacts.
