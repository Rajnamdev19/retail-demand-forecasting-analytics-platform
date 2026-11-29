# Executive Summary: Retail Demand Forecasting and Analytics Platform

**Project owner and researcher: Raj Namdev.**

## Objective and data

The project forecasts daily sales for 50 items across 10 stores (500
store-item series) using the Kaggle [Store Item Demand Forecasting
Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only) dataset.
The local source file contains 913,000 daily rows from 2013-01-01 through
2017-12-31, with a complete 500-record panel for every date.

The dataset was acquired from the Kaggle competition page and is not included
in the repository. The Stage 6 workflow requires a local file whose SHA-256
matches the recorded value and does not download the configured fallback URL.
The dataset is subject to Kaggle's competition rules and terms; the repository
MIT license applies to original project code, not to the dataset.

## Modeling and result

The experiment compares LightGBM, XGBoost, and scikit-learn
HistGradientBoosting. It uses three expanding, date-grouped cross-validation
folds and selects among model families on a separate validation quarter using
SMAPE. Features include calendar terms and target-derived historical means;
training-row aggregates use strictly earlier dates, while future transforms
use only fitted history.

| Model | Mean CV SMAPE | Validation SMAPE |
|---|---:|---:|
| LightGBM | 12.2960 | **10.8656** |
| HistGradientBoosting | 12.2775 | 10.8719 |
| XGBoost | 12.2729 | 10.8771 |

LightGBM was selected by validation SMAPE and refitted through 2017-09-30 on
867,000 pre-test rows. On the 92-day period from 2017-10-01 through 2017-12-31,
the recorded metrics are:

| Metric | Result |
|---|---:|
| SMAPE | 12.2348 |
| MAE | 5.8045 sales |
| RMSE | 7.5356 sales |
| R² | 0.9300 |
| Bias | −1.1948% |

The comparisons and final metrics are available in
[`stage6/20261129T122534Z/`](stage6/20261129T122534Z/).

## Interpretation and limitations

The notebook's exploratory analysis examines calendar seasonality and demand
differences across stores and items. The model uses those patterns through
calendar features and historical aggregates; the Stage 6 global feature chart
is native LightGBM importance. Streamlit can calculate an individual
prediction's SHAP waterfall explanation.

The October–December 2017 test period had already been used in historical
evaluations before the approved Stage 6 run. Stage 6 does not use test metrics
for tuning or champion selection, but the test period is not a pristine,
never-before-seen holdout. The test metrics should therefore be read with that
limitation in mind.

The repository includes FastAPI and Streamlit serving applications, and Stage
7 validated them and the local Docker Compose services using the Stage 6
LightGBM artifact. The Power BI dashboard and AWS Lambda deployment record are
historical XGBoost-era assets; they are not connected to the current champion.

No inventory simulation, realized operational savings, or ROI study was
performed. Forecast accuracy alone does not establish a business impact or
financial return.
