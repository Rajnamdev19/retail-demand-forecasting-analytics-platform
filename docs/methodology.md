# Retail Demand Forecasting and Analytics Platform: Methodology

**Project researcher and owner: Raj Namdev.**

This note describes the implemented Stage 6 protocol and its limitations.
The source of truth for executable configuration remains
[`notebooks/demand_analysis.ipynb`](../notebooks/demand_analysis.ipynb) and
[`pipeline_lib.py`](../pipeline_lib.py).

## Data and forecast objective

The included Kaggle competition training file contains 913,000 daily observations
from 2013-01-01 through 2017-12-31: 10 stores × 50 items, or 500 store-item
series, with 500 records on every date. The task is to forecast all series
across a 92-calendar-day horizon.

The notebook reads only `data/raw/store-item-demand-train.csv`. Before loading
it, the notebook calls `verify_training_dataset` and requires SHA-256
`038f25690a65149c94f86ddd3deceda20c037a5cfd754cafdfc539a72992f2ed`. The
configured GitHub raw URL is fallback/provenance metadata; it is not used by
the Stage 6 training workflow. Dataset acquisition was from the Kaggle
competition data page. Kaggle's [competition rules](https://www.kaggle.com/c/demand-forecasting-kernels-only/rules)
and [Terms of Use](https://www.kaggle.com/terms) govern use of the data. The
repository's MIT license does not apply to it. The project owner has confirmed
that the necessary permissions have been obtained to distribute the dataset,
trained models, source code, and associated project materials.

## Chronological partitions

| Partition | Inclusive dates | Dates | Rows |
|---|---|---:|---:|
| Search training | 2013-01-01–2017-06-30 | 1,642 | 821,000 |
| Validation | 2017-07-01–2017-09-30 | 92 | 46,000 |
| Final test | 2017-10-01–2017-12-31 | 92 | 46,000 |
| Champion refit | 2013-01-01–2017-09-30 | 1,734 | 867,000 |

Rows are sorted chronologically, and each date contains the complete 500-series
panel. The fixed date-grouped expanding-window splitter rejects incomplete,
duplicate, or unexpected date panels rather than splitting rows from the same
date across train and validation.

| Fold | Training dates | Validation dates |
|---|---|---|
| 1 | 2013-01-01–2016-10-03 | 2016-10-04–2017-01-01 |
| 2 | 2013-01-01–2017-01-01 | 2017-01-02–2017-04-01 |
| 3 | 2013-01-01–2017-04-01 | 2017-04-02–2017-06-30 |

Each fold validates on exactly 90 complete calendar dates. Validation and
test each cover the full 92-day quarter.

## Features and point-in-time availability

The model receives `date`, `store`, and `item`. `FeatureEngineer` derives:

- Calendar and cyclical terms: year, month, day, day of week, day of year,
  week of year, weekend/month-boundary indicators, and sine/cosine encodings.
- Historical demand means: global, store-item, store-item-day-of-week,
  item-month, and store-month aggregates.

For training rows, `fit_transform` computes each target-derived feature from
strictly earlier dates; same-date targets are excluded. It uses a deterministic
zero fallback where no earlier history exists. For validation, test, and
inference rows, `transform` uses aggregate state fitted from the training
history and does not update that state from incoming targets. Unseen entity
groups fall back to coarser fitted history/global training mean. Thus the
target-derived features use past demand without reading the current target or
future observations.

## Models and search

Each model uses a scikit-learn pipeline containing `FeatureEngineer`, a shared
preprocessor, and its regressor. Search uses `RandomizedSearchCV`, the
three-fold date-grouped splitter, negative SMAPE scoring, seed 42, eight
sampled configurations per family, `n_jobs=1`, and one-thread native thread
limits. The configured parameter spaces are:

| Model | Search parameters |
|---|---|
| LightGBM | `n_estimators`, `learning_rate`, `num_leaves`, `max_depth`, `subsample`, `colsample_bytree`, `min_child_samples`, `reg_lambda` |
| XGBoost | `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_lambda` |
| HistGradientBoosting | `max_iter`, `learning_rate`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization` |

The candidate values are explicitly defined in the notebook rather than
repeated here, so this document does not become a second source of model
configuration. The run comprises 72 cross-validation fits (8 × 3 × 3), three
search refits on the search-training partition, and one champion refit on all
pre-test data.

## Baselines and metrics

Two seasonal-naive baselines are evaluated separately from the trained models:

- **Weekly:** repeat the most recent observed value for the same weekday
  (7-day seasonal lag).
- **364-day:** use the corresponding observation 364 days earlier.

Both baselines discard history after the forecast origin. The validation
origin is 2017-06-30; the test origin is 2017-09-30. An unavailable source
observation uses the deterministic cold-start fallback.

Reported metrics are SMAPE, MAE, RMSE, R², and forecast bias percentage:

- SMAPE is the mean of `200 × |forecast − actual| / (|actual| + |forecast|)`;
  a row with both values zero contributes zero. Lower is better.
- MAE and RMSE are in sales units.
- Bias is `(mean(forecast) − mean(actual)) / mean(actual) × 100`; negative
  values indicate under-forecasting.
- R² is reported as a descriptive fit metric, not as the selection criterion.

Evaluation reports overall metrics and separate group metrics for forecast
horizon, store, item, store-item, month, and weekday. Horizon buckets are
**1–7, 8–30, 31–60, 61–90, and 91–92 days**; the final bucket ensures the
entire 92-day forecast is represented. Each grouped metric is calculated from
the observations in that group.

## Selection and final test protocol

Within each model family, the sampled configurations are ranked by mean
cross-validation SMAPE. The best searched estimator for each family is then
evaluated on the separate July–September validation window. Champion selection
uses validation SMAPE only. The champion is refitted through 2017-09-30 using
all 867,000 pre-test rows. Only after selection and refitting are its metrics
calculated on October–December 2017; the seasonal-naive references are also
reported separately. Test metrics do not tune configurations or choose the
champion.

The recorded validation comparison is:

| Model | Mean CV SMAPE | Validation SMAPE |
|---|---:|---:|
| LightGBM | 12.2960 | **10.8656** |
| HistGradientBoosting | 12.2775 | 10.8719 |
| XGBoost | 12.2729 | 10.8771 |

The selected LightGBM test results are SMAPE 12.2348, MAE 5.8045, RMSE 7.5356,
R² 0.9300, and bias −1.1948%. The run's comparison and detailed evaluation
files are in [`../reports/stage6/20261129T122534Z/`](../reports/stage6/20261129T122534Z/);
the model, feature-name artifact, and metadata are in
[`../models/stage6/20261129T122534Z/`](../models/stage6/20261129T122534Z/).
These artifacts are included in the repository. The API and dashboard verify
the recorded SHA-256 values for the pipeline and feature-name files before
deserialization.

**Important limitation:** the October–December 2017 test period was used in
historical evaluations before this approved Stage 6 run. The Stage 6 selection
procedure itself keeps test metrics out of tuning and champion selection, but
the test period is not pristine or an independent estimate untouched by all
prior work.

## Tracking and explainability

The preserved Stage 6 MLflow records use the experiment name
`store-demand-forecasting`; that execution identity is preserved. The current
notebook uses the portfolio project slug for future runs. MLflow records one
run for the selected configuration of each model family,
including its parameters, CV/validation metrics, dataset provenance, package
versions, random seed, and fold dates. Test metrics and the model contract are
logged to the champion run. The final provenance includes artifact hashes when
available.

The Stage 6 global importance figure is the LightGBM model's native feature
importance. It is not a SHAP summary. The Streamlit application displays
native LightGBM gain importance only when the verified champion is loaded; it
does not calculate or display SHAP values.

The root-level `models/model_metadata.json` is a legacy XGBoost record. The
current champion metadata is the run-scoped file under `models/stage6/`; the
legacy manual quality script should not be interpreted as validating the
Stage 6 champion.

## Power BI and AWS artifacts

The included Power BI report and AWS Lambda deployment assets predate Stage 6
and represent an earlier XGBoost workflow. The Power BI CSVs are static
snapshots; refreshing the report may require adjusting source-machine paths.
The AWS exporter explicitly accepts XGBoost only. Neither artifact set is
evidence of the Stage 6 LightGBM result or a current live deployment.
