# Power BI Demand Planning Report

**Current project owner and maintainer: Raj Namdev.** This report is retained
as a historical XGBoost-era artifact; this attribution does not claim that its
original dashboard implementation was independently developed for the current
LightGBM project.

The PBIP definition, workbook, and CSV data snapshots are included as
supporting project material. The project owner has confirmed the necessary
permissions for distribution. Kaggle dataset terms still apply to the
competition data, which is not relicensed by this repository's MIT license.
The report will not refresh until its original-machine paths are updated.

## Status and scope

This PBIP/PBIR report is a **static, historical XGBoost-era dashboard
snapshot**, not a live view of the Stage 6 LightGBM pipeline. The original
included CSV inputs under `dashboard/data/` include:

- A 90-day future forecast for 500 store-item series (45,000 rows) beginning
  2018-01-01.
- A historical test-forecast output and model-comparison tables from the
  earlier XGBoost run. Those files report test SMAPE 12.3258 for XGBoost.

These are not the Stage 6 92-day evaluation results. Use the Stage 6 run
reports under `reports/stage6/20261129T122534Z/` for the current model
comparison and LightGBM test metrics. The Power BI report does not regenerate
forecasts from the current model.

## Open and refresh

Open `DemandPlanning/DemandPlanning.pbip` in Power BI Desktop. Its semantic
model currently contains absolute Windows `File.Contents` paths from the
original authoring machine. Before refresh, update those paths to the CSVs in
this directory, for example `dashboard/data/sales_history.csv` and the other
files under `dashboard/data/`. The report cannot refresh correctly on another
machine until those paths are changed. Save the project after updating.

Power BI Desktop is required to interact with and refresh the report. The
Stage 7 API, Streamlit, and Docker validation did not validate Power BI
Desktop behavior.

## Pages

| Page | Contents |
|---|---|
| **Executive Overview** | Multi-year history, growth, seasonal patterns, headline metrics |
| **Seasonality & Planning** | Store/month planning, weekday/weekend patterns, item ranking |
| **Forecast Explorer** | Historical context and the static 90-day forecast by store/item |
| **Forecast Accuracy** | Historical test forecast, errors by store, old model comparison |

The report uses the CSV snapshots and semantic model in
[`DemandPlanning/`](DemandPlanning/) and [`data/`](data/). It is not connected
to the FastAPI prediction endpoint.
