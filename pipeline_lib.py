"""Shared definitions for the demand forecasting pipeline.

The analysis lives in `notebooks/demand_analysis.ipynb`. This module exists for
one reason: a pickled sklearn Pipeline stores its custom steps *by import path*,
so any class inside the saved model has to be importable at load time. If
`FeatureEngineer` were defined in the notebook it would pickle as
`__main__.FeatureEngineer` and neither the API nor the Lambda export could load
it.

So the transformer, metrics, date splitter, and column lists live here. Loading,
EDA, model search, and deployment export happen in the notebook.
"""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    make_scorer,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
ACTIVE_STAGE6_RUN_ID = "20261129T122534Z"
ACTIVE_STAGE6_MODEL_DIR = MODELS_DIR / "stage6" / ACTIVE_STAGE6_RUN_ID
_configured_model_dir = os.getenv("MODEL_ARTIFACT_DIR")
_default_model_dir = ACTIVE_STAGE6_MODEL_DIR
MODEL_ARTIFACT_DIR = Path(
    _configured_model_dir if _configured_model_dir is not None else _default_model_dir
).expanduser()
if not MODEL_ARTIFACT_DIR.is_absolute():
    MODEL_ARTIFACT_DIR = PROJECT_ROOT / MODEL_ARTIFACT_DIR
FIGURES_DIR = PROJECT_ROOT / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"

for _d in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, FIGURES_DIR, REPORTS_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        # The container runs as a non-root user on a filesystem it does not own,
        # so these directories cannot be created there - and do not need to be.
        # Serving only ever reads models/, which is baked into the image. The
        # notebook, which does write here, runs where the paths are writable.
        pass

DATASET_URL = (
    "https://raw.githubusercontent.com/DharitShah13/"
    "Kaggle-Store-Item-Demand-Forecasting-Challenge/master/train.csv"
)
DATASET_ACQUISITION_SOURCE = (
    "Kaggle Store Item Demand Forecasting Challenge competition data page"
)
DATASET_SOURCE_URL = "https://www.kaggle.com/c/demand-forecasting-kernels-only"
RAW_DATA_FILE = RAW_DATA_DIR / "store-item-demand-train.csv"
EXPECTED_TRAINING_DATASET_SHA256 = (
    "038f25690a65149c94f86ddd3deceda20c037a5cfd754cafdfc539a72992f2ed"
)
PROCESSED_TRAIN_FILE = PROCESSED_DATA_DIR / "train.csv"
PROCESSED_VAL_FILE = PROCESSED_DATA_DIR / "validation.csv"
PROCESSED_TEST_FILE = PROCESSED_DATA_DIR / "test.csv"

FINAL_PIPELINE_PATH = MODEL_ARTIFACT_DIR / "final_pipeline.joblib"
FEATURE_NAMES_PATH = MODEL_ARTIFACT_DIR / "feature_names.joblib"
MODEL_METADATA_PATH = MODEL_ARTIFACT_DIR / "model_metadata.json"

RANDOM_STATE = 42
TARGET = "sales"
DATE_COLUMN = "date"
N_STORES, N_ITEMS = 10, 50
COLD_START_FALLBACK = 0.0

# The data spans 2013-01-01 .. 2017-12-31. Splits are chronological; a random
# split would put next December in training and last March in test.
TRAIN_END_DATE = "2017-06-30"
VAL_START_DATE = "2017-07-01"
VAL_END_DATE = "2017-09-30"
TEST_START_DATE = "2017-10-01"
TEST_END_DATE = "2017-12-31"

_DATE_CV_FOLDS = (
    ("2016-10-03", "2016-10-04", "2017-01-01"),
    ("2017-01-01", "2017-01-02", "2017-04-01"),
    ("2017-04-01", "2017-04-02", "2017-06-30"),
)

PROVENANCE_PACKAGES = (
    "joblib",
    "lightgbm",
    "mlflow",
    "numpy",
    "pandas",
    "scikit-learn",
    "shap",
    "xgboost",
    "xgboost-cpu",
)

CALENDAR_NUMERIC = [
    "year", "day", "dayofyear", "weekofyear",
    "month_sin", "month_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
]
AGGREGATE_FEATURES = [
    "store_item_mean", "store_item_dow_mean", "item_month_mean", "store_month_mean",
]
CALENDAR_CATEGORICAL = ["month", "dayofweek"]
FLAG_FEATURES = ["is_weekend", "is_month_start", "is_month_end"]
ENTITY_FEATURES = ["store", "item"]
NUMERIC_FEATURES = ENTITY_FEATURES + CALENDAR_NUMERIC + AGGREGATE_FEATURES


def sha256_file(path):
    """Return a file's SHA-256, or None when the file is not present."""
    file_path = Path(path)
    if not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_training_dataset(
    path=RAW_DATA_FILE,
    expected_sha256=EXPECTED_TRAINING_DATASET_SHA256,
):
    """Require the local training dataset to match its verified SHA-256."""
    actual_sha256 = sha256_file(path)
    if actual_sha256 is None:
        raise FileNotFoundError(f"Required training dataset is missing: {path}")
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Training dataset SHA-256 mismatch for {path}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )
    return actual_sha256


def verify_model_artifacts(
    pipeline_path=None,
    feature_names_path=None,
    metadata_path=None,
):
    """Verify the canonical LightGBM bundle against its recorded SHA-256 hashes."""
    pipeline_file = Path(pipeline_path) if pipeline_path is not None else FINAL_PIPELINE_PATH
    feature_file = (
        Path(feature_names_path) if feature_names_path is not None else FEATURE_NAMES_PATH
    )
    metadata_file = Path(metadata_path) if metadata_path is not None else MODEL_METADATA_PATH
    required_files = (pipeline_file, feature_file, metadata_file)
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required Stage 6 model artifacts are missing: {', '.join(missing)}")

    try:
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read model metadata at {metadata_file}: {exc}") from exc
    if not isinstance(metadata, dict) or metadata.get("best_model") != "LightGBM":
        raise ValueError("The configured model metadata does not identify the Stage 6 LightGBM champion.")

    artifacts = metadata.get("provenance", {}).get("model_artifacts", {})
    expected_hashes = {
        pipeline_file: artifacts.get("pipeline", {}).get("sha256"),
        feature_file: artifacts.get("feature_names", {}).get("sha256"),
    }
    for path, expected_hash in expected_hashes.items():
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise ValueError(f"Model metadata has no valid SHA-256 for {path.name}.")
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash.lower():
            raise ValueError(
                f"SHA-256 mismatch for {path}: expected {expected_hash}, got {actual_hash}."
            )
    return metadata


def _display_path(path, root):
    if path is None:
        return None
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _git_provenance(root):
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "working_tree": "unavailable"}
    return {
        "commit": commit or None,
        "working_tree": "dirty" if status.strip() else "clean",
    }


def collect_experiment_provenance(
    dataset_path=None,
    model_path=None,
    feature_names_path=None,
    random_seeds=None,
):
    """Collect verifiable run provenance without requiring model artifacts."""
    root = PROJECT_ROOT
    dataset = Path(dataset_path) if dataset_path is not None else RAW_DATA_FILE
    lockfile = root / "uv.lock"
    artifacts = {
        "pipeline": {
            "path": _display_path(model_path, root),
            "sha256": sha256_file(model_path) if model_path is not None else None,
        },
        "feature_names": {
            "path": _display_path(feature_names_path, root),
            "sha256": (
                sha256_file(feature_names_path)
                if feature_names_path is not None
                else None
            ),
        },
    }
    artifact_hashes = [value["sha256"] for value in artifacts.values()]
    provided_artifacts = [
        value["path"] is not None for value in artifacts.values()
    ]
    if not any(provided_artifacts):
        artifact_status = "pending"
    elif all(artifact_hashes):
        artifact_status = "available"
    elif any(artifact_hashes):
        artifact_status = "partial"
    else:
        artifact_status = "unavailable"

    package_versions = {}
    for package in PROVENANCE_PACKAGES:
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = None

    folds = [
        {
            "fold": fold_number,
            "train_start": "2013-01-01",
            "train_end": train_end,
            "validation_start": validation_start,
            "validation_end": validation_end,
        }
        for fold_number, (train_end, validation_start, validation_end)
        in enumerate(_DATE_CV_FOLDS, start=1)
    ]
    return {
        "dataset": {
            "acquisition_source": DATASET_ACQUISITION_SOURCE,
            "source_url": DATASET_SOURCE_URL,
            "configured_fallback_url": DATASET_URL,
            "filename": dataset.name,
            "local_path": _display_path(dataset, root),
            "sha256": sha256_file(dataset),
        },
        "git": _git_provenance(root),
        "uv_lock_sha256": sha256_file(lockfile),
        "python_version": platform.python_version(),
        "package_versions": package_versions,
        "random_seeds": (
            random_seeds
            if random_seeds is not None
            else {"RANDOM_STATE": RANDOM_STATE}
        ),
        "cv_folds": folds,
        "model_artifacts": {
            "status": artifact_status,
            **artifacts,
        },
    }


# --------------------------------------------------------------------------
# Metric
# --------------------------------------------------------------------------

def smape(y_true, y_pred) -> float:
    """Symmetric Mean Absolute Percentage Error - the competition's metric.

        SMAPE = 100/n * sum( 2*|F - A| / (|A| + |F|) )

    Rows where actual and forecast are both zero contribute 0 rather than NaN.
    Lower is better; the range is [0, 200].
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    diff = np.where(denom == 0, 0.0,
                    2.0 * np.abs(y_pred - y_true) / np.where(denom == 0, 1.0, denom))
    return float(100.0 * np.mean(diff))


# greater_is_better=False so sklearn's "higher score wins" convention still picks
# the lowest SMAPE; scores come back negated.
SMAPE_SCORER = make_scorer(smape, greater_is_better=False)


class DateGroupedExpandingWindowSplit:
    """The project's three fixed expanding folds over complete calendar dates."""

    def split(self, X, y=None, groups=None):
        required = {DATE_COLUMN, "store", "item"}
        missing = required.difference(X.columns)
        if missing:
            raise ValueError(
                "DateGroupedExpandingWindowSplit requires columns: "
                + ", ".join(sorted(missing))
            )

        dates = pd.to_datetime(X[DATE_COLUMN], errors="coerce").dt.normalize()
        if dates.isna().any():
            raise ValueError("Cross-validation dates must all be valid.")

        expected_dates = pd.date_range("2013-01-01", "2017-06-30", freq="D")
        observed_dates = pd.DatetimeIndex(dates.unique()).sort_values()
        if not observed_dates.equals(expected_dates):
            raise ValueError(
                "Cross-validation input must cover every date from "
                "2013-01-01 through 2017-06-30."
            )

        row_counts = dates.value_counts().reindex(expected_dates, fill_value=0)
        if not row_counts.eq(N_STORES * N_ITEMS).all():
            raise ValueError("Every cross-validation date must contain exactly 500 rows.")
        panel = pd.DataFrame(
            {
                DATE_COLUMN: dates.to_numpy(),
                "store": X["store"].to_numpy(),
                "item": X["item"].to_numpy(),
            }
        )
        if panel.duplicated([DATE_COLUMN, "store", "item"]).any():
            raise ValueError("Cross-validation input contains duplicate date/store/item rows.")
        if panel[["store", "item"]].drop_duplicates().shape[0] != N_STORES * N_ITEMS:
            raise ValueError("Cross-validation input must contain all 500 store-item series.")

        for train_end, validation_start, validation_end in _DATE_CV_FOLDS:
            train_mask = dates.between("2013-01-01", train_end, inclusive="both")
            validation_mask = dates.between(
                validation_start, validation_end, inclusive="both"
            )
            expected_validation_dates = pd.date_range(
                validation_start, validation_end, freq="D"
            )
            actual_validation_dates = pd.DatetimeIndex(
                dates.loc[validation_mask].unique()
            ).sort_values()
            if (
                len(expected_validation_dates) != 90
                or not actual_validation_dates.equals(expected_validation_dates)
            ):
                raise ValueError(
                    f"Validation fold {validation_start}..{validation_end} "
                    "must contain exactly 90 complete dates."
                )
            yield np.flatnonzero(train_mask.to_numpy()), np.flatnonzero(
                validation_mask.to_numpy()
            )

    def get_n_splits(self, X=None, y=None, groups=None):
        return len(_DATE_CV_FOLDS)


def seasonal_naive_forecast(
    history: pd.DataFrame,
    forecast_rows: pd.DataFrame,
    forecast_origin,
    season_length: int,
) -> pd.Series:
    """Forecast each series from an observed seasonal value at the origin.

    For horizon ``h``, the source date is
    ``forecast_date - season_length * ceil(h / season_length)``. History after
    the forecast origin is discarded, and missing source observations use the
    deterministic cold-start value.
    """
    required_history = {DATE_COLUMN, "store", "item", TARGET}
    required_forecast = {DATE_COLUMN, "store", "item"}
    if not required_history.issubset(history.columns):
        raise ValueError("History requires date, store, item, and sales columns.")
    if not required_forecast.issubset(forecast_rows.columns):
        raise ValueError("Forecast rows require date, store, and item columns.")
    if not isinstance(season_length, (int, np.integer)) or season_length <= 0:
        raise ValueError("season_length must be a positive integer.")

    origin = pd.to_datetime(forecast_origin, errors="coerce")
    if pd.isna(origin):
        raise ValueError("forecast_origin must be a valid date.")
    origin = origin.normalize()

    history_dates = pd.to_datetime(history[DATE_COLUMN], errors="coerce").dt.normalize()
    forecast_dates = pd.to_datetime(
        forecast_rows[DATE_COLUMN], errors="coerce"
    ).dt.normalize()
    if history_dates.isna().any() or forecast_dates.isna().any():
        raise ValueError("History and forecast dates must all be valid.")

    horizons = (forecast_dates - origin).dt.days.to_numpy()
    if (horizons <= 0).any():
        raise ValueError("Forecast dates must be strictly after forecast_origin.")

    historical = history[[DATE_COLUMN, "store", "item", TARGET]].copy()
    historical[DATE_COLUMN] = history_dates.to_numpy()
    historical = historical.loc[historical[DATE_COLUMN] <= origin].copy()
    if historical[TARGET].isna().any():
        raise ValueError("Historical sales must not contain missing values.")
    if historical.duplicated([DATE_COLUMN, "store", "item"]).any():
        raise ValueError("History contains duplicate date/store/item rows.")

    if historical.empty:
        observed = pd.Series(dtype=float, index=pd.MultiIndex.from_arrays(
            [[], [], []], names=[DATE_COLUMN, "store", "item"]
        ))
    else:
        history_index = pd.MultiIndex.from_frame(
            historical[[DATE_COLUMN, "store", "item"]]
        )
        observed = pd.Series(
            pd.to_numeric(historical[TARGET], errors="raise").to_numpy(dtype=float),
            index=history_index,
        )

    seasonal_lags = season_length * np.ceil(horizons / season_length).astype(int)
    source_dates = forecast_dates - pd.to_timedelta(seasonal_lags, unit="D")
    source_index = pd.MultiIndex.from_arrays(
        [
            source_dates.to_numpy(),
            forecast_rows["store"].to_numpy(),
            forecast_rows["item"].to_numpy(),
        ],
        names=[DATE_COLUMN, "store", "item"],
    )
    predictions = observed.reindex(source_index).fillna(COLD_START_FALLBACK)
    return pd.Series(
        predictions.to_numpy(dtype=float),
        index=forecast_rows.index,
        name="forecast",
    )


def evaluate_forecast(
    y_true,
    y_pred,
    context: pd.DataFrame,
    forecast_origin,
) -> pd.DataFrame:
    """Return overall and grouped forecast metrics without mixing baselines.

    Horizon buckets are 1-7, 8-30, 31-60, 61-90, and 91-92 days. The result
    contains separate rows for overall, horizon, store, item, store-item,
    month, and weekday evaluations.
    """
    required = {DATE_COLUMN, "store", "item"}
    missing = required.difference(context.columns)
    if missing:
        raise ValueError(
            "Evaluation context requires columns: " + ", ".join(sorted(missing))
        )

    actual = np.asarray(y_true, dtype=float).reshape(-1)
    prediction = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(actual) != len(prediction) or len(actual) != len(context):
        raise ValueError("Targets, predictions, and context must have equal lengths.")
    if not np.isfinite(actual).all() or not np.isfinite(prediction).all():
        raise ValueError("Targets and predictions must all be finite.")

    dates = pd.to_datetime(context[DATE_COLUMN], errors="coerce").dt.normalize()
    origin = pd.to_datetime(forecast_origin, errors="coerce")
    if dates.isna().any() or pd.isna(origin):
        raise ValueError("Evaluation dates and forecast_origin must be valid.")
    horizons = (dates - origin.normalize()).dt.days
    if (horizons <= 0).any():
        raise ValueError("Evaluation dates must be strictly after forecast_origin.")

    frame = pd.DataFrame(
        {
            "store": context["store"].to_numpy(),
            "item": context["item"].to_numpy(),
            "month": dates.dt.month.to_numpy(),
            "weekday": dates.dt.dayofweek.to_numpy(),
            "horizon_bucket": pd.cut(
                horizons,
                bins=[0, 7, 30, 60, 90, 92],
                labels=["1-7", "8-30", "31-60", "61-90", "91-92"],
            ).to_numpy(),
            "actual": actual,
            "prediction": prediction,
        }
    )

    records = []
    segment_definitions = (
        ("overall", []),
        ("horizon", ["horizon_bucket"]),
        ("store", ["store"]),
        ("item", ["item"]),
        ("store_item", ["store", "item"]),
        ("month", ["month"]),
        ("weekday", ["weekday"]),
    )
    for segment, columns in segment_definitions:
        if columns:
            grouped = frame.groupby(
                columns, dropna=False, observed=True, sort=True
            )
            groups = grouped
        else:
            groups = [((), frame)]

        for group_key, rows in groups:
            values = group_key if isinstance(group_key, tuple) else (group_key,)
            record = {
                "segment": segment,
                "store": pd.NA,
                "item": pd.NA,
                "horizon_bucket": pd.NA,
                "month": pd.NA,
                "weekday": pd.NA,
            }
            record.update(dict(zip(columns, values, strict=True)))
            group_actual = rows["actual"].to_numpy(dtype=float)
            group_prediction = rows["prediction"].to_numpy(dtype=float)
            mean_actual = float(group_actual.mean())
            record.update(
                {
                    "n_observations": len(rows),
                    "smape": smape(group_actual, group_prediction),
                    "mae": float(mean_absolute_error(group_actual, group_prediction)),
                    "rmse": float(np.sqrt(mean_squared_error(
                        group_actual, group_prediction
                    ))),
                    "r2": (
                        float(r2_score(group_actual, group_prediction))
                        if len(rows) > 1
                        else np.nan
                    ),
                    "bias_pct": (
                        float((group_prediction.mean() - mean_actual) / mean_actual * 100)
                        if mean_actual != 0
                        else np.nan
                    ),
                }
            )
            records.append(record)

    return pd.DataFrame(
        records,
        columns=[
            "segment", "store", "item", "horizon_bucket", "month", "weekday",
            "n_observations", "smape", "mae", "rmse", "r2", "bias_pct",
        ],
    )


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

def create_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive calendar and cyclical features from the date column.

    The sin/cos pairs let the models see that December neighbours January and
    Sunday neighbours Monday. Plain integers put them at opposite ends of the
    range, which forces a tree to spend splits rediscovering the wrap-around.
    """
    df = df.copy()
    dates = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    df["year"] = dates.dt.year
    df["month"] = dates.dt.month
    df["day"] = dates.dt.day
    df["dayofweek"] = dates.dt.dayofweek
    df["dayofyear"] = dates.dt.dayofyear
    df["weekofyear"] = dates.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_month_start"] = dates.dt.is_month_start.astype(int)
    df["is_month_end"] = dates.dt.is_month_end.astype(int)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    return df


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Calendar features and strictly historical target aggregates.

    ``fit_transform`` builds each training row's target aggregates from strictly
    earlier calendar dates. ``transform`` uses only aggregate state learned by
    ``fit``; callers use it for validation, test, and future rows after the fit
    origin.

    Unseen entity combinations fall back through coarser historical aggregates.
    The first training date uses a deterministic zero fallback; future transforms
    fall back to the fitted global training mean.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "FeatureEngineer":
        for col in (DATE_COLUMN, "store", "item"):
            if col not in X.columns:
                raise ValueError(f"FeatureEngineer requires a '{col}' column.")
        if y is None:
            raise ValueError(
                "FeatureEngineer requires y (sales) during fit to learn aggregate "
                "demand statistics."
            )

        base = X[[DATE_COLUMN, "store", "item"]].copy()
        sales = np.asarray(y, dtype=float).reshape(-1)
        if len(sales) != len(base):
            raise ValueError("FeatureEngineer requires one target value per input row.")
        if not len(base):
            raise ValueError("FeatureEngineer cannot fit on an empty dataset.")
        if not np.isfinite(sales).all():
            raise ValueError("FeatureEngineer requires finite target values.")

        dates = pd.to_datetime(base[DATE_COLUMN], errors="coerce").dt.normalize()
        if dates.isna().any():
            raise ValueError("FeatureEngineer requires valid dates.")
        base["_sales"] = sales
        base["_feature_date"] = dates
        base["_month"] = dates.dt.month
        base["_dow"] = dates.dt.dayofweek

        self.global_mean_ = float(base["_sales"].mean())
        self.store_item_mean_ = (
            base.groupby(["store", "item"], dropna=False)["_sales"].mean()
            .rename("store_item_mean").reset_index()
        )
        self.store_item_dow_mean_ = (
            base.groupby(["store", "item", "_dow"], dropna=False)["_sales"].mean()
            .rename("store_item_dow_mean").reset_index()
        )
        self.item_month_mean_ = (
            base.groupby(["item", "_month"], dropna=False)["_sales"].mean()
            .rename("item_month_mean").reset_index()
        )
        self.store_month_mean_ = (
            base.groupby(["store", "_month"], dropna=False)["_sales"].mean()
            .rename("store_month_mean").reset_index()
        )

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    @staticmethod
    def _prior_group_mean(base: pd.DataFrame, group_columns: list[str]) -> np.ndarray:
        """Return each row's group mean using only strictly earlier dates."""
        if not group_columns:
            daily = (
                base.groupby("_feature_date")["_sales"]
                .agg(["sum", "count"])
                .sort_index()
            )
            prior_sum = daily["sum"].cumsum() - daily["sum"]
            prior_count = daily["count"].cumsum() - daily["count"]
            prior_mean = prior_sum.div(prior_count.where(prior_count.ne(0)))
            return base["_feature_date"].map(prior_mean).to_numpy(dtype=float)

        daily = (
            base.groupby(
                [*group_columns, "_feature_date"], dropna=False, sort=False
            )["_sales"]
            .agg(_sum="sum", _count="size")
            .reset_index()
            .sort_values("_feature_date", kind="stable")
        )
        grouped = daily.groupby(group_columns, dropna=False, sort=False)
        prior_sum = grouped["_sum"].cumsum() - daily["_sum"]
        prior_count = grouped["_count"].cumsum() - daily["_count"]
        daily["_prior_mean"] = prior_sum.div(prior_count.where(prior_count.ne(0)))

        rows = base[["_row_order", *group_columns, "_feature_date"]].merge(
            daily[[*group_columns, "_feature_date", "_prior_mean"]],
            on=[*group_columns, "_feature_date"],
            how="left",
            sort=False,
            validate="many_to_one",
        )
        return (
            rows.sort_values("_row_order", kind="stable")["_prior_mean"]
            .to_numpy(dtype=float)
        )

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        """Fit state and return causal features for the training observations."""
        if fit_params:
            unexpected = ", ".join(sorted(fit_params))
            raise TypeError(f"Unexpected fit parameters: {unexpected}")
        self.fit(X, y)

        base = X[[DATE_COLUMN, "store", "item"]].copy()
        dates = pd.to_datetime(base[DATE_COLUMN], errors="coerce").dt.normalize()
        base["_feature_date"] = dates
        base["_month"] = dates.dt.month
        base["_dow"] = dates.dt.dayofweek
        base["_sales"] = np.asarray(y, dtype=float).reshape(-1)
        base["_row_order"] = np.arange(len(base))

        global_prior = self._prior_group_mean(base, [])
        global_prior = np.where(
            np.isfinite(global_prior), global_prior, COLD_START_FALLBACK
        )
        store_item_prior = self._prior_group_mean(base, ["store", "item"])
        store_item_prior = np.where(
            np.isfinite(store_item_prior), store_item_prior, global_prior
        )
        store_item_dow_prior = self._prior_group_mean(
            base, ["store", "item", "_dow"]
        )
        store_item_dow_prior = np.where(
            np.isfinite(store_item_dow_prior), store_item_dow_prior, store_item_prior
        )
        item_month_prior = self._prior_group_mean(base, ["item", "_month"])
        item_month_prior = np.where(
            np.isfinite(item_month_prior), item_month_prior, global_prior
        )
        store_month_prior = self._prior_group_mean(base, ["store", "_month"])
        store_month_prior = np.where(
            np.isfinite(store_month_prior), store_month_prior, global_prior
        )

        df = create_calendar_features(X)
        df["store"] = pd.to_numeric(df["store"], errors="coerce")
        df["item"] = pd.to_numeric(df["item"], errors="coerce")
        df["store_item_mean"] = store_item_prior
        df["store_item_dow_mean"] = store_item_dow_prior
        df["item_month_mean"] = item_month_prior
        df["store_month_mean"] = store_month_prior
        return df

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = create_calendar_features(X)
        df["store"] = pd.to_numeric(df["store"], errors="coerce")
        df["item"] = pd.to_numeric(df["item"], errors="coerce")

        # These aggregates contain only fitted history; transform never updates
        # them from validation, test, or inference observations.
        df = df.merge(self.store_item_mean_, on=["store", "item"], how="left")
        df = df.merge(
            self.store_item_dow_mean_.rename(columns={"_dow": "dayofweek"}),
            on=["store", "item", "dayofweek"], how="left",
        )
        df = df.merge(
            self.item_month_mean_.rename(columns={"_month": "month"}),
            on=["item", "month"], how="left",
        )
        df = df.merge(
            self.store_month_mean_.rename(columns={"_month": "month"}),
            on=["store", "month"], how="left",
        )

        df["store_item_mean"] = df["store_item_mean"].fillna(self.global_mean_)
        df["store_item_dow_mean"] = df["store_item_dow_mean"].fillna(df["store_item_mean"])
        df["item_month_mean"] = df["item_month_mean"].fillna(self.global_mean_)
        df["store_month_mean"] = df["store_month_mean"].fillna(self.global_mean_)

        df.index = X.index
        return df

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is None:
            input_features = self.feature_names_in_
        # Must match the order transform() appends them in.
        engineered = [
            "year", "month", "day", "dayofweek", "dayofyear", "weekofyear",
            "is_weekend", "is_month_start", "is_month_end",
            "month_sin", "month_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
            "store_item_mean", "store_item_dow_mean",
            "item_month_mean", "store_month_mean",
        ]
        new = [f for f in engineered if f not in list(input_features)]
        return np.concatenate(
            [np.asarray(input_features, dtype=object), np.asarray(new, dtype=object)]
        )
