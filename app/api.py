"""
FastAPI REST API — Real-time demand forecasting endpoints.

Provides:
- GET /health: Health check and model status
- GET /metrics: Basic API usage and performance metrics
- POST /predict: Single (date, store, item) forecast
- POST /predict/batch: CSV upload for bulk forecasts
"""

import datetime
import io
import logging
import os
import time

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import TypeAdapter, ValidationError

from app.schemas import (
    BatchForecastResponse,
    ForecastInput,
    ForecastResponse,
    HealthResponse,
)
from pipeline_lib import (
    FEATURE_NAMES_PATH,
    FINAL_PIPELINE_PATH,
    MODEL_METADATA_PATH,
    verify_model_artifacts,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)

logger = get_logger("api")

def _positive_env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


MAX_BATCH_ROWS = _positive_env_int("API_MAX_BATCH_ROWS", 50_000)
MAX_UPLOAD_BYTES = _positive_env_int("API_MAX_UPLOAD_BYTES", 10 * 1024 * 1024)
FORECAST_INPUTS_ADAPTER = TypeAdapter(list[ForecastInput])


def parse_cors_allowed_origins(value: str | None = None) -> list[str]:
    """Parse the explicit comma-separated CORS origin allowlist."""
    configured = os.getenv("CORS_ALLOWED_ORIGINS", "") if value is None else value
    origins = [origin.strip() for origin in configured.split(",") if origin.strip()]
    if "*" in origins:
        raise ValueError("CORS_ALLOWED_ORIGINS must not contain a wildcard origin.")
    return origins


def configure_cors(application: FastAPI, value: str | None = None) -> None:
    """Apply the configured explicit-origin CORS policy to an application."""
    application.add_middleware(
        CORSMiddleware,
        allow_origins=parse_cors_allowed_origins(value),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


# =============================================================================
# App Initialization & State
# =============================================================================

app = FastAPI(
    title="Retail Demand Forecasting and Analytics Platform API",
    description="Forecasting API maintained by Raj Namdev.",
    contact={"name": "Raj Namdev"},
    version="1.0.0",
)

configure_cors(app)

# Global state
START_TIME = time.time()
metrics = {
    "total_predictions": 0,
    "batch_requests": 0,
    "errors": 0,
    "avg_latency_ms": 0.0,
    "predict_requests": 0,  # request count backing the latency average
}

# Lazy loading of model to avoid startup crashes if model isn't built yet.
# The loaded bundle is keyed by the artifact file signatures, so replacing
# verified artifacts after API startup invalidates the cache automatically.
MODEL_PIPELINE = None
FEATURE_NAMES = None
MODEL_METADATA = {}
_LOADED_MODEL_SIGNATURE = None


def _model_artifact_signature():
    paths = (FINAL_PIPELINE_PATH, FEATURE_NAMES_PATH, MODEL_METADATA_PATH)
    return tuple(
        (path.stat().st_mtime_ns, path.stat().st_size) if path.is_file() else None
        for path in paths
    )


def load_model():
    """Load the trained pipeline, feature names, and metadata."""
    global MODEL_PIPELINE, FEATURE_NAMES, MODEL_METADATA, _LOADED_MODEL_SIGNATURE

    try:
        signature = _model_artifact_signature()
        if MODEL_PIPELINE is not None and signature == _LOADED_MODEL_SIGNATURE:
            return MODEL_PIPELINE, FEATURE_NAMES

        metadata = verify_model_artifacts()
        feature_names = joblib.load(FEATURE_NAMES_PATH)
        if not isinstance(feature_names, (list, tuple, np.ndarray)):
            raise ValueError("The Stage 6 feature-name artifact must contain a sequence.")
        pipeline = joblib.load(FINAL_PIPELINE_PATH)
        regressor = getattr(pipeline, "named_steps", {}).get("regressor")
        if (
            regressor is None
            or not type(regressor).__module__.startswith("lightgbm")
            or not hasattr(regressor, "booster_")
        ):
            raise ValueError("The verified Stage 6 artifact is not a fitted LightGBM pipeline.")

        MODEL_PIPELINE = pipeline
        FEATURE_NAMES = feature_names
        MODEL_METADATA = metadata
        _LOADED_MODEL_SIGNATURE = signature
        logger.info(
            "Loaded verified model: model=%s, test SMAPE=%s",
            metadata.get("best_model"),
            metadata.get("test_smape"),
        )
        logger.info("Successfully loaded model from %s", FINAL_PIPELINE_PATH)
        return MODEL_PIPELINE, FEATURE_NAMES

    except (OSError, ValueError, TypeError, AttributeError, EOFError) as e:
        logger.error("Failed to load verified Stage 6 model: %s", e)
        MODEL_PIPELINE = None
        FEATURE_NAMES = None
        MODEL_METADATA = {}
        _LOADED_MODEL_SIGNATURE = None
        return None, None


# =============================================================================
# Middleware
# =============================================================================

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all requests and update latency metrics."""
    start_time = time.time()

    try:
        response = await call_next(request)
        process_time = (time.time() - start_time) * 1000

        # Update rolling average latency — averaged over REQUESTS, not
        # prediction rows (a 1000-row batch is still one latency sample)
        if request.url.path.startswith("/predict"):
            n = metrics["predict_requests"]
            metrics["avg_latency_ms"] = (metrics["avg_latency_ms"] * n + process_time) / (n + 1)
            metrics["predict_requests"] = n + 1

        logger.info(
            f"{request.method} {request.url.path} - "
            f"Status: {response.status_code} - "
            f"Latency: {process_time:.2f}ms"
        )
        return response

    except Exception as e:
        metrics["errors"] += 1
        logger.error(f"Unhandled exception during {request.method} {request.url.path}: {str(e)}")
        raise


# =============================================================================
# Helper Functions
# =============================================================================

def determine_demand_level(predicted: float, store: int, item: int, pipeline) -> str:
    """
    Compare the forecast to this store-item's historical average
    (learned by the pipeline's FeatureEngineer during training).
    """
    try:
        fe = pipeline.named_steps["features"]
        lookup = fe.store_item_mean_
        row = lookup[(lookup["store"] == store) & (lookup["item"] == item)]
        baseline = float(row["store_item_mean"].iloc[0]) if len(row) else fe.global_mean_
    except Exception:
        return "Unknown"

    if baseline <= 0:
        return "Unknown"
    ratio = predicted / baseline
    if ratio < 0.8:
        return "Low"
    elif ratio > 1.2:
        return "High"
    return "Normal"


def process_prediction(df: pd.DataFrame, pipeline) -> list:
    """Run forecasts and return formatted results."""
    # The pipeline is fully self-contained: calendar features, learned
    # aggregates, and encoding all happen inside predict. Raw
    # (date, store, item) records go straight in.
    predictions = np.clip(pipeline.predict(df), 0, None)  # demand can't be negative

    results = []
    for (_, row), pred in zip(df.iterrows(), predictions, strict=False):
        results.append(ForecastResponse(
            predicted_sales=round(float(pred), 2),
            demand_level=determine_demand_level(
                float(pred), int(row["store"]), int(row["item"]), pipeline,
            ),
        ))

    return results


def parse_batch_csv(contents: bytes) -> pd.DataFrame:
    """Parse and validate a CSV using the same Pydantic schema as single input."""
    if not contents.strip():
        raise HTTPException(status_code=400, detail="CSV upload is empty.")

    try:
        df = pd.read_csv(io.BytesIO(contents))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Malformed CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV contains no forecast rows.")
    if len(df) > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"CSV exceeds the maximum of {MAX_BATCH_ROWS} rows.",
        )

    required = ["date", "store", "item"]
    missing = set(required) - set(df.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"CSV is missing required columns: {sorted(missing)}",
        )

    try:
        validated = FORECAST_INPUTS_ADAPTER.validate_python(
            df[required].to_dict(orient="records")
        )
    except ValidationError as exc:
        errors = [
            {"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
            for error in exc.errors(include_url=False)[:10]
        ]
        raise HTTPException(
            status_code=422,
            detail={
                "message": "CSV contains invalid forecast rows.",
                "errors": errors,
            },
        ) from exc

    return pd.DataFrame([row.model_dump() for row in validated])


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/", include_in_schema=False)
def root():
    """Redirect root to Swagger documentation."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
def health_check():
    """API health check endpoint."""
    pipeline, _ = load_model()

    status = "healthy" if pipeline is not None else "degraded (model not loaded)"
    uptime = time.time() - START_TIME

    model_version = "unknown"
    if FINAL_PIPELINE_PATH.exists():
        mtime = FINAL_PIPELINE_PATH.stat().st_mtime
        model_version = datetime.datetime.fromtimestamp(mtime).isoformat()

    return HealthResponse(
        status=status,
        model_version=model_version,
        uptime_seconds=uptime,
        timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
    )


@app.get("/ready")
def readiness_check():
    """Report ready only when the forecasting model can be loaded."""
    pipeline, _ = load_model()
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model is not loaded or available.")
    return {"status": "ready"}


@app.get("/metrics")
def get_metrics():
    """Return basic API metrics."""
    return metrics


@app.post("/predict", response_model=ForecastResponse)
def predict_demand(forecast_request: ForecastInput):
    """Forecast demand for a single (date, store, item)."""
    pipeline, _ = load_model()

    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model is not loaded or available.")

    try:
        df = pd.DataFrame([forecast_request.model_dump()])
        result = process_prediction(df, pipeline)[0]
        metrics["total_predictions"] += 1
        return result

    except Exception as e:
        metrics["errors"] += 1
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error during prediction: {str(e)}") from e


@app.post("/predict/batch", response_model=BatchForecastResponse)
def predict_batch(file: UploadFile = File(...)):
    """Forecast demand for a batch of (date, store, item) rows via CSV."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    try:
        contents = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"CSV exceeds the maximum file size of {MAX_UPLOAD_BYTES} bytes.",
            )
        df = parse_batch_csv(contents)

        pipeline, _ = load_model()
        if pipeline is None:
            raise HTTPException(status_code=503, detail="Model is not loaded or available.")
        results = process_prediction(df, pipeline)
        metrics["batch_requests"] += 1
        metrics["total_predictions"] += len(results)

        return BatchForecastResponse(
            predictions=results,
            total_processed=len(results),
        )

    except HTTPException:
        raise
    except Exception as e:
        metrics["errors"] += 1
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing batch: {str(e)}") from e
