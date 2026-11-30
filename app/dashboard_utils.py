"""Validated input helpers shared by the Streamlit dashboard."""

import io
import os

import pandas as pd
import requests
from pydantic import TypeAdapter, ValidationError

try:
    from .schemas import ForecastInput
except ImportError:
    from schemas import ForecastInput

_FORECAST_INPUTS_ADAPTER = TypeAdapter(list[ForecastInput])
_REQUIRED_COLUMNS = ["date", "store", "item"]


class DashboardInputError(ValueError):
    """A user-correctable error in an uploaded forecast file."""


def _positive_env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return parsed


def validate_batch_csv(contents: bytes) -> pd.DataFrame:
    """Parse CSV bytes and validate rows using the API's request schema."""
    max_upload_bytes = _positive_env_int("API_MAX_UPLOAD_BYTES", 10 * 1024 * 1024)
    max_batch_rows = _positive_env_int("API_MAX_BATCH_ROWS", 50_000)

    if len(contents) > max_upload_bytes:
        limit = (
            f"{max_upload_bytes // (1024 * 1024)} MiB"
            if max_upload_bytes % (1024 * 1024) == 0
            else f"{max_upload_bytes:,} bytes"
        )
        raise DashboardInputError(
            f"File exceeds the {limit} upload limit."
        )
    if not contents.strip():
        raise DashboardInputError("The uploaded CSV is empty.")

    try:
        dataframe = pd.read_csv(io.BytesIO(contents))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DashboardInputError(
            "Could not read this CSV. Check that it is UTF-8 encoded and well-formed."
        ) from exc

    if dataframe.empty:
        raise DashboardInputError("The CSV contains no forecast rows.")
    if len(dataframe) > max_batch_rows:
        raise DashboardInputError(
            f"The CSV contains more than the {max_batch_rows:,}-row limit."
        )

    missing_columns = sorted(set(_REQUIRED_COLUMNS) - set(dataframe.columns))
    if missing_columns:
        raise DashboardInputError(
            f"Missing required columns: {', '.join(missing_columns)}."
        )

    try:
        validated_rows = _FORECAST_INPUTS_ADAPTER.validate_python(
            dataframe[_REQUIRED_COLUMNS].to_dict(orient="records")
        )
    except ValidationError as exc:
        first_error = exc.errors(include_url=False)[0]
        row_number = first_error["loc"][0] + 2
        field = first_error["loc"][1]
        message = first_error["msg"]
        raise DashboardInputError(
            f"Invalid value in row {row_number}, column '{field}': {message}"
        ) from exc

    for column in _REQUIRED_COLUMNS:
        dataframe[column] = [getattr(row, column) for row in validated_rows]
    return dataframe


def forecast_csv_bytes(dataframe: pd.DataFrame) -> bytes:
    """Serialize forecast results for the Streamlit download control."""
    return dataframe.to_csv(index=False).encode("utf-8")


def check_api_status(api_url: str) -> tuple[bool, str]:
    """Distinguish an unreachable API from a reachable API without a ready model."""
    try:
        health = requests.get(f"{api_url}/health", timeout=2)
    except requests.RequestException:
        return False, "API unreachable"
    if not health.ok:
        return False, f"API returned status {health.status_code}"

    try:
        readiness = requests.get(f"{api_url}/ready", timeout=2)
    except requests.RequestException:
        return False, "API reachable; readiness check failed"
    if readiness.ok:
        return True, "API ready"
    if readiness.status_code == 503:
        return False, "API reachable; model not ready"
    return False, f"API returned status {readiness.status_code}"
