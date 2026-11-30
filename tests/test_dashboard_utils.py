from io import BytesIO
from types import SimpleNamespace

import pandas as pd
import pytest

from app.dashboard_utils import (
    DashboardInputError,
    check_api_status,
    forecast_csv_bytes,
    validate_batch_csv,
)


def test_validate_batch_csv_returns_canonical_forecast_rows():
    result = validate_batch_csv(
        b"date,store,item,note\n2018-01-15,1,1,sample\n"
    )

    assert result.to_dict(orient="records") == [
        {"date": "2018-01-15", "store": 1, "item": 1, "note": "sample"}
    ]


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (b"", "empty"),
        (b"date,store\n2018-01-15,1\n", "Missing required columns: item."),
        (
            b"date,store,item\n20180115,1,1\n",
            "Invalid value in row 2, column 'date'",
        ),
        (
            b"date,store,item\n2018-01-15,11,1\n",
            "Invalid value in row 2, column 'store'",
        ),
    ],
)
def test_validate_batch_csv_reports_user_correctable_errors(contents, message):
    with pytest.raises(DashboardInputError, match=message):
        validate_batch_csv(contents)


def test_validate_batch_csv_enforces_api_upload_size_limit(monkeypatch):
    monkeypatch.setenv("API_MAX_UPLOAD_BYTES", "8")

    with pytest.raises(DashboardInputError, match="8 bytes upload limit"):
        validate_batch_csv(b"date,store,item\n")


def test_validate_batch_csv_enforces_api_row_limit(monkeypatch):
    monkeypatch.setenv("API_MAX_BATCH_ROWS", "1")
    contents = b"date,store,item\n2018-01-15,1,1\n2018-01-16,1,1\n"

    with pytest.raises(DashboardInputError, match="1-row limit"):
        validate_batch_csv(contents)


def test_forecast_csv_bytes_preserves_forecast_columns_and_values():
    dataframe = pd.DataFrame(
        {
            "date": ["2018-01-15"],
            "store": [1],
            "item": [1],
            "predicted_sales": [11.75],
        }
    )

    exported = pd.read_csv(BytesIO(forecast_csv_bytes(dataframe)))

    assert exported.to_dict(orient="records") == [
        {"date": "2018-01-15", "store": 1, "item": 1, "predicted_sales": 11.75}
    ]


def test_check_api_status_distinguishes_unready_model_from_unreachable_api(monkeypatch):
    responses = iter(
        [
            SimpleNamespace(ok=True, status_code=200),
            SimpleNamespace(ok=False, status_code=503),
        ]
    )
    monkeypatch.setattr(
        "app.dashboard_utils.requests.get",
        lambda *_args, **_kwargs: next(responses),
    )

    assert check_api_status("http://api.example") == (False, "API reachable; model not ready")


def test_check_api_status_reports_an_unreachable_api(monkeypatch):
    import requests

    def fail_request(*_args, **_kwargs):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr("app.dashboard_utils.requests.get", fail_request)

    assert check_api_status("http://api.example") == (False, "API unreachable")
