from io import BytesIO

import pytest
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.testclient import TestClient

import app.api as api_module
from app.api import (
    _positive_env_int,
    app,
    parse_batch_csv,
    parse_cors_allowed_origins,
)
from app.schemas import ForecastResponse

client = TestClient(app)


@pytest.fixture
def valid_payload():
    return {
        "date": "2018-01-15",
        "store": 1,
        "item": 1,
    }


def test_health_check():
    """Test the /health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert "status" in data
    assert "model_version" in data
    assert "uptime_seconds" in data
    assert "timestamp" in data


def test_readiness_check_requires_loaded_model(monkeypatch):
    monkeypatch.setattr("app.api.load_model", lambda: (None, None))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "degraded (model not loaded)"

    response = client.get("/ready")
    assert response.status_code == 503

    monkeypatch.setattr("app.api.load_model", lambda: (object(), None))
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_predict_endpoint_validation_error():
    """Missing fields must return 422 Unprocessable Entity."""
    response = client.post("/predict", json={"date": "2018-01-15"})
    assert response.status_code == 422


def test_predict_endpoint_rejects_out_of_range_entities(valid_payload):
    """Store 99 / item 0 don't exist — pydantic must reject them."""
    bad_store = dict(valid_payload, store=99)
    assert client.post("/predict", json=bad_store).status_code == 422

    bad_item = dict(valid_payload, item=0)
    assert client.post("/predict", json=bad_item).status_code == 422


def test_predict_endpoint_rejects_bad_date(valid_payload):
    """Malformed dates must be rejected before reaching the model."""
    bad_date = dict(valid_payload, date="15/01/2018")
    assert client.post("/predict", json=bad_date).status_code == 422


def test_predict_endpoint_rejects_non_integer_ids(valid_payload):
    bad_store = dict(valid_payload, store="1")
    assert client.post("/predict", json=bad_store).status_code == 422


def test_single_and_batch_inputs_reject_noncanonical_dates(valid_payload):
    bad_date = "20180115"
    assert client.post("/predict", json=dict(valid_payload, date=bad_date)).status_code == 422
    assert _upload_csv(f"date,store,item\n{bad_date},1,1\n".encode()).status_code == 422


def test_predict_endpoint_no_model(valid_payload, monkeypatch):
    """The predict endpoint must 503 cleanly when the model isn't loaded."""
    monkeypatch.setattr("app.api.load_model", lambda: (None, None))

    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 503
    assert "Model is not loaded" in response.json()["detail"]


def _upload_csv(contents: bytes):
    return client.post(
        "/predict/batch",
        files={"file": ("forecast.csv", contents, "text/csv")},
    )


def _mock_batch_prediction(monkeypatch):
    monkeypatch.setattr(api_module, "load_model", lambda: (object(), None))
    monkeypatch.setattr(
        api_module,
        "process_prediction",
        lambda df, pipeline: [
            ForecastResponse(predicted_sales=2.0, demand_level="Normal") for _ in range(len(df))
        ],
    )


class _RecordingBytesIO(BytesIO):
    def __init__(self, contents: bytes):
        super().__init__(contents)
        self.requested_read_sizes = []

    def read(self, size=-1):
        self.requested_read_sizes.append(size)
        return super().read(size)


def test_batch_rejects_empty_and_malformed_csv():
    assert _upload_csv(b"").status_code == 400
    assert _upload_csv(b'date,store,item\n"2018-01-15,1,1\n').status_code == 400


@pytest.mark.parametrize(
    "csv",
    [
        b"date,store,item\n20180115,1,1\n",
        b"date,store,item\n2018-01-15,11,1\n",
        b"date,store,item\n2018-01-15,1,51\n",
        b"date,store,item\n2018-01-15,1.5,1\n",
    ],
)
def test_batch_rejects_invalid_forecast_rows(csv, monkeypatch):
    monkeypatch.setattr(api_module, "load_model", lambda: pytest.fail("invalid rows reached model loading"))
    monkeypatch.setattr(
        api_module,
        "process_prediction",
        lambda *_: pytest.fail("invalid rows reached prediction"),
    )
    response = _upload_csv(csv)
    assert response.status_code == 422
    assert response.json()["detail"]["message"] == "CSV contains invalid forecast rows."


def test_batch_rejects_missing_columns():
    response = _upload_csv(b"date,store\n2018-01-15,1\n")
    assert response.status_code == 400
    assert "missing required columns" in response.json()["detail"]


def test_batch_enforces_configured_file_size(monkeypatch):
    monkeypatch.setattr("app.api.MAX_UPLOAD_BYTES", 8)
    response = _upload_csv(b"date,store,item\n")
    assert response.status_code == 413


def test_batch_enforces_configured_row_limit(monkeypatch):
    monkeypatch.setattr("app.api.MAX_BATCH_ROWS", 1)
    response = _upload_csv(
        b"date,store,item\n2018-01-15,1,1\n2018-01-16,1,1\n"
    )
    assert response.status_code == 413


def test_batch_accepts_exact_row_limit_and_rejects_limit_plus_one():
    row = b"2018-01-15,1,1\n"
    header = b"date,store,item\n"
    exact_limit = header + row * api_module.MAX_BATCH_ROWS
    assert len(parse_batch_csv(exact_limit)) == api_module.MAX_BATCH_ROWS

    over_limit = header + row * (api_module.MAX_BATCH_ROWS + 1)
    with pytest.raises(HTTPException) as exc_info:
        parse_batch_csv(over_limit)
    assert exc_info.value.status_code == 413


def test_batch_accepts_valid_rows_and_uses_validated_input(monkeypatch):
    captured = {}
    monkeypatch.setattr(api_module, "load_model", lambda: (object(), None))

    def fake_process_prediction(df, pipeline):
        captured["df"] = df
        return [ForecastResponse(predicted_sales=2.0, demand_level="Normal")]

    monkeypatch.setattr(api_module, "process_prediction", fake_process_prediction)
    response = _upload_csv(b"date,store,item\n2018-01-15,1,1\n")

    assert response.status_code == 200
    assert captured["df"].to_dict(orient="records") == [
        {"date": "2018-01-15", "store": 1, "item": 1}
    ]


def test_batch_accepts_46000_row_forecast(monkeypatch):
    contents = b"date,store,item\n" + b"2018-01-15,1,1\n" * 46_000
    assert len(contents) <= api_module.MAX_UPLOAD_BYTES
    _mock_batch_prediction(monkeypatch)
    result = api_module.predict_batch(
        UploadFile(filename="forecast.csv", file=BytesIO(contents))
    )
    assert result.total_processed == 46_000


def test_batch_upload_byte_limit_exact_and_limit_plus_one(monkeypatch):
    _mock_batch_prediction(monkeypatch)
    prefix = b"date,store,item,padding\n2018-01-15,1,1,"
    contents = prefix + b"x" * (api_module.MAX_UPLOAD_BYTES - len(prefix) - 1) + b"\n"
    assert len(contents) == api_module.MAX_UPLOAD_BYTES

    exact_file = _RecordingBytesIO(contents)
    exact_result = api_module.predict_batch(
        UploadFile(filename="forecast.csv", file=exact_file)
    )
    assert exact_result.total_processed == 1
    assert exact_file.requested_read_sizes == [api_module.MAX_UPLOAD_BYTES + 1]

    over_limit_file = _RecordingBytesIO(contents + b"x")
    with pytest.raises(HTTPException) as exc_info:
        api_module.predict_batch(
            UploadFile(filename="forecast.csv", file=over_limit_file)
        )
    assert exc_info.value.status_code == 413
    assert over_limit_file.requested_read_sizes == [api_module.MAX_UPLOAD_BYTES + 1]


def test_cors_allowlist_is_empty_by_default_and_parsed_explicitly(monkeypatch):
    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
    assert parse_cors_allowed_origins() == []
    assert parse_cors_allowed_origins(" https://one.example, ,https://two.example ") == [
        "https://one.example",
        "https://two.example",
    ]
    with pytest.raises(ValueError, match="must not contain a wildcard origin"):
        parse_cors_allowed_origins("*")


def _cors_test_client(origins: str | None):
    test_app = FastAPI()
    api_module.configure_cors(test_app, origins)

    @test_app.get("/probe")
    def probe():
        return {"ok": True}

    return TestClient(test_app)


def test_cors_middleware_allows_configured_origin_and_denies_others():
    test_client = _cors_test_client("https://allowed.example")
    allowed = test_client.get("/probe", headers={"Origin": "https://allowed.example"})
    denied = test_client.get("/probe", headers={"Origin": "https://denied.example"})

    assert allowed.headers["access-control-allow-origin"] == "https://allowed.example"
    assert "access-control-allow-origin" not in denied.headers


def test_cors_middleware_with_empty_allowlist_denies_cross_origin():
    test_client = _cors_test_client("")
    response = test_client.get("/probe", headers={"Origin": "https://unlisted.example"})
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_api_limits_have_defaults_and_accept_environment_overrides(monkeypatch):
    monkeypatch.delenv("TEST_API_LIMIT", raising=False)
    assert _positive_env_int("TEST_API_LIMIT", 50_000) == 50_000
    monkeypatch.setenv("TEST_API_LIMIT", "46000")
    assert _positive_env_int("TEST_API_LIMIT", 50_000) == 46_000


def test_api_limit_configuration_rejects_non_positive_values(monkeypatch):
    monkeypatch.setenv("TEST_API_LIMIT", "0")
    with pytest.raises(ValueError, match="TEST_API_LIMIT must be a positive integer"):
        _positive_env_int("TEST_API_LIMIT", 50_000)
