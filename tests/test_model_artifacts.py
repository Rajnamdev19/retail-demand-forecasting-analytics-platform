import numpy as np
from fastapi.testclient import TestClient

import app.api as api_module
from app.api import app
from pipeline_lib import (
    FEATURE_NAMES_PATH,
    FINAL_PIPELINE_PATH,
    RAW_DATA_FILE,
    verify_model_artifacts,
    verify_training_dataset,
)

client = TestClient(app)


def test_distributed_training_dataset_matches_recorded_hash():
    assert verify_training_dataset() is not None
    assert RAW_DATA_FILE.is_file()


def test_distributed_stage6_bundle_is_verified_and_serves_forecasts():
    metadata = verify_model_artifacts()
    assert metadata["best_model"] == "LightGBM"
    assert FINAL_PIPELINE_PATH.is_file()
    assert FEATURE_NAMES_PATH.is_file()

    pipeline, feature_names = api_module.load_model()
    assert pipeline is not None
    assert len(feature_names) > 0

    ready = client.get("/ready")
    assert ready.status_code == 200
    response = client.post(
        "/predict",
        json={"date": "2018-01-15", "store": 1, "item": 1},
    )
    assert response.status_code == 200
    assert np.isfinite(response.json()["predicted_sales"])
    assert response.json()["predicted_sales"] >= 0

    batch = client.post(
        "/predict/batch",
        files={
            "file": (
                "forecast.csv",
                b"date,store,item\n2018-01-15,1,1\n2018-01-16,1,1\n",
                "text/csv",
            )
        },
    )
    assert batch.status_code == 200
    assert batch.json()["total_processed"] == 2
    assert len(batch.json()["predictions"]) == 2
