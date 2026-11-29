import json

import pytest
from xgboost import XGBRegressor

from aws import export_for_lambda
from aws.export_for_lambda import validate_xgboost_export


def test_lambda_export_accepts_xgboost_with_matching_metadata():
    validate_xgboost_export(XGBRegressor(), {"best_model": "XGBoost"})


def test_lambda_export_rejects_metadata_for_another_model_family():
    with pytest.raises(ValueError, match="requires metadata best_model='XGBoost'"):
        validate_xgboost_export(XGBRegressor(), {"best_model": "LightGBM"})


def test_lambda_export_rejects_unsupported_regressor():
    with pytest.raises(TypeError, match="supports xgboost.XGBRegressor only"):
        validate_xgboost_export(object(), {"best_model": "XGBoost"})


def test_lambda_export_rejects_missing_or_invalid_metadata():
    with pytest.raises(ValueError, match="metadata must be a JSON object"):
        validate_xgboost_export(XGBRegressor(), None)
    with pytest.raises(ValueError, match="requires metadata best_model='XGBoost'"):
        validate_xgboost_export(XGBRegressor(), {})


def test_lambda_export_rejects_unsupported_regressor_before_get_booster(
    tmp_path, monkeypatch
):
    class UnsupportedRegressor:
        def get_booster(self):
            pytest.fail("XGBoost-specific export method was called")

    class Pipeline:
        named_steps = {
            "features": object(),
            "preprocessor": object(),
            "regressor": UnsupportedRegressor(),
        }

    metadata_path = tmp_path / "model_metadata.json"
    metadata_path.write_text(json.dumps({"best_model": "XGBoost"}), encoding="utf-8")
    build_dir = tmp_path / "build"
    monkeypatch.setattr(export_for_lambda, "MODEL_METADATA_PATH", metadata_path)
    monkeypatch.setattr(export_for_lambda, "FINAL_PIPELINE_PATH", tmp_path / "pipeline.joblib")
    monkeypatch.setattr(export_for_lambda, "BUILD_DIR", build_dir)
    monkeypatch.setattr(export_for_lambda.joblib, "load", lambda _: Pipeline())

    with pytest.raises(TypeError, match="supports xgboost.XGBRegressor only"):
        export_for_lambda.main()
    assert not build_dir.exists()
