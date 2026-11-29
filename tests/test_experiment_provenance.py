import hashlib

import pipeline_lib


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_provenance_hashes_local_inputs_and_artifacts(tmp_path, monkeypatch):
    dataset = _write(tmp_path / "data" / "train.csv", b"local dataset")
    _write(tmp_path / "uv.lock", b"locked environment")
    model = _write(tmp_path / "models" / "pipeline.joblib", b"model bytes")
    feature_names = _write(tmp_path / "models" / "feature_names.joblib", b"feature bytes")
    monkeypatch.setattr(pipeline_lib, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        pipeline_lib,
        "_git_provenance",
        lambda root: {"commit": "abc123", "working_tree": "dirty"},
    )

    provenance = pipeline_lib.collect_experiment_provenance(
        dataset_path=dataset,
        model_path=model,
        feature_names_path=feature_names,
        random_seeds={"RANDOM_STATE": 17},
    )

    assert provenance["dataset"]["acquisition_source"] == (
        pipeline_lib.DATASET_ACQUISITION_SOURCE
    )
    assert provenance["dataset"]["source_url"] == pipeline_lib.DATASET_SOURCE_URL
    assert provenance["dataset"]["configured_fallback_url"] == pipeline_lib.DATASET_URL
    assert provenance["dataset"]["filename"] == "train.csv"
    assert provenance["dataset"]["sha256"] == hashlib.sha256(b"local dataset").hexdigest()
    assert provenance["dataset"]["local_path"] == "data/train.csv"
    assert provenance["uv_lock_sha256"] == hashlib.sha256(b"locked environment").hexdigest()
    assert provenance["git"] == {"commit": "abc123", "working_tree": "dirty"}
    assert provenance["random_seeds"] == {"RANDOM_STATE": 17}
    assert provenance["model_artifacts"]["status"] == "available"
    assert provenance["model_artifacts"]["pipeline"]["sha256"] == hashlib.sha256(
        b"model bytes"
    ).hexdigest()
    assert provenance["model_artifacts"]["feature_names"]["sha256"] == hashlib.sha256(
        b"feature bytes"
    ).hexdigest()
    assert [
        (fold["train_end"], fold["validation_start"], fold["validation_end"])
        for fold in provenance["cv_folds"]
    ] == [
        ("2016-10-03", "2016-10-04", "2017-01-01"),
        ("2017-01-01", "2017-01-02", "2017-04-01"),
        ("2017-04-01", "2017-04-02", "2017-06-30"),
    ]


def test_provenance_marks_missing_dataset_and_artifacts_unavailable(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(pipeline_lib, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        pipeline_lib,
        "_git_provenance",
        lambda root: {"commit": None, "working_tree": "unavailable"},
    )

    provenance = pipeline_lib.collect_experiment_provenance(
        dataset_path=tmp_path / "missing.csv",
        model_path=tmp_path / "missing-model.joblib",
        feature_names_path=tmp_path / "missing-features.joblib",
    )

    assert provenance["dataset"]["sha256"] is None
    assert provenance["uv_lock_sha256"] is None
    assert provenance["git"]["commit"] is None
    assert provenance["model_artifacts"]["status"] == "unavailable"
    assert provenance["model_artifacts"]["pipeline"]["sha256"] is None
    assert provenance["model_artifacts"]["feature_names"]["sha256"] is None


def test_provenance_marks_artifacts_pending_before_paths_are_provided(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(pipeline_lib, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        pipeline_lib,
        "_git_provenance",
        lambda root: {"commit": None, "working_tree": "unavailable"},
    )

    provenance = pipeline_lib.collect_experiment_provenance(
        dataset_path=tmp_path / "missing.csv"
    )

    assert provenance["model_artifacts"]["status"] == "pending"
    assert provenance["model_artifacts"]["pipeline"]["path"] is None
