from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_source_ci_runs_without_model_release():
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )

    assert "gh release download" not in workflow
    assert "models-v1" not in workflow
    assert "run: uv sync --frozen" in workflow
    assert "pytest --cov=." in workflow
    assert "ruff check" in workflow
    assert "lfs: true" in workflow
    assert (
        "if: github.event_name == 'workflow_dispatch' "
        "&& inputs.run_model_quality_gate"
    ) in workflow


def test_docker_publication_remains_manual_and_smoke_test_gated():
    workflow = (ROOT / ".github" / "workflows" / "docker-publish.yml").read_text(
        encoding="utf-8"
    )

    assert "gh release download" not in workflow
    assert "models-v1" not in workflow
    assert "lfs: true" in workflow
    assert "workflow_dispatch:" in workflow
    smoke_step = workflow.index("- name: Smoke test the running container")
    push_step = workflow.index("- name: Push")
    assert smoke_step < push_step


def test_model_quality_gate_targets_the_stage6_champion():
    script = (ROOT / "scripts" / "check_model_quality.py").read_text(
        encoding="utf-8"
    )

    assert '"stage6"' in script
    assert '"20261129T122534Z"' in script
    assert ' / "models" / "model_metadata.json"' not in script
