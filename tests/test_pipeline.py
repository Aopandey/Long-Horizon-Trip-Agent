"""The one-command pipeline: validate, check the model, run with retries, score, report."""

import pytest

from trip_agent.agent.llm.scripted import ReferenceClient
from trip_agent.env.example import example_catalog, example_scenarios
from trip_agent.env.loader import write_dataset
from trip_agent.runner.experiment import (
    ExperimentConfig,
    LLMConfig,
    PipelineError,
    check_model,
    run_pipeline,
)
from trip_agent.storage.base import make_repository


def _cfg(tmp_path, scenarios=None, **overrides):
    data = tmp_path / "data"
    write_dataset(data, example_catalog(), scenarios or example_scenarios())
    fields = dict(
        name="t-pipe",
        data_dir=str(data),
        repeats=1,
        llm=LLMConfig(provider="reference"),
        storage={"backend": "local", "root": str(tmp_path / "runs")},
    )
    return ExperimentConfig(**{**fields, **overrides})


def test_pipeline_runs_end_to_end_without_a_model(tmp_path):
    cfg = _cfg(tmp_path)
    lines: list[str] = []
    result = run_pipeline(cfg, tmp_path / "reports", progress=lines.append, retry_wait_s=0)
    assert result["completed"] == 6 and result["error"] == 0 and result["scored"] == 6
    folder = tmp_path / "reports" / "t-pipe"
    assert {p.name for p in folder.iterdir()} == {"runs.csv", "summary.csv", "comparisons.json"}
    stages = [line[:5] for line in lines if line[2:5] == "/5]"]  # pipeline stages, not per-run lines
    assert stages == ["[1/5]", "[2/5]", "[3/5]", "[4/5]", "[5/5]"]
    # The reference replay is a correct plan, so every clean run is valid.
    scores = make_repository("local", root=cfg.storage.root).load_scores(cfg.name)
    assert all(s.valid for s in scores if "/clean/" in s.run_key)
    # Running again resumes: nothing left to do.
    assert run_pipeline(cfg, tmp_path / "reports", progress=lines.append, retry_wait_s=0)["ran"] == 0


def test_failed_runs_are_retried_automatically(tmp_path):
    class Flaky(ReferenceClient):
        failures = 2

        def for_scenario(self, scenario):
            if Flaky.failures:
                Flaky.failures -= 1
                raise ConnectionError("model server went away")
            return super().for_scenario(scenario)

    cfg = _cfg(tmp_path)
    lines: list[str] = []
    result = run_pipeline(
        cfg, tmp_path / "reports", llm_factory=lambda c: Flaky(), progress=lines.append, retry_wait_s=0
    )
    assert result["error"] == 0 and result["scored"] == 6
    assert any(line.startswith("retrying 2 failed runs") for line in lines)


def test_invalid_data_stops_the_pipeline_before_any_run(tmp_path):
    broken = example_scenarios()
    broken[0].constraints.budget = 1.0  # the reference plan no longer fits the budget
    cfg = _cfg(tmp_path, scenarios=broken)
    with pytest.raises(PipelineError, match="dataset is invalid"):
        run_pipeline(cfg, tmp_path / "reports", progress=lambda line: None, retry_wait_s=0)
    assert not (tmp_path / "runs").exists() or not make_repository("local", root=cfg.storage.root).load_runs("t-pipe")


def test_unreachable_model_server_stops_the_pipeline(tmp_path):
    cfg = _cfg(tmp_path, llm=LLMConfig(host="http://127.0.0.1:9", timeout_s=2))
    with pytest.raises(PipelineError, match="not usable"):
        check_model(cfg)
    assert check_model(_cfg(tmp_path)) == "reference replay (no model server needed)"
