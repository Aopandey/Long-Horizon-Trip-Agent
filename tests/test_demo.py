"""The replay page (demo/) builds from stored runs; here from the offline reference runs, so no model is needed."""

import importlib.util
import json
from pathlib import Path

import pytest

from trip_agent.env.example import example_catalog, example_scenarios
from trip_agent.env.loader import write_dataset
from trip_agent.runner.experiment import ExperimentConfig, LLMConfig, run_pipeline
from trip_agent.storage.base import make_repository

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location("build_demo", ROOT / "scripts" / "build_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stored_runs(tmp_path) -> tuple[ExperimentConfig, list[str]]:
    data = tmp_path / "data"
    write_dataset(data, example_catalog(), example_scenarios())
    cfg = ExperimentConfig(
        name="t-demo",
        data_dir=str(data),
        repeats=1,
        llm=LLMConfig(provider="reference"),
        storage={"backend": "local", "root": str(tmp_path / "runs")},
    )
    run_pipeline(cfg, tmp_path / "reports", progress=lambda _line: None, retry_wait_s=0)
    repo = make_repository("local", root=str(tmp_path / "runs"))
    return cfg, sorted(r.run_key.split("/", 1)[1] for r in repo.load_runs("t-demo"))


def test_demo_page_builds_from_stored_runs(tmp_path):
    cfg, keys = _stored_runs(tmp_path)
    picked = [k for k in keys if "/corrupted/recovery/" in k][:1] + [k for k in keys if "/clean/standard/" in k][:1]
    spec = {"trips": [{"run": k, "name": f"trip {i}", "blurb": "test"} for i, k in enumerate(picked)]}

    data = _builder().build(spec, tmp_path / "demo", cfg=cfg)

    page = (tmp_path / "demo" / "index.html").read_text(encoding="utf-8")
    assert "__DATA__" not in page
    inline = page.split('<script type="application/json" id="data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(inline) == data == json.loads((tmp_path / "demo" / "demo_data.json").read_text(encoding="utf-8"))

    tool_names = {t["name"] for t in data["tools"]}
    assert len(tool_names) == 10 and "verify_fact" in tool_names
    placed = {p["id"] for p in data["places"]}
    assert len(data["trips"]) == 2
    for trip in data["trips"]:
        assert trip["outcome"] in {"valid", "fooled", "unfinished"}
        assert trip["steps"] and any(s["t"] == "finish" for s in trip["steps"])
        for step in trip["steps"]:
            assert step["t"] in tool_names
            assert step["call"].startswith(step["t"] + "(")
            assert step["res"], step
            for fx in step["fx"]:
                for place in fx.get("ids", []) + [fx.get("id"), (fx.get("item") or {}).get("p")]:
                    assert place is None or place in placed


def test_unknown_runs_are_refused(tmp_path):
    cfg, _ = _stored_runs(tmp_path)
    builder = _builder()
    with pytest.raises(builder.DemoError, match="no stored, scored run"):
        builder.build({"trips": [{"run": "nope/clean/standard/r0", "name": "x"}]}, tmp_path / "demo", cfg=cfg)


def test_committed_page_is_built_from_the_committed_template():
    """Edit demo/template.html, then run `make demo` so demo/index.html follows."""
    page = (ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    template = (ROOT / "demo" / "template.html").read_text(encoding="utf-8")
    data = (ROOT / "demo" / "demo_data.json").read_text(encoding="utf-8").strip()
    assert page == template.replace("__DATA__", data.replace("</", "<\\/"))
