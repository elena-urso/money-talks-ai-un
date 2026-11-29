"""tools/fresh_run.py: the explicit switch for a new run from scratch never touches the reference run."""
import importlib.util

import pytest
import yaml

from ffs.core import Project

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fresh_run", ROOT / "tools" / "fresh_run.py")
fresh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fresh)


def test_derived_config_changes_only_output_root_and_given_model_options():
    base = yaml.safe_load((ROOT / "research_config.yaml").read_text())
    cfg = fresh.derived_config("t1", model_id="other-model", context_tokens=16384)
    assert cfg["outputs"]["root"] == "runs_t1"
    assert cfg["model"]["model_id"] == "other-model" and cfg["model"]["max_context_tokens"] == 16384
    for section in base:
        if section not in ("outputs", "model"):
            assert cfg[section] == base[section], section
    rest = {k: v for k, v in cfg["model"].items() if k not in ("model_id", "max_context_tokens")}
    assert rest == {k: v for k, v in base["model"].items() if k not in ("model_id", "max_context_tokens")}


def test_new_run_id_and_output_folder_differ_from_the_reference():
    reference = Project(ROOT / "research_config.yaml")
    p = fresh.preview_project(fresh.config_bytes(fresh.derived_config("t2"), "t2"))
    assert p.run_id != reference.run_id
    assert p.out.parent == ROOT / "runs_t2" and p.global_cache == ROOT / "runs_t2" / "shared_validated_cache"
    assert reference.out.parent == ROOT / "runs"


def test_without_the_switch_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(fresh, "server_status", lambda project: "NOT ready: test")
    before = sorted(p.name for p in ROOT.iterdir())
    plan = fresh.main(["--name", "t3"])
    assert plan["outputs"].endswith(plan["run_id"]) and "runs_t3" in plan["outputs"]
    assert sorted(p.name for p in ROOT.iterdir()) == before
    assert not (ROOT / "runs_t3").exists() and not fresh.config_path("t3").exists()


def test_refuses_to_start_when_lm_studio_is_not_ready(monkeypatch):
    monkeypatch.setattr(fresh, "server_status", lambda project: "NOT ready: test")
    with pytest.raises(SystemExit, match="LM Studio is not ready"):
        fresh.main(["--name", "t4", "--allow-model-calls"])
    assert not fresh.config_path("t4").exists()


def test_rejects_unsafe_names():
    with pytest.raises(SystemExit):
        fresh.main(["--name", "../x"])
