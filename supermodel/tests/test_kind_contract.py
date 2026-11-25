"""The Kind hook contract: every kind implements every hook, the core holds no supervised
knowledge, and a project is created blank then configured with a kind."""
import json
from pathlib import Path

import pytest

from supermodel import kinds, memory, scaffold
from supermodel.kinds.base import Kind
from supermodel.testing.data import frame

HOOKS = ["validate", "scaffold", "freeze", "unfreeze", "crown", "model_card", "promote_score", "has_holdout",
         "baseline_experiment", "experiment_desc", "describe", "primary_name", "direction"]


@pytest.mark.parametrize("name", ["supervised"])
def test_kind_implements_every_hook(name):
    k = kinds.get(name)
    for h in HOOKS:
        assert getattr(type(k), h) is not getattr(Kind, h), f"{name} does not implement {h}"
    assert k.template_dir.is_dir()


def _blank(tmp_path, pid="blank"):
    root = tmp_path / "proj"
    root.mkdir()
    scaffold.init_blank(root, project_id=pid)
    return root


def _configure_supervised(root):
    (root / "data").mkdir(exist_ok=True)
    frame("synth_regression").to_parquet(root / "data" / "d.parquet")
    return scaffold.configure(root, "supervised", source="data/d.parquet", task_type="regression", target="y")


def test_blank_then_configure(tmp_path, anchor_env):
    root = _blank(tmp_path)
    assert "kind: unset" in (root / "supermodel.yaml").read_text()
    assert not (root / "modeling").exists() and (root / "runner" / "run.py").exists()
    assert "Kind: not set" in memory.render_facts(root)
    _configure_supervised(root)
    assert (root / "modeling" / "base.py").exists() and "kind: supervised" in (root / "supermodel.yaml").read_text()


def test_blank_project_contents(tmp_path, anchor_env):
    root = _blank(tmp_path)
    import yaml
    cfg = yaml.safe_load((root / "supermodel.yaml").read_text())
    assert cfg == {"project": {"id": "blank"}, "kind": "unset", "keep_rule": {"k": 1.0, "min_sd": 0.0001},
                   "run": {"timeout_s": 3600}}
    assert "Kind: not set" in (root / "memory" / "state.md").read_text()
    assert (root / "memory" / "decisions.md").exists() and (root / "experiments" / "ledger.tsv").exists()
    assert "Kind: not set" in memory.status(root)
    with pytest.raises(scaffold.AlreadyInitialized):
        scaffold.init_blank(root)


def test_configure_writes_overlay_record(tmp_path, anchor_env):
    root = _blank(tmp_path)
    _configure_supervised(root)
    rec = json.loads((root / ".supermodel" / "overlay.json").read_text())
    assert rec["kind"] == "supervised"
    assert "modeling/base.py" in rec["files"] and "runner/kind.py" in rec["files"]
    assert "id: blank" in (root / "supermodel.yaml").read_text()  # the project id survives configure
    import subprocess
    st = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout
    assert st.strip() == ""  # configure commits everything it wrote


def test_same_kind_reconfigure_keeps_edited_overlay(tmp_path, anchor_env):
    root = _blank(tmp_path)
    _configure_supervised(root)
    base = root / "modeling" / "base.py"
    base.write_text(base.read_text() + "\n# my edit\n")
    scaffold.configure(root, "supervised", source="data/d.parquet", task_type="regression", target="y")
    assert base.read_text().endswith("# my edit\n")


def test_switch_kind_refuses_when_ledger_has_rows(tmp_path, anchor_env):
    root = _blank(tmp_path)
    _configure_supervised(root)
    with (root / "experiments" / "ledger.tsv").open("a") as f:
        f.write("E001\t\tabc1234\t1\tlinear\t1.0\t0.1\t\t\tkeep\t1.0\tbaseline\t\n")
    with pytest.raises(scaffold.ConfigureRefused, match="ledger"):
        scaffold.configure(root, "custom", primary="x", direction="lower")
    assert (root / "modeling" / "base.py").exists() and "kind: supervised" in (root / "supermodel.yaml").read_text()


def test_removing_an_overlay_restores_core_files(tmp_path, anchor_env):
    from supermodel import paths
    root = _blank(tmp_path)
    _configure_supervised(root)
    record = json.loads((root / ".supermodel" / "overlay.json").read_text())
    scaffold._remove_overlay(root, record)
    assert not (root / "modeling").exists() and not (root / "runner" / "kind.py").exists()
    assert (root / "runner" / "run.py").exists()
    assert (root / "CLAUDE.md").read_text() == (paths.TEMPLATE_DIR / "CLAUDE.md").read_text()


def test_supervised_configure_names_missing_flags(tmp_path, anchor_env):
    root = _blank(tmp_path)
    with pytest.raises(ValueError, match="--target"):
        scaffold.configure(root, "supervised", source="data/d.parquet", task_type="regression")
    assert "kind: unset" in (root / "supermodel.yaml").read_text()  # nothing was written
    assert not (root / "modeling").exists()


def test_configure_refuses_after_freeze(e2e):
    with pytest.raises(scaffold.ConfigureRefused, match="frozen"):
        scaffold.configure(e2e["synth_regression"].root, "custom", primary="x", direction="lower")


CORE = ["modeler.py", "scaffold.py", "memory.py", "experiments.py", "integrity.py", "template/runner/run.py"]


@pytest.mark.parametrize("rel", CORE)
def test_core_has_no_supervised_knowledge(rel):
    src = (Path(__file__).parents[1] / rel).read_text()
    for word in ("\"task\"", "'task'", "[\"metric\"]", "estimator", "build_splits", "fold_best"):
        assert word not in src, f"{rel} mentions {word}"
