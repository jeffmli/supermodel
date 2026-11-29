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


@pytest.mark.parametrize("name", ["supervised", "custom"])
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
    for d in ("data", "eda", "eval", "modeling", "experiments", "champion", "memory", "runner"):
        assert (root / d).is_dir(), d
    for rel in ("eda/CLAUDE.md", "modeling/CLAUDE.md", "eval/CLAUDE.md", "experiments/CLAUDE.md",
                "champion/CLAUDE.md", "memory/CLAUDE.md", "runner/run.py"):
        assert (root / rel).is_file(), rel
    assert not (root / "modeling" / "base.py").exists()  # kind-specific code arrives with /setup
    assert "Kind: not set" in memory.render_facts(root)
    _configure_supervised(root)
    assert (root / "modeling" / "base.py").exists() and "kind: supervised" in (root / "supermodel.yaml").read_text()


def test_blank_project_contents(tmp_path, anchor_env):
    root = _blank(tmp_path)
    import yaml
    cfg = yaml.safe_load((root / "supermodel.yaml").read_text())
    assert cfg == {"project": {"id": "blank"}, "kind": "unset", "trust": "strict", "keep_rule": {"k": 1.0, "min_sd": 0.0001},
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
    assert not (root / "modeling" / "base.py").exists() and not (root / "runner" / "kind.py").exists()
    assert (root / "runner" / "run.py").exists()
    for rel in ("CLAUDE.md", "modeling/CLAUDE.md", "eda/CLAUDE.md", "eval/CLAUDE.md"):
        assert (root / rel).read_text() == (paths.TEMPLATE_DIR / rel).read_text(), rel


def test_supervised_configure_names_missing_flags(tmp_path, anchor_env):
    root = _blank(tmp_path)
    with pytest.raises(ValueError, match="--target"):
        scaffold.configure(root, "supervised", source="data/d.parquet", task_type="regression")
    assert "kind: unset" in (root / "supermodel.yaml").read_text()  # nothing was written
    assert not (root / "modeling" / "base.py").exists()


def test_configure_refuses_after_freeze(e2e):
    with pytest.raises(scaffold.ConfigureRefused, match="frozen"):
        scaffold.configure(e2e["synth_regression"].root, "custom", primary="x", direction="lower")


CORE = ["modeler.py", "scaffold.py", "memory.py", "experiments.py", "integrity.py", "template/runner/run.py"]


@pytest.mark.parametrize("rel", CORE)
def test_core_has_no_supervised_knowledge(rel):
    src = (Path(__file__).parents[1] / rel).read_text()
    for word in ("\"task\"", "'task'", "[\"metric\"]", "estimator", "build_splits", "fold_best"):
        assert word not in src, f"{rel} mentions {word}"


def _promotable(tmp_path, monkeypatch):
    """A minimal frozen supervised project with a champion, with the terminal, pin and
    passphrase checks stubbed so promote reaches the kind's scorer in-process."""
    import yaml

    from supermodel import modeler
    from test_config import cfg as supervised_cfg  # tests dir is on sys.path under pytest's prepend mode
    root = tmp_path / "proj"
    (root / "eval").mkdir(parents=True)
    (root / "champion").mkdir()
    (root / "supermodel.yaml").write_text(yaml.safe_dump(supervised_cfg()))
    (root / "eval" / "manifest.json").write_text(json.dumps({"eval_version": 1, "meta_columns": ["row_id"]}))
    champ = {"experiment": "E002-x", "eval_version": 1, "cv_metric": {"name": "rmse", "mean": 1.0, "sd": 0.1},
             "holdout_reads": 0, "holdout_result": None, "promoted": False, "stale": False}
    (root / "champion" / "champion.json").write_text(json.dumps(champ))
    monkeypatch.setattr(modeler, "require_terminal", lambda cmd: None)
    monkeypatch.setattr(modeler.integrity, "verify", lambda r: [])
    monkeypatch.setattr(modeler, "_ask_passphrase", lambda confirm: "pw")
    return root


@pytest.mark.parametrize("exc", [KeyError("primary"), ValueError("bad predictions"), RuntimeError("predict failed")])
def test_promote_scorer_failure_counts_no_read(tmp_path, monkeypatch, capsys, exc):
    from supermodel import modeler
    root = _promotable(tmp_path, monkeypatch)

    def boom(self, *a, **k):
        raise exc
    monkeypatch.setattr(type(kinds.get("supervised")), "promote_score", boom)
    assert modeler.promote(root, []) == 1
    assert json.loads((root / "champion" / "champion.json").read_text())["holdout_reads"] == 0
    assert not (root / "memory" / "decisions.md").exists()
    assert "Traceback" not in capsys.readouterr().err


def test_promote_unavailable_returns_2(tmp_path, monkeypatch):
    from supermodel import modeler
    from supermodel.kinds.base import PromoteUnavailable
    root = _promotable(tmp_path, monkeypatch)

    def nope(self, *a, **k):
        raise PromoteUnavailable("promote refused: wrong passphrase or corrupt holdout.")
    monkeypatch.setattr(type(kinds.get("supervised")), "promote_score", nope)
    assert modeler.promote(root, []) == 2
    assert json.loads((root / "champion" / "champion.json").read_text())["holdout_reads"] == 0


def test_crown_extras_may_not_replace_core_fields(tmp_path):
    from supermodel import modeler
    from supermodel.kinds.base import CrownError
    results = {"commit": "abc1234", "metric": {"primary": {"name": "rmse", "value": 1.0, "std": 0.1}}}
    exp_dir = tmp_path / "E002-x"
    rec = modeler._champion_record(exp_dir, results, 1, "why", {"n_dev": 10})
    assert list(rec)[:5] == ["experiment", "commit", "eval_version", "cv_metric", "n_dev"]
    for key in ("eval_version", "promoted", "cv_metric"):
        with pytest.raises(CrownError, match=key):
            modeler._champion_record(exp_dir, results, 1, "why", {key: "forged"})


def test_same_kind_reconfigure_keeps_modeler_edits(tmp_path, anchor_env):
    import yaml
    root = _blank(tmp_path)
    _configure_supervised(root)
    y = root / "supermodel.yaml"
    cfg = yaml.safe_load(y.read_text())
    cfg["keep_rule"] = {"k": 2.0, "min_sd": 0.01}
    cfg["promote"] = {"tolerance": 0.5, "max_holdout_reads": 3}
    cfg["run"] = {"timeout_s": 99}
    y.write_text(yaml.safe_dump(cfg, sort_keys=False))
    (root / "memory" / "brief.md").write_text("# Project brief\nmy own words\n")
    (root / "eval" / "spec.md").write_text("# Evaluation spec\nedited\n")
    nb = root / "eda" / "00-overview.py"
    nb.write_text(nb.read_text().replace("00 Overview", "00 Overview (edited)"))
    scaffold.configure(root, "supervised", source="data/d.parquet", task_type="regression", target="y",
                       entity_col="entity_id")
    new = yaml.safe_load(y.read_text())
    assert new["keep_rule"] == {"k": 2.0, "min_sd": 0.01}
    assert new["promote"] == {"tolerance": 0.5, "max_holdout_reads": 3}
    assert new["run"] == {"timeout_s": 99} and new["project"] == {"id": "blank"}
    assert new["task"]["id_cols"] == ["entity_id"]  # the kind's sections follow the new options
    assert (root / "memory" / "brief.md").read_text() == "# Project brief\nmy own words\n"
    assert (root / "eval" / "spec.md").read_text() == "# Evaluation spec\nedited\n"
    assert "00 Overview (edited)" in nb.read_text()
    scaffold.configure(root, "supervised", brief="# new brief\n", source="data/d.parquet", task_type="regression",
                       target="y")
    assert (root / "memory" / "brief.md").read_text() == "# new brief\n"  # an explicit brief still replaces it


def test_init_brief_without_kind_is_written(tmp_path, anchor_env):
    from supermodel import cli
    root = tmp_path / "proj"
    root.mkdir()
    (tmp_path / "brief.md").write_text("# Project brief\nrevenue targets by segment\n")
    assert cli.main(["--root", str(root), "init", "--brief", str(tmp_path / "brief.md"), "--project-id", "b"]) == 0
    assert (root / "memory" / "brief.md").read_text() == "# Project brief\nrevenue targets by segment\n"
    assert "kind: unset" in (root / "supermodel.yaml").read_text()


def _verify_changes_after(monkeypatch, n_clean: int):
    """integrity.verify passes n_clean times, then reports a changed pinned file."""
    from supermodel import modeler
    calls = {"n": 0}

    def verify(root):
        calls["n"] += 1
        return [] if calls["n"] <= n_clean else ["files: runner/kind.py changed since the pin"]
    monkeypatch.setattr(modeler.integrity, "verify", verify)
    return calls


def test_promote_reverifies_after_the_kind_hook(tmp_path, monkeypatch, capsys):
    from supermodel import modeler
    root = _promotable(tmp_path, monkeypatch)

    def score(self, root, *a, **k):
        (root / "champion" / "holdout_predictions.parquet").write_text("x")
        return {"primary": {"name": "rmse", "value": 1.0}, "secondary": {}, "checks": []}
    monkeypatch.setattr(type(kinds.get("supervised")), "promote_score", score)
    calls = _verify_changes_after(monkeypatch, 1)
    before = (root / "champion" / "champion.json").read_text()
    assert modeler.promote(root, []) == 2
    assert calls["n"] == 2 and "runner/kind.py" in capsys.readouterr().err
    assert (root / "champion" / "champion.json").read_text() == before
    assert not (root / "champion" / "holdout_predictions.parquet").exists()
    assert not (root / "memory" / "decisions.md").exists()


def test_promote_failed_check_is_a_counted_read(tmp_path, monkeypatch, capsys):
    from supermodel import modeler
    root = _promotable(tmp_path, monkeypatch)
    monkeypatch.setattr(modeler, "repin", lambda r, reason: 0)
    monkeypatch.setattr(modeler, "git_commit_paths", lambda *a, **k: None)

    def score(self, *a, **k):
        return {"primary": {"name": "rmse", "value": 0.5}, "secondary": {},
                "checks": [{"name": "ok", "passed": True, "detail": ""},
                           {"name": "non_negative", "passed": False, "detail": "3 rows < 0"}]}
    monkeypatch.setattr(type(kinds.get("supervised")), "promote_score", score)
    assert modeler.promote(root, []) == 4  # better than CV, but a violated check fails the read
    ch = json.loads((root / "champion" / "champion.json").read_text())
    assert ch["holdout_reads"] == 1 and ch["promoted"] is False
    assert ch["holdout_result"]["passed"] is False
    assert ch["holdout_result"]["failed_checks"] == [{"name": "non_negative", "detail": "3 rows < 0"}]
    assert "non_negative" in (root / "memory" / "decisions.md").read_text()


def test_crown_reverifies_after_the_kind_hook(tmp_path, monkeypatch, capsys):
    import yaml

    from supermodel import modeler
    from test_config import cfg as supervised_cfg
    root = tmp_path / "proj"
    exp = root / "experiments" / "E002-x"
    exp.mkdir(parents=True)
    (root / "eval").mkdir()
    (root / "supermodel.yaml").write_text(yaml.safe_dump(supervised_cfg()))
    (root / "eval" / "manifest.json").write_text(json.dumps({"eval_version": 1}))
    (root / "experiments" / "ledger.tsv").write_text(
        "id\tparent\tcommit\teval_version\tmodel\tmetric\tmetric_sd\tdelta_vs_best\tdelta_vs_champion\tstatus\t"
        "runtime_s\tdescription\ttracking_url\nE002\t\tabc1234\t1\tlinear\t1.0\t0.1\t\t\tkeep\t1.0\tx\t\n")
    (exp / "results.json").write_text(json.dumps({"commit": "abc1234", "metric": {"primary": {
        "name": "rmse", "value": 1.0, "std": 0.1}}}))
    (exp / "config.yaml").write_text("seed: 1\n")
    monkeypatch.setattr(modeler, "require_terminal", lambda cmd: None)

    def crown(self, root, exp_dir, results, manifest, staging):
        (staging / "model").mkdir()
        return {}
    monkeypatch.setattr(type(kinds.get("supervised")), "crown", crown)
    calls = _verify_changes_after(monkeypatch, 1)
    assert modeler.crown(root, "E002", "why") == 2
    assert calls["n"] == 2 and "runner/kind.py" in capsys.readouterr().err
    assert not (root / "champion").exists() and not (root / ".champion_staging").exists()


def test_init_with_name_creates_the_project_folder(tmp_path, anchor_env):
    import subprocess
    import sys
    pd = pytest.importorskip("pandas")
    pd.DataFrame({"x": range(60), "y": range(60)}).to_csv(tmp_path / "rows.csv", index=False)
    cli = [sys.executable, "-m", "supermodel.cli"]
    r = subprocess.run([*cli, "init", "my-project"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    root = tmp_path / "my-project"
    assert "cd my-project" in r.stdout and (root / "supermodel.yaml").is_file()
    assert not (tmp_path / "supermodel.yaml").exists()
    for rel in ("docs/CLAUDE.md", "docs/plans", "docs/notes", "eda/CLAUDE.md", "AGENTS.md", "memory/brief.md"):
        assert (root / rel).exists(), rel
    tracked = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True).stdout.split()
    assert {"docs/plans/.gitkeep", "docs/notes/.gitkeep", "docs/CLAUDE.md"} <= set(tracked)
    agents = (root / "AGENTS.md").read_text()
    assert 'supermodel eda "<question>"' in agents and "docs/plans/" in agents and "copy the closest template" in agents
    # A relative --data path is read from where the command runs; a second init into the same folder is refused.
    r = subprocess.run([*cli, "init", "configured", "--data", "rows.csv", "--target", "y", "--task", "regression"],
                       cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "kind: supervised" in (tmp_path / "configured" / "supermodel.yaml").read_text()
    again = subprocess.run([*cli, "init", "my-project"], cwd=tmp_path, capture_output=True, text=True)
    assert again.returncode == 2 and "already has a Supermodel project" in again.stderr
    bad = subprocess.run([*cli, "init", "a/b"], cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode == 2
