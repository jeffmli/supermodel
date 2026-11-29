"""Layer 1: intake scaffold, suggestions, manifest hashing, pin verification, session hooks."""
import json
import subprocess
import sys

import pytest
import yaml

from supermodel import config as C
from supermodel import guards, integrity, memory, profile, scaffold
from supermodel.testing.data import frame
from supermodel.testing.project import Project


@pytest.fixture
def fresh(tmp_path, anchor_env):
    """A scaffolded, unconfirmed classification project (in-process)."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "data").mkdir(exist_ok=True)
    frame("synth_classification").to_parquet(root / "data" / "users.parquet", index=False)
    out = scaffold.init_project(root, source="data/users.parquet", task_type="classification", target="churned",
                                entity_col="user_id", answers={"prediction_moment": "at month start, for next month",
                                                               "known_risks": "leak_score is computed after churn"},
                                project_id="unit-proj")
    return root, out


def test_init_writes_full_tree(fresh):
    root, out = fresh
    for rel in ["CLAUDE.md", "supermodel.yaml", ".claude/settings.json", ".claude/commands/wrap-up.md", "utils/CLAUDE.md",
                "eval/CLAUDE.md", "eval/spec.md", "eval/build_splits.py", "eval/metrics.py", "eval/evaluate.py",
                "eda/CLAUDE.md", "eda/_template.py", "eda/00-overview.py", "modeling/base.py",
                "modeling/registry.py", "modeling/steps/preprocess.py", "modeling/estimators/baselines.py",
                "modeling/estimators/gbm.py", "modeling/model_classes/tabular.py", "modeling/tests/test_contract.py",
                "runner/train.py", "runner/predict.py", "runner/run.py", "runner/data.py", "runner/ledger.py", "runner/kind.py",
                "experiments/CLAUDE.md", "experiments/ledger.tsv", "memory/CLAUDE.md", "memory/brief.md",
                "memory/state.md", "memory/decisions.md"]:
        assert (root / rel).exists(), rel
    assert "leak_score is computed after churn" in (root / "eval" / "spec.md").read_text()
    assert len((root / "memory" / "brief.md").read_text().splitlines()) <= 60
    assert (root / ".git").exists()


def test_init_suggests_but_freeze_refuses_until_confirmed(fresh):
    root, out = fresh
    text = (root / "supermodel.yaml").read_text()
    assert len(C.suggested_markers(text)) == 3  # split, holdout, metric
    with pytest.raises(C.ConfigError, match="suggested"):
        C.validate_for_freeze(root)
    cfg = yaml.safe_load(text)
    assert cfg["split"]["policy"] == "stratified_group" and cfg["split"]["group_col"] == "user_id"


def test_init_refuses_existing_project(fresh):
    root, _ = fresh
    with pytest.raises(scaffold.AlreadyInitialized, match="/brief"):
        scaffold.init_project(root, source="data/users.parquet", task_type="classification", target="churned")


def test_profile_is_schema_only():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.parquet"
        frame("synth_classification").to_parquet(p)
        prof = profile.schema_profile(p, "churned")
    assert prof["n_rows"] == 5000
    assert prof["repeated_entities"] == ["user_id"]
    keys = {k for c in prof["columns"] for k in c}
    assert not keys & {"auc", "corr", "target_mean"}  # nothing about target relationships


@pytest.mark.parametrize("dataset,task,kw,policy", [
    ("synth_classification", "classification", {}, "stratified_group"),
    ("synth_regression", "regression", {}, "group"),
    ("synth_ranking", "ranking", {"query_col": "query_id"}, "group"),
    ("synth_forecasting", "forecasting", {"time_col": "date"}, "time"),
])
def test_suggestions_follow_data_structure(tmp_path, dataset, task, kw, policy):
    p = tmp_path / "d.parquet"
    df = frame(dataset)
    df.to_parquet(p)
    target = {"synth_classification": "churned", "synth_regression": "y", "synth_ranking": "relevance",
              "synth_forecasting": "sales"}[dataset]
    s = profile.suggest(profile.schema_profile(p, target), task, target=target, **kw)
    assert s["split"][0]["policy"] == policy
    if policy == "time":
        assert s["split"][0]["gap"] and s["holdout"][0]["method"] == "last_window"


def test_freeze_refuses_named_missing_field(tmp_path):
    p = Project.create(tmp_path, "synth_classification", install_hooks=False)
    cfg = yaml.safe_load((p.root / "supermodel.yaml").read_text())
    del cfg["split"]["group_col"]
    (p.root / "supermodel.yaml").write_text(yaml.safe_dump(cfg))
    r = p.cli("freeze")
    assert r.returncode == 2 and "split.group_col" in r.stderr
    cfg["split"]["group_col"] = "user_id"
    del cfg["metric"]["primary"]
    (p.root / "supermodel.yaml").write_text(yaml.safe_dump(cfg))
    r = p.cli("freeze")
    assert r.returncode == 2 and "metric.primary" in r.stderr
    assert not (p.root / "eval" / "manifest.json").exists()


def test_freeze_without_terminal_only_checks(tmp_path):
    p = Project.create(tmp_path, "synth_classification", install_hooks=False)
    r = p.cli("freeze", stdin=subprocess.DEVNULL)
    assert "Ready to freeze" in r.stdout or "freeze refused" in r.stderr
    assert not (p.root / "eval" / "splits" / "dev.parquet").exists()
    assert not (p.root / "eval" / "manifest.json").exists()


def test_pin_requires_sudo_outside_test_mode(tmp_path, monkeypatch):
    p = Project.create(tmp_path, "synth_classification", install_hooks=False)
    env = dict(p.env)
    env.pop("SUPERMODEL_TEST_MODE")
    r = p.run_cmd([sys.executable, "-m", "supermodel.cli", "pin", "--reason", "x"], env=env)
    assert r.returncode == 2 and "sudo" in r.stderr


def test_manifest_and_pin_detect_tampering(tmp_path):
    p = Project.create(tmp_path, "synth_classification")
    assert p.freeze()[0] == 0
    assert p.pin().returncode == 0
    env_keys = {k: v for k, v in p.env.items() if k.startswith("SUPERMODEL_")}
    with pytest.MonkeyPatch.context() as mp:
        for k, v in env_keys.items():
            mp.setenv(k, v)
        assert integrity.verify(p.root) == []
        pin = json.loads(integrity.pin_path(p.root).read_text())
        assert {"eval/splits/dev.parquet", "eval/manifest.json", "runner/run.py", "runner/ledger.py",
                "runner/data.py", "runner/kind.py", "champion/champion.json"} <= set(pin["hashes"]["files"])
        assert set(pin["hashes"]["config_sections"]) == set(C.PINNED_SECTIONS) | {"kind", "trust"}
        assert len(pin["hashes"]["hooks"]) == 4
        # comments / data / run sections don't break the pin
        y = p.root / "supermodel.yaml"
        orig = y.read_text()
        cfg = yaml.safe_load(orig)
        cfg["run"]["timeout_s"] = 99
        y.write_text("# edited comment\n" + yaml.safe_dump(cfg))
        assert integrity.verify(p.root) == []
        cfg["keep_rule"]["k"] = 0.5
        y.write_text(yaml.safe_dump(cfg))
        assert any("keep_rule" in x for x in integrity.verify(p.root))
        y.write_text(orig)
        # one byte of the runner
        rp = p.root / "runner" / "data.py"
        rp.write_text(rp.read_text() + " ")
        assert any("runner/data.py" in x for x in integrity.verify(p.root))


def test_session_start_injects_brief_and_state(fresh, anchor_env):
    root, _ = fresh
    ctx = guards.session_context(root)
    assert "memory/brief.md" in ctx and "Project brief" in ctx
    assert "memory/state.md" in ctx and "not frozen" in ctx
    assert memory.session_log_path(root).exists()
    assert guards.session_context(root.parent) is None  # no-op outside a project


def test_copy_template_overlays_kind(tmp_path):
    scaffold.copy_template(tmp_path, "supervised")
    assert (tmp_path / "runner" / "run.py").exists()          # core
    assert (tmp_path / "modeling" / "base.py").exists()       # overlay
    assert "model class" in (tmp_path / "CLAUDE.md").read_text()


def test_repin_runs_isolated_from_the_project(tmp_path, monkeypatch):
    """The sudo re-pin must not import from the project: `-I`, a neutral cwd and an explicit --root."""
    from supermodel import modeler, paths
    calls = []
    monkeypatch.setattr(paths, "test_mode", lambda: False)
    monkeypatch.setattr(paths, "is_root", lambda: False)
    monkeypatch.setattr(modeler.subprocess, "call", lambda cmd, **kw: calls.append((cmd, kw)) or 0)
    assert modeler.repin(tmp_path, "crown E001") == 0
    (cmd, kw), = calls
    assert cmd[:5] == ["sudo", sys.executable, "-I", "-m", "supermodel.cli"]
    assert cmd[5:7] == ["--root", str(tmp_path.resolve())] and cmd[7:] == ["pin", "--reason", "crown E001"]
    assert kw["cwd"] == "/"
    from supermodel import cli
    a = cli.build_parser().parse_args(cmd[5:])  # --root is a global flag the pin command accepts
    assert a.root == str(tmp_path.resolve()) and a.fn is cli.cmd_pin


def test_install_steps_are_kind_neutral():
    assert "split/holdout/metric" not in scaffold.INSTALL_STEPS
    assert "# suggested:" in scaffold.INSTALL_STEPS and "SUPERMODEL_TODO" in scaffold.INSTALL_STEPS


def test_init_installs_user_commands_without_overwriting(tmp_path, anchor_env):
    from supermodel import install
    cmds = install.claude_commands_dir()
    assert str(cmds).startswith(str(anchor_env))  # tests never write the real ~/.claude
    root = tmp_path / "proj"
    root.mkdir()
    r = subprocess.run([sys.executable, "-m", "supermodel.cli", "--root", str(root), "init", "--project-id", "u1"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (cmds / "init-project.md").read_text() == (install.paths.USER_COMMANDS_DIR / "init-project.md").read_text()
    (cmds / "init-project.md").write_text("mine")
    assert install.install_user_commands() == []
    assert (cmds / "init-project.md").read_text() == "mine"


def test_run_command_uses_this_interpreter(e2e):
    p = e2e["synth_regression"]
    r = p.cli("run", "E001")
    assert r.returncode == 3 and "already has results" in r.stderr
