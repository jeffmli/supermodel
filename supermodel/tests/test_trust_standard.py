"""trust: standard — say "freeze" and it freezes: no sudo, chmod, terminal or passphrase.

The agent runs freeze / crown / promote / unfreeze; the guard turns each into a Claude Code approval
prompt. The holdout key lives in ~/.supermodel/keys (SUPERMODEL_USER_ROOT in tests), off limits to the agent.
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from supermodel import guards, integrity, paths
from supermodel.testing.project import Project, base_env


def standard_project(tmp_path, monkeypatch, name="s"):
    root = tmp_path / name
    root.mkdir()
    p = Project(root, name, base_env(tmp_path / f"anchor-{name}"))
    for k, v in p.env.items():
        if k.startswith("SUPERMODEL_") or k == "CLAUDE_CONFIG_DIR":
            monkeypatch.setenv(k, v)
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    pd.DataFrame({"x": x, "y": 3 * x + rng.normal(0, .1, 300)}).to_csv(root / "rows.csv", index=False)
    p.check([sys.executable, "-m", "supermodel.cli", "init", "--here", "--data", "rows.csv", "--target", "y",
             "--task", "regression", "--no-venv"])  # standard is the default
    return p


def agent(p, *args):
    """A command as the agent runs it: no terminal."""
    return p.cli(*args, stdin=subprocess.DEVNULL)


def test_new_projects_are_standard_with_project_hooks(tmp_path, monkeypatch):
    p = standard_project(tmp_path, monkeypatch)
    cfg = yaml.safe_load((p.root / "supermodel.yaml").read_text())
    assert cfg["trust"] == "standard"  # kept through configure
    hooks = json.loads((p.root / ".claude" / "settings.json").read_text())["hooks"]
    assert "guard_bash.py" in hooks["PreToolUse"][0]["hooks"][0]["command"]
    assert "sudo" not in p.check([sys.executable, "-m", "supermodel.cli", "status"]).stdout


def test_agent_freezes_runs_crowns_and_promotes_without_sudo_or_passphrase(tmp_path, monkeypatch):
    p = standard_project(tmp_path, monkeypatch)
    r = agent(p, "freeze")  # suggestions are still unconfirmed
    assert r.returncode == 2 and "--accept-suggestions" in r.stderr
    assert agent(p, "freeze", "--check", "--accept-suggestions").returncode == 0
    assert not (p.root / "eval" / "manifest.json").exists()  # --check never freezes
    r = agent(p, "freeze", "--accept-suggestions")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (p.root / "eval" / "manifest.json").exists() and integrity.pin_path(p.root).exists()
    key = paths.keys_dir() / f"{integrity.project_id(p.root)}.key"
    assert key.exists() and str(key) in r.stdout
    assert p.cli("verify").returncode == 0
    p.check([sys.executable, "-m", "supermodel.cli", "new-experiment", "baseline", "--expected", "a reference"])
    run = p.run("E001")
    assert run.returncode == 0, run.stdout + run.stderr
    assert agent(p, "crown", "E001", "--reason", "baseline").returncode == 0
    r = agent(p, "promote")
    assert "passphrase" not in (r.stdout + r.stderr).lower()
    assert json.loads((p.root / "champion" / "champion.json").read_text())["holdout_reads"] == 1
    r = agent(p, "unfreeze", "--reason", "try another split")
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (p.root / "eval" / "manifest.json").exists()


def ask_reason(fn, *a):
    """Run a guard check; return the approval-prompt reason (Ask), or None if it passed silently."""
    try:
        fn(*a)
    except guards.Ask as exc:
        return str(exc)
    return None


def test_guard_asks_for_modeler_commands_in_standard_and_blocks_in_strict(tmp_path, monkeypatch):
    p = standard_project(tmp_path, monkeypatch)
    for cmd in ("supermodel crown E001 --reason x", "supermodel promote", "supermodel unfreeze --reason x",
                "supermodel freeze --accept-suggestions"):
        assert ask_reason(guards.check_bash, cmd, p.root), cmd
    assert ask_reason(guards.check_bash, "supermodel freeze --check", p.root) is None
    y = p.root / "supermodel.yaml"
    y.write_text(y.read_text().replace("trust: standard", "trust: strict"))
    with pytest.raises(guards.Block, match="own terminal"):
        guards.check_bash("supermodel crown E001 --reason x", p.root)


def test_holdout_keys_are_off_limits_to_the_agent(tmp_path, monkeypatch):
    p = standard_project(tmp_path, monkeypatch)
    key = paths.keys_dir() / "x.key"
    for cmd in (f"cat {key}", "cat ~/.supermodel/keys/x.key", f"cp {key} /tmp/k"):
        with pytest.raises(guards.Block, match="keys"):
            guards.check_bash(cmd, p.root)
    for tool in ("Read", "Write"):
        with pytest.raises(guards.Block):
            guards.check_file_tool(tool, {"file_path": str(key), "content": ""}, p.root)
