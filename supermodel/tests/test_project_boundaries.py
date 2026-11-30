"""A Supermodel project governs its own repo and nothing else.

Regression tests for a real incident: `/init-project` ran in ~/Desktop, the stray supermodel.yaml
made every repo on the Desktop look like part of that project, and its guards blocked plain reads
in unrelated repos (`sed -n 1,80p template/runner/run.py` in the supermodel source checkout).
"""
import subprocess
from pathlib import Path

import pytest

from supermodel import guards, install, paths, scaffold


def _git_init(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=d, check=True)
    return d


def test_root_search_stops_at_a_repo_boundary(tmp_path):
    (tmp_path / "supermodel.yaml").write_text("kind: unset\n")
    other = _git_init(tmp_path / "unrelated-repo")
    (other / "src").mkdir()
    assert paths.find_project_root(other / "src") is None
    assert paths.find_project_root(other) is None
    # inside the project itself (no nested repo in between) the root is still found
    (tmp_path / "eval").mkdir()
    assert paths.find_project_root(tmp_path / "eval") == tmp_path.resolve()


def test_project_that_is_its_own_repo_is_found_from_subfolders(tmp_path):
    proj = _git_init(tmp_path / "proj")
    (proj / "supermodel.yaml").write_text("kind: unset\n")
    (proj / "modeling" / "steps").mkdir(parents=True)
    assert paths.find_project_root(proj / "modeling" / "steps") == proj.resolve()


def test_guards_ignore_an_unrelated_repo_under_a_stray_project(tmp_path):
    (tmp_path / "supermodel.yaml").write_text("kind: unset\n")
    other = _git_init(tmp_path / "unrelated-repo")
    guards.check_bash("python runner/run.py E001", other)  # not a project: nothing to check
    guards.check_bash("sed -n 1,80p template/runner/run.py", other)


@pytest.mark.parametrize("command,blocked", [
    ("SUPER" "MODEL_PIN_ROOT=/x supermodel status", True),
    ("export SUPER" "MODEL_TEST_MODE=1", True),
    ("SUPER" "MODEL_UPDATE_SNAPSHOTSX=1 pytest", True),  # only the exact name is allowed
    ("SUPER" "MODEL_UPDATE_SNAPSHOTS=1 supermodel selftest", False),  # the documented dev workflow
])
def test_only_anchor_variables_are_blocked(command, blocked):
    assert bool(guards.ENV_OVERRIDE.search(command)) is blocked


def test_key_and_anchor_checks_apply_outside_any_project(tmp_path):
    with pytest.raises(guards.Block):
        guards.check_bash("SUPERMODEL_PIN_ROOT=/tmp/x supermodel status", tmp_path)
    with pytest.raises(guards.Block):
        guards.check_bash("cat ~/.supermodel/keys/x", tmp_path)


@pytest.mark.parametrize("command", [
    "python runner/run.py E001",
    "./runner/run.py E001",
    "FOO=1 python runner/run.py E001",
    "time python3 runner/run.py E001",
    "cd proj && .venv/bin/python runner/run.py E001",
    "python -m runner.run E001",
    "sed -i '' 's/x/y/' runner/run.py",
])
def test_running_the_runner_is_detected(command):
    assert guards.runs_runner(command), command


@pytest.mark.parametrize("command", [
    "cat runner/run.py",
    "sed -n 1,80p template/runner/run.py",
    "grep -n verify runner/run.py",
    "git diff runner/run.py",
    "head -40 runner/run.py | less",
    "supermodel status",
])
def test_reading_the_runner_is_not_a_run(command):
    assert not guards.runs_runner(command), command


@pytest.mark.parametrize("where", ["home", "desktop", "repos"])
def test_init_refuses_folders_that_hold_other_work(tmp_path, monkeypatch, where):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    if where == "home":
        root = home
    elif where == "desktop":
        root = home / "Desktop"
        root.mkdir()
    else:
        root = home / "stuff"
        _git_init(root / "some-repo")
    with pytest.raises(scaffold.InitRefused):
        scaffold.init_blank(root, project_id="x", git_init=False)
    with pytest.raises(scaffold.InitRefused):
        scaffold.init_project(root, project_id="x", git_init=False)
    assert not (root / "supermodel.yaml").exists()


def test_init_in_a_subfolder_of_desktop_works(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "Desktop").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    root = home / "Desktop" / "churn"
    root.mkdir()
    scaffold.init_blank(root, project_id="x", git_init=False)
    assert (root / "supermodel.yaml").exists()


LEGACY_POLICY = {
    "allowManagedHooksOnly": True,
    "permissions": {"deny": ["Bash(sudo:*)", "Edit(.claude/**)", "Write(eval/**)",
                             "Edit(//Users/x/nfl/eval/**)", "Read(//Users/x/nfl/champion/holdout_*)"]},
    "hooks": {
        "SessionStart": [{"hooks": [{"type": "command", "command": "/usr/local/share/supermodel/hooks/session_start.py"}]}],
        "PreToolUse": [
            {"matcher": "Bash", "hooks": [{"type": "command", "command": "/usr/local/share/supermodel/hooks/guard_bash.py"}]},
            {"matcher": "Write|Edit|MultiEdit|NotebookEdit|Read",
             "hooks": [{"type": "command", "command": "/usr/local/share/supermodel/hooks/guard_write.py"}]}],
        "Stop": [{"hooks": [{"type": "command", "command": "/usr/local/share/supermodel/hooks/session_end.py"}]}],
    },
}


def test_legacy_policy_is_detected_and_removed_whole(anchor_env):
    import json
    msp = paths.managed_settings_path()
    msp.write_text(json.dumps(LEGACY_POLICY))
    assert install.legacy_machine_policy() == msp
    assert install.remove_machine_policy() == 0
    assert not msp.exists()  # held only Supermodel's entries
    assert install.legacy_machine_policy() is None
    assert install.remove_machine_policy() == 0  # idempotent


def test_legacy_policy_removal_keeps_an_admins_own_settings():
    other_hook = {"type": "command", "command": "/opt/corp/audit.sh"}
    policy = {**LEGACY_POLICY, "model": "corp-default",
              "permissions": {"deny": LEGACY_POLICY["permissions"]["deny"] + ["Bash(curl:*)"]},
              "hooks": {**LEGACY_POLICY["hooks"], "PostToolUse": [{"hooks": [other_hook]}]}}
    rest = install.strip_machine_policy(policy)
    assert rest["model"] == "corp-default"
    assert rest["permissions"] == {"deny": ["Bash(curl:*)"]}
    assert rest["hooks"] == {"PostToolUse": [{"hooks": [other_hook]}]}
    assert rest["allowManagedHooksOnly"] is True  # other managed hooks remain: the admin's call
    only_ours = install.strip_machine_policy({**LEGACY_POLICY, "model": "m"})
    assert only_ours == {"model": "m"}  # no managed hooks left, so allowManagedHooksOnly goes too


def test_every_command_warns_while_the_legacy_policy_is_there(anchor_env, tmp_path, capsys):
    import json
    from supermodel import cli
    paths.managed_settings_path().write_text(json.dumps(LEGACY_POLICY))
    cli._warn_legacy_machine_policy(["status"])
    assert "remove-machine-policy" in capsys.readouterr().err
    cli._warn_legacy_machine_policy(["remove-machine-policy"])
    assert capsys.readouterr().err == ""


def test_install_needs_a_project_and_writes_nothing_machine_wide(anchor_env, tmp_path):
    assert install.install(None) == 2
    root = tmp_path / "proj"
    root.mkdir()
    scaffold.init_blank(root, project_id="scoped", git_init=False)
    assert install.install(root) == 0
    assert not paths.managed_settings_path().exists()
    assert install.is_installed(root)


def test_init_needs_a_name_or_here(tmp_path, anchor_env):
    import sys
    cli = [sys.executable, "-m", "supermodel.cli"]
    r = subprocess.run([*cli, "init", "--no-venv"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 2 and "needs a project name" in r.stderr and "--here" in r.stderr
    assert not (tmp_path / "supermodel.yaml").exists()
    r = subprocess.run([*cli, "init", "x", "--here", "--no-venv"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 2 and "not both" in r.stderr
    r = subprocess.run([*cli, "init", "churn", "--no-venv"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "churn" / "supermodel.yaml").exists() and not (tmp_path / "supermodel.yaml").exists()
    here = tmp_path / "here"
    here.mkdir()
    r = subprocess.run([*cli, "init", "--here", "--no-venv"], cwd=here, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (here / "supermodel.yaml").exists()
