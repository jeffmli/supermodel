"""The project .venv: used automatically for project work, never for root-run steps."""
import os
import sys
from pathlib import Path

import pytest

from supermodel import venv


def fake_project(tmp_path):
    (tmp_path / "supermodel.yaml").write_text("project: {id: t}\nkind: unset\n")
    py = venv.python(tmp_path)
    py.parent.mkdir(parents=True)
    py.symlink_to(sys.executable)
    return tmp_path


def test_root_steps_never_use_the_project_venv(tmp_path, monkeypatch):
    root = fake_project(tmp_path)
    monkeypatch.setenv("SUPERMODEL_TOOL_PYTHON", str(venv.python(root)))  # a venv path must be refused
    monkeypatch.setattr(sys, "executable", str(venv.python(root)))
    with pytest.raises(SystemExit, match="must not use the project's .venv"):
        venv.trusted_python(root)
    monkeypatch.setenv("SUPERMODEL_TOOL_PYTHON", os.path.realpath(sys.base_prefix + "/bin/python3"))
    if Path(os.environ["SUPERMODEL_TOOL_PYTHON"]).exists():
        assert venv.trusted_python(root) == os.environ["SUPERMODEL_TOOL_PYTHON"]


@pytest.mark.parametrize("argv", [["pin", "--reason", "x"], ["--root", ".", "unfreeze", "--reason", "x"],
                                  ["install", "--project", "."]])
def test_root_commands_are_not_reexecuted(tmp_path, monkeypatch, argv):
    root = fake_project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.delenv("SUPERMODEL_IN_VENV", raising=False)
    monkeypatch.setattr(os, "execve", lambda *a: pytest.fail("re-executed a root command"))
    venv.maybe_reexec(argv)


def test_project_commands_reexecute_into_the_venv(tmp_path, monkeypatch):
    root = fake_project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.delenv("SUPERMODEL_IN_VENV", raising=False)
    calls = []
    monkeypatch.setattr(venv.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0})())
    monkeypatch.setattr(os, "execve", lambda path, args, env: calls.append((path, args, env)))
    venv.maybe_reexec(["status"])
    (path, args, env), = calls
    assert path == str(venv.python(root)) and args[-1] == "status" and env["SUPERMODEL_IN_VENV"] == "1"


def test_vscode_settings_are_not_overwritten(tmp_path):
    (tmp_path / ".vscode").mkdir()
    (tmp_path / ".vscode" / "settings.json").write_text('{"python.defaultInterpreterPath": "/mine"}')
    venv._vscode(tmp_path)
    assert "/mine" in (tmp_path / ".vscode" / "settings.json").read_text()
