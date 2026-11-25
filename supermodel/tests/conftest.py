"""Shared fixtures.

* template_project: one copy of the project template on sys.path, for in-process unit and
  contract tests of modeling/, eval/ and runner/ code (with the fakes registered).
* e2e: the scripted end-to-end flow on all four synthetic datasets, run once per session
  in parallel (each project is driven through subprocesses and a pseudo-terminal).
"""
from __future__ import annotations

import os
import shutil
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from supermodel import paths
from supermodel.testing.data import DATASETS


def _chmod_writable(root: Path):
    for p in [root, *root.rglob("*")]:
        try:
            if not p.is_symlink():
                p.chmod(p.stat().st_mode | stat.S_IWUSR)
        except OSError:
            pass


@pytest.fixture(scope="session")
def template_project(tmp_path_factory):
    root = tmp_path_factory.mktemp("template_project")
    from supermodel import scaffold
    scaffold.copy_template(root, "supervised")
    from supermodel.testing.project import FAKES_MODULE
    (root / "modeling" / "estimators" / "testing_fakes.py").write_text(FAKES_MODULE)
    sys.path.insert(0, str(root))
    from modeling import registry
    registry.load_all()
    yield root


@pytest.fixture
def anchor_env(tmp_path, monkeypatch):
    """Point the trust anchor at a temporary directory, in test mode."""
    a = tmp_path / "anchor"
    a.mkdir()
    monkeypatch.setenv("SUPERMODEL_TEST_MODE", "1")
    monkeypatch.setenv("SUPERMODEL_PIN_ROOT", str(a / "pins"))
    monkeypatch.setenv("SUPERMODEL_HOOKS_DIR", str(a / "hooks"))
    monkeypatch.setenv("SUPERMODEL_MANAGED_SETTINGS", str(a / "managed-settings.json"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(a / "claude-config"))
    return a


@pytest.fixture(scope="session")
def e2e(tmp_path_factory):
    from supermodel.testing.project import full_flow
    base = tmp_path_factory.mktemp("e2e")

    def go(d):
        return d, full_flow(base / d, d, with_slow=(d == "synth_classification"))
    with ThreadPoolExecutor(len(DATASETS)) as ex:
        projects = dict(ex.map(go, DATASETS))
    yield projects
    _chmod_writable(base)


@pytest.fixture(scope="session")
def custom_e2e(tmp_path_factory):
    from supermodel.testing.custom_project import custom_flow
    base = tmp_path_factory.mktemp("custom_e2e")

    def go(name):
        return name, custom_flow(base, name, with_holdout=(name == "with_holdout"))
    with ThreadPoolExecutor(2) as ex:
        projects = dict(ex.map(go, ["with_holdout", "no_holdout"]))
    yield projects
    _chmod_writable(base)


def pytest_sessionfinish(session, exitstatus):
    # eval/ folders are made read-only by pin; let pytest clean up its temp dirs.
    base = Path(os.environ.get("PYTEST_DEBUG_TEMPROOT", "/nonexistent"))
    if base.exists():
        _chmod_writable(base)
