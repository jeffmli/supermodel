"""One-command freeze: confirm suggestions in the terminal, freeze, then install-if-needed and pin."""
import json
import sys

import numpy as np
import pandas as pd

from supermodel import config as C
from supermodel import install, integrity, modeler
from supermodel.testing.project import PASSPHRASE, Project, base_env


def make_project(tmp_path, monkeypatch, name="p"):
    root = tmp_path / name
    root.mkdir()
    p = Project(root, name, base_env(tmp_path / f"anchor-{name}"))
    for k, v in p.env.items():  # in-process checks look in the same sandboxed trust anchor
        if k.startswith("SUPERMODEL_") or k == "CLAUDE_CONFIG_DIR":
            monkeypatch.setenv(k, v)
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    pd.DataFrame({"x": x, "y": 3 * x + rng.normal(0, .1, 300)}).to_csv(root / "rows.csv", index=False)
    p.check([sys.executable, "-m", "supermodel.cli", "init", "--data", "rows.csv", "--target", "y",
             "--task", "regression"])
    return p


FREEZE = [("Type 'freeze'", "freeze"), ("Holdout passphrase", PASSPHRASE), ("Repeat passphrase", PASSPHRASE)]


def test_markers_are_found_and_stripped_without_changing_values(tmp_path, monkeypatch):
    p = make_project(tmp_path, monkeypatch)
    text = (p.root / "supermodel.yaml").read_text()
    found = modeler._suggestions(text)
    assert [s for s, _ in found] == ["split", "holdout", "metric"]
    assert all(reason and not reason.startswith("confirm before freeze") for _, reason in found)
    stripped = modeler._strip_markers(text)
    assert not C.suggested_markers(stripped) and C.parse(stripped) == C.parse(text)


def test_check_reports_ready_with_suggestions_left_for_freeze(tmp_path, monkeypatch):
    p = make_project(tmp_path, monkeypatch)
    out = p.cli("check").stdout
    assert "supermodel.yaml is complete" in out and "split, holdout, metric" in out


def test_freeze_accepts_freezes_installs_and_pins_in_one_run(tmp_path, monkeypatch):
    p = make_project(tmp_path, monkeypatch)
    assert not install.is_installed(p.root)
    rc, log = p.tty(["freeze"], [("Accept these values", "a"), *FREEZE])
    assert rc == 0, log
    assert "why:" in log and "split:" in log
    assert not C.suggested_markers((p.root / "supermodel.yaml").read_text())
    assert (p.root / "eval" / "manifest.json").exists()
    assert integrity.pin_path(p.root).exists() and integrity.verify(p.root) == []
    assert install.is_installed(p.root)
    assert "Confirmed suggested evaluation settings" in (p.root / "memory" / "decisions.md").read_text()
    pinned = json.loads(integrity.pin_path(p.root).read_text())
    assert pinned["reason"] == "initial freeze"


def test_freeze_abort_leaves_everything_unchanged(tmp_path, monkeypatch):
    p = make_project(tmp_path, monkeypatch)
    before = (p.root / "supermodel.yaml").read_text()
    rc, log = p.tty(["freeze"], [("Accept these values", "q")])
    assert rc == 1 and "Not frozen" in log
    assert (p.root / "supermodel.yaml").read_text() == before
    assert not (p.root / "eval" / "manifest.json").exists() and not integrity.pin_path(p.root).exists()


def test_freeze_edit_opens_the_editor_then_continues(tmp_path, monkeypatch):
    p = make_project(tmp_path, monkeypatch)
    editor = tmp_path / "edit.py"
    editor.write_text("import re, sys\np = sys.argv[1]\nt = open(p).read()\n"
                      "t = t.replace('n_folds: 5', 'n_folds: 4')\n"
                      "open(p, 'w').write(re.sub(r' *# suggested:[^\\n]*', '', t))\n")
    p.env["EDITOR"] = f"{sys.executable} {editor}"
    rc, log = p.tty(["freeze"], [("Accept these values", "e"), *FREEZE])
    assert rc == 0, log
    assert C.parse((p.root / "supermodel.yaml").read_text())["split"]["n_folds"] == 4
    assert integrity.pin_path(p.root).exists()


def test_freeze_needs_a_terminal(tmp_path, monkeypatch):
    p = make_project(tmp_path, monkeypatch)
    r = p.cli("freeze")
    assert r.returncode == 2 and "terminal" in r.stderr
    assert C.suggested_markers((p.root / "supermodel.yaml").read_text())


def test_outside_test_mode_the_root_step_is_one_isolated_sudo_call(tmp_path, monkeypatch):
    calls = []
    monkeypatch.delenv("SUPERMODEL_TEST_MODE", raising=False)
    monkeypatch.setattr(modeler.paths, "is_root", lambda: False)
    monkeypatch.setattr(modeler.subprocess, "call", lambda cmd, **kw: calls.append(cmd) or 0)
    assert modeler.install_and_pin(tmp_path, "initial freeze") == 0
    cmd, = calls
    assert cmd[:4] == ["sudo", sys.executable, "-I", "-m"] and cmd[-4:] == ["pin", "--reason", "initial freeze",
                                                                             "--install"]
