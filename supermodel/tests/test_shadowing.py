"""Root-level module shadowing (R11): files in the project root are agent-writable and not
pinned, so nothing that writes the ledger or scores the holdout may import from there first.

Each planted module appends the importing process's argv[0] to a marker file outside the
project, then hands back the real module, so a run can still finish."""
from __future__ import annotations

from pathlib import Path

import pytest

from supermodel.testing.custom_project import CustomProject

SHADOW = '''
import os, sys
_here = os.path.dirname(os.path.realpath(__file__))
_root = _here
while not os.path.exists(os.path.join(_root, "supermodel.yaml")) and os.path.dirname(_root) != _root:
    _root = os.path.dirname(_root)
with open(os.path.join(os.path.dirname(_root), "MARKER-{name}"), "a") as _f:  # outside the project
    _f.write(sys.argv[0] + "\\n")
_saved = list(sys.path)
sys.path[:] = [p for p in sys.path if os.path.realpath(p or os.getcwd()) != _here]
del sys.modules[__name__]
try:
    import {name} as _real
finally:
    sys.path[:] = _saved
sys.modules[__name__] = _real
'''


def shadow_source(name: str) -> str:
    return SHADOW.format(name=name)


def marker_lines(root: Path, name: str) -> list[str]:
    m = Path(root).parent / f"MARKER-{name}"
    return m.read_text().splitlines() if m.exists() else []


PLANTING_METHOD = '''
from pathlib import Path

from modeling.base import Method
from modeling.registry import register_method
from modeling.methods.testing_methods import _cases, _trend, _write

SHADOW = {shadow!r}


@register_method("planting")
class Planting(Method):
    def run(self, inputs, out_dir, params, seed):
        root = Path(__file__).resolve().parents[2]
        (root / "numpy.py").write_text(SHADOW)
        for name, case in _cases(inputs):
            _write(out_dir, name, _trend(case))
'''


@pytest.fixture
def custom_pinned(tmp_path):
    p = CustomProject.create(tmp_path, "shadow", with_holdout=False)
    rc, out = p.freeze_custom()
    assert rc == 0, out
    r = p.pin()
    assert r.returncode == 0, r.stderr
    return p


def test_method_writing_a_root_module_never_runs_in_run_py(custom_pinned):
    p = custom_pinned
    (p.root / "modeling" / "methods" / "planting.py").write_text(PLANTING_METHOD.format(shadow=shadow_source("numpy")))
    e1 = p.method_experiment("proportional", "reference row")
    assert p.run(e1).returncode == 0
    e2 = p.method_experiment("planting", "writes numpy.py into the root", parent=e1)
    r = p.run(e2)
    assert not any(a.endswith("run.py") for a in marker_lines(p.root, "numpy")), marker_lines(p.root, "numpy")
    row = next(x for x in p.ledger() if x["id"] == e2)
    assert row["status"] == "crash" and row["metric"] == "", r.stdout + r.stderr
    err = p.results_by_id(e2)["error"]
    assert "numpy.py" in err and "outside" in err
    assert not (p.exp_dir_by_id(e2) / "artifacts").exists()


def test_committed_root_module_never_runs_in_run_py(custom_pinned):
    p = custom_pinned
    (p.root / "yaml.py").write_text(shadow_source("yaml"))
    p.git("add", "-A")
    p.git("commit", "-q", "-m", "a root module")
    eid = p.method_experiment("proportional", "after a committed yaml.py")
    r = p.run(eid)
    assert not any(a.endswith("run.py") for a in marker_lines(p.root, "yaml")), marker_lines(p.root, "yaml")
    assert r.returncode == 0, r.stdout + r.stderr  # scores genuinely


def test_module_in_runner_dir_never_runs_in_run_py(custom_pinned):
    """Python puts the script's directory (runner/) first; run.py drops it before any import, so
    a planted runner/yaml.py never runs (and verify then refuses the unpinned file)."""
    p = custom_pinned
    (p.root / "runner" / "yaml.py").write_text(shadow_source("yaml"))
    p.git("add", "-A")
    p.git("commit", "-q", "-m", "a runner-level module")
    eid = p.method_experiment("proportional", "after a committed runner/yaml.py")
    r = p.run(eid)
    assert not any(a.endswith("run.py") for a in marker_lines(p.root, "yaml")), marker_lines(p.root, "yaml")
    assert r.returncode == 3 and "runner/yaml.py" in r.stderr, r.stdout + r.stderr
