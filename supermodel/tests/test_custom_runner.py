"""Custom kind project template: Method registry, evaluator helpers, runner seam.

Custom code runs in fresh subprocesses because `modeling`/`runner`/`eval` names clash with the
supervised template_project already on sys.path in this process.
"""
import copy
import json
import subprocess
import sys

import pytest

from supermodel import scaffold

CFG = {"kind": "custom", "evaluation": {"primary": "goal_error", "direction": "lower", "secondary": []}}
MAN = {"eval_version": 1}

PRELUDE = f"import json, sys\nnan = float('nan')\nCFG = json.loads({json.dumps(json.dumps(CFG))})\nMAN = json.loads({json.dumps(json.dumps(MAN))})\n"


@pytest.fixture(scope="module")
def custom_tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("custom_tree")
    scaffold.copy_template(root, "custom")
    return root


def _run(root, code):
    return subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, %r)\n%s%s" % (str(root), PRELUDE, code)],
                          cwd=root, capture_output=True, text=True)


def run_py(root, code):
    p = _run(root, code)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout.strip().splitlines()[-1])


def run_py_err(root, code):
    p = _run(root, code)
    assert p.returncode != 0, p.stdout
    return p.stderr


GOOD = {"primary": {"name": "goal_error", "value": 0.1, "std": None, "per_unit": [0.1, 0.1]},
        "secondary": {}, "checks": [{"name": "sums", "passed": True, "detail": ""}]}


def test_normalize_accepts_good(custom_tree):
    out = run_py(custom_tree, f"from runner.kind import normalize; print(json.dumps(normalize({GOOD!r}, CFG, MAN)))")
    assert out["direction"] == "lower" and out["eval_version"] == 1 and out["primary"]["std"] is None


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.pop("primary"), "primary"),
    (lambda r: r["primary"].update(value=float("nan")), "finite"),
    (lambda r: r["primary"].update(name="other"), "evaluation.primary"),
    (lambda r: r["primary"].update(std=-1.0), "std"),
    (lambda r: r["checks"].append({"name": "x"}), "checks"),
])
def test_normalize_rejects_malformed(custom_tree, mutate, match):
    raw = copy.deepcopy(GOOD)
    mutate(raw)
    err = run_py_err(custom_tree, f"from runner.kind import normalize; normalize({raw!r}, CFG, MAN)")
    assert "ResultError" in err and match in err


def test_registry_duplicate_and_unknown(custom_tree):
    err = run_py_err(custom_tree, "from modeling.registry import get_method; get_method('nope')")
    assert "method 'nope' is not registered" in err
    err = run_py_err(custom_tree, (
        "from modeling.base import Method\nfrom modeling.registry import register_method\n"
        "@register_method('a')\nclass A(Method):\n    def run(self, i, o, p, s): pass\n"
        "@register_method('a')\nclass B(Method):\n    def run(self, i, o, p, s): pass\n"))
    assert "ValueError" in err and "already registered" in err


def test_skeleton_has_todo_marker(custom_tree):
    assert "SUPERMODEL_TODO" in (custom_tree / "eval" / "evaluate.py").read_text()


def test_helpers_result_shape(custom_tree):
    out = run_py(custom_tree, (
        "from eval.helpers import result, check\n"
        "print(json.dumps(result('goal_error', 0.2, secondary={'m': 1.0}, checks=[check('c', True)])))"))
    assert out["primary"] == {"name": "goal_error", "value": 0.2, "std": None, "per_unit": None}
    assert out["secondary"] == {"m": {"value": 1.0, "std": None}}
    assert out["checks"] == [{"name": "c", "passed": True, "detail": ""}]


def _write_method(root, mod, body):
    (root / "modeling" / "methods" / f"{mod}.py").write_text(
        "from modeling.base import Method\nfrom modeling.registry import register_method\n" + body)


def _exp(root, exp, method):
    d = root / "experiments" / f"{exp}-t"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(f"method:\n  name: {method}\n  params: {{k: 3}}\nseed: 5\n")


def _produce(root, exp, out):
    return subprocess.run([sys.executable, "-m", "runner.kind", "produce", "--config", exp, "--out", str(out)],
                          cwd=root, capture_output=True, text=True)


def test_produce_refuses_empty_outputs(custom_tree, tmp_path):
    _write_method(custom_tree, "m_empty", "@register_method('empty')\nclass E(Method):\n    def run(self, i, o, p, s): pass\n")
    _exp(custom_tree, "E001", "empty")
    out = tmp_path / "out"
    p = _produce(custom_tree, "E001", out)
    assert p.returncode == 1
    err = json.loads((out / "error.json").read_text())
    assert "method wrote no outputs" in err["error"] and "traceback" in err


def test_produce_writes_outputs_and_info(custom_tree, tmp_path):
    _write_method(custom_tree, "m_ok", (
        "@register_method('ok')\nclass K(Method):\n"
        "    def run(self, i, o, p, s):\n        (o / 'x.json').write_text(f'{p[\"k\"]},{s}')\n"))
    _exp(custom_tree, "E002", "ok")
    out = tmp_path / "out2"
    p = _produce(custom_tree, "E002", out)
    assert p.returncode == 0, p.stderr
    assert (out / "outputs" / "x.json").read_text() == "3,5"
    assert json.loads((out / "info.json").read_text())["method"] == "ok"
    assert run_py(custom_tree, "from runner.kind import model_name; print(json.dumps(model_name({'method': {'name': 'ok'}})))") == "ok"


def test_produce_surfaces_broken_config(tmp_path):
    root = tmp_path / "proj"
    scaffold.copy_template(root, "custom")
    _write_method(root, "m_never", "@register_method('never')\nclass N(Method):\n"
                  "    def run(self, i, o, p, s):\n        raise AssertionError('method was called')\n")
    _exp(root, "E001", "never")
    (root / "supermodel.yaml").write_text(
        "project: {id: t}\nkind: custom\nevaluation: {primary: goal_error, direction: sideways}\n")
    out = tmp_path / "out"
    p = _produce(root, "E001", out)
    assert p.returncode == 1
    err = json.loads((out / "error.json").read_text())["error"]
    assert "evaluation.direction" in err and "method was called" not in err
