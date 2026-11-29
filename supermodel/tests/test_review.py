"""The linked file tree printed after runs, backtests and EDA renders."""
import subprocess
import textwrap

import yaml

from supermodel import review


def _project(tmp_path):
    root = tmp_path / "proj"
    (root / "modeling/steps").mkdir(parents=True)
    (root / "modeling/estimators").mkdir()
    (root / "modeling/model_classes").mkdir()
    (root / "modeling/tests").mkdir()
    (root / "utils").mkdir()
    (root / "modeling/steps/features.py").write_text(textwrap.dedent("""\
        from modeling.registry import register_step

        @register_step("lag_features", contract_params={"cols": ["x"]})
        def lag(df):
            return df

        @register_step
        def bare_step(df):
            return df
        """))
    (root / "modeling/estimators/gbm.py").write_text('\n\n@register_estimator("lightgbm", task_types=("regression",))\nclass G: ...\n')
    (root / "modeling/model_classes/tabular.py").write_text('@register_model_class("tabular")\nclass T: ...\n')
    (root / "modeling/tests/test_x.py").write_text('@register_step("lag_features")\ndef fake(df): ...\n')
    (root / "utils/plotting.py").write_text("def plot(): ...\n")
    exp = root / "experiments/E002-add-lags"
    exp.mkdir(parents=True)
    (exp / "config.yaml").write_text(yaml.safe_dump({
        "parent": "E001", "hypothesis": "lags help",
        "steps": [{"name": "lag_features"}, {"name": "bare_step"}, {"name": "unknown"}],
        "estimator": {"name": "lightgbm", "params": {}}}))
    (exp / "hypothesis.md").write_text("# E002\n")
    (exp / "results.json").write_text("{}")
    return root, exp


def test_registered_components_found_by_source(tmp_path):
    root, _ = _project(tmp_path)
    reg = review.registered_components(root)
    assert reg[("step", "lag_features")] == ("modeling/steps/features.py", 3)  # tests/ are skipped
    assert reg[("step", "bare_step")] == ("modeling/steps/features.py", 7)
    assert reg[("estimator", "lightgbm")] == ("modeling/estimators/gbm.py", 3)


def test_experiment_tree_links_record_and_code(tmp_path):
    root, exp = _project(tmp_path)
    out = review.for_experiment(root, exp)
    abs_root = str(root.resolve())
    assert "## Review E002: where the code lives" in out
    assert f"[config.yaml]({abs_root}/experiments/E002-add-lags/config.yaml)" in out
    assert f"[results.json]({abs_root}/experiments/E002-add-lags/results.json)" in out
    assert "notes.md" not in out  # only files that exist
    assert f"[features.py:3]({abs_root}/modeling/steps/features.py#L3) — step `lag_features`" in out
    assert f"[features.py:7]({abs_root}/modeling/steps/features.py#L7) — step `bare_step`" in out
    assert "estimator `lightgbm`" in out and "model class `tabular`" in out  # implicit default class
    assert "- `modeling/steps/`" in out and "- `experiments/E002-add-lags/`" in out


def test_changed_and_uncommitted_code_is_flagged(tmp_path):
    root, exp = _project(tmp_path)
    git = lambda *a: subprocess.run(["git", *a], cwd=root, check=True, capture_output=True, text=True).stdout  # noqa: E731
    git("init", "-q")
    git("-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "E002-add-lags: lags help")
    commit = git("rev-parse", "--short=7", "HEAD").strip()
    (root / "utils/new_helper.py").write_text("x = 1\n")
    out = review.for_experiment(root, exp, commit=commit)
    assert "step `lag_features`, changed in this run" in out
    assert "new_helper.py](" in out and "uncommitted edits" in out
    other = review.for_experiment(root, exp, commit=None)
    assert "changed in this run" not in other


def test_notebook_tree_links_source_output_and_helpers(tmp_path):
    root, _ = _project(tmp_path)
    (root / "eda").mkdir()
    nb = root / "eda/2026-11-29-lags.py"
    nb.write_text("import marimo\nfrom utils import plotting\nfrom utils.plotting import plot\n")
    (root / "eda/2026-11-29-lags.html").write_text("<html></html>")
    out = review.for_notebook(root, nb, nb.with_suffix(".html"))
    abs_root = str(root.resolve())
    assert f"[2026-11-29-lags.py]({abs_root}/eda/2026-11-29-lags.py)" in out
    assert "[2026-11-29-lags.html](" in out
    assert out.count("[plotting.py](") == 1
