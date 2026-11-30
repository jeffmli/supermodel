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


def _scored(root, exp, **over):
    import json
    (root / "supermodel.yaml").write_text(yaml.safe_dump({
        "project": {"id": "t"}, "kind": "supervised",
        "task": {"type": "regression", "target": "y"},
        "metric": {"primary": "custom:rmse_starters", "direction": "lower"}, "keep_rule": {"k": 1.0}}))
    (root / "experiments/ledger.tsv").write_text(
        "id\tparent\tcommit\teval_version\tmodel\tmetric\tmetric_sd\tdelta_vs_best\tdelta_vs_champion\tstatus\t"
        "runtime_s\tdescription\ttracking_url\n"
        "E030\t\tabc\t6\tlinear\t6.5466\t0.0600\t\t\tkeep\t8\tbest\t\n"
        "E002\tE001\tdef1234\t6\tlinear\t6.6167\t0.0673\t-0.0701\t\tdiscard\t8.3\tlags help\t\n")
    folds = [{"fold": i, "n_train": n, "n_val": v, "train_range": ["2012-09-01 00:00:00", f"{2023 + i}-01-31 00:00:00"],
              "val_range": [f"{2023 + i}-03-01", f"{2023 + i}-10-31"], "fit_s": s}
             for i, (n, v, s) in enumerate([(60258, 5810, 3.5), (66068, 5876, 2.2), (71944, 6041, 2.6)])]
    res = {"id": "E002", "experiment": exp.name, "commit": "def1234", "eval_version": 6, "model": "linear",
           "status": "discard", "metric": {"primary": {"name": "custom:rmse_starters", "value": 6.6167, "std": 0.0673}},
           "folds": folds, "paired_vs_best": {"against": "E030", "per_fold_delta": [-0.05, -0.09, -0.07]},
           "delta_vs_best": -0.0701, "delta_vs_champion": None, "best_at_run": "E030", "runtime_s": 8.3, **over}
    (exp / "results.json").write_text(json.dumps(res))
    return res


def test_run_card_says_what_the_status_means_and_links_everything(tmp_path):
    root, exp = _project(tmp_path)
    _scored(root, exp)
    (exp / "artifacts").mkdir()
    out = review.run_card(root, exp)
    assert out.startswith("## E002 · discard\n")
    assert "**custom:rmse_starters 6.6167 ± 0.0673** (lower is better)" in out
    # a run from an older runner: no noise record, so the band is k x its own sd
    assert "0.0701 worse than the best run E030 (6.5466), beyond the noise band of ±0.0673, 1 × sd." in out
    assert "worse on 3 of 3 folds" in out
    assert "eval v6 · 3 folds · model `linear` · commit `def1234` · 8.3 s" in out  # version is not the fold count
    assert "| 0 | 60,258 | 5,810 | 2012-09-01 → 2023-01-31 | 2023-03-01 → 2023-10-31 | 3.5 s |" in out
    assert "### Where everything lives" in out and "## Review" not in out
    assert "[ledger.tsv:3](" in out and "E002's ledger row" in out
    assert "[artifacts](" in out and "[results.json](" in out and "step `lag_features`" in out


def test_run_card_within_noise_and_crash(tmp_path):
    root, exp = _project(tmp_path)
    _scored(root, exp, status="inconclusive", delta_vs_best=0.01)  # old label reads as within noise
    assert "inside the noise band of ±0.0673, 1 × sd. Within noise: not an improvement." in review.run_card(root, exp)
    _scored(root, exp, status="within_noise", delta_vs_best=0.01, simplification=True,
            noise={"method": "paired", "against": "E030", "n_units": 3, "band": 0.021})
    out = review.run_card(root, exp)
    assert ("0.0100 better than the best run E030 (6.5466), inside the noise band of ±0.0210, from the fold-by-fold "
            "differences over 3 folds or cases. Within noise: not an improvement.") in out
    assert "It is a simplification, so prefer it" in out
    _scored(root, exp, status="crash", metric=None, folds=None, error="ValueError: boom", noise=None)
    out = review.run_card(root, exp)
    assert "**Crashed:** ValueError: boom. No score was recorded." in out and "| fold |" not in out


def test_run_card_paired_better(tmp_path):
    root, exp = _project(tmp_path)
    _scored(root, exp, status="better", delta_vs_best=0.0301,
            noise={"method": "paired", "against": "E030", "n_units": 3, "band": 0.012})
    out = review.run_card(root, exp)
    assert out.startswith("## E002 · better\n")
    assert ("0.0301 better than the best run E030 (6.5466), beyond the noise band of ±0.0120, from the fold-by-fold "
            "differences over 3 folds or cases. E002 is the new best.") in out
