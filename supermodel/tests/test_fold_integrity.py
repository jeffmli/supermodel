"""The runner trains on the frozen folds, or nothing runs.

Regression tests for a real incident: freeze refreshed eval/build_splits.py (new fold format, folds in
a side file) but kept an edited runner/data.py that read the old format; training_mask then failed open
("train on every other fold") and season folds trained on future seasons for 13 runs.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from supermodel import scaffold
from supermodel.testing.project import Project, base_env

OLD_READER = (Path(__file__).parent / "fixtures" / "old_runner_data.py").read_text()
MODES = {
    "window": ({"folds": "window", "size": "150d", "n_folds": 3, "order_by": "date"}, {"by": "window", "size": "150d"}),
    "rows": ({"folds": "rows", "size": 0.15, "n_folds": 3, "order_by": "date"}, {"by": "rows", "size": 0.15}),
    "season": ({"folds": "period", "column": "season", "order_by": "date"}, {"by": "period", "column": "season", "size": 1}),
}


def season_frame():
    rng = np.random.default_rng(0)
    parts = []
    for s in (2020, 2021, 2022, 2023, 2024):
        days = pd.date_range(f"{s}-09-01", f"{s + 1}-02-15", freq="D")
        d = np.sort(rng.choice(days, 120))
        x = rng.normal(size=120)
        parts.append(pd.DataFrame({"date": d, "season": s, "x": x, "y": 2 * x + (s - 2020) + rng.normal(0, .1, 120)}))
    return pd.concat(parts, ignore_index=True)


def project(tmp_path, monkeypatch, mode):
    root = tmp_path / f"p-{mode}"
    root.mkdir()
    p = Project(root, root.name, base_env(tmp_path / f"anchor-{mode}"))
    for k, v in p.env.items():
        if k.startswith("SUPERMODEL_") or k == "CLAUDE_CONFIG_DIR":
            monkeypatch.setenv(k, v)
    season_frame().to_csv(root / "rows.csv", index=False)
    p.check([sys.executable, "-m", "supermodel.cli", "init", "--here", "--data", "rows.csv", "--target", "y",
             "--task", "regression", "--time-col", "date", "--trust", "strict"])
    y = root / "supermodel.yaml"
    cfg = yaml.safe_load(y.read_text())
    cfg["split"], cfg["holdout"] = MODES[mode]
    y.write_text(yaml.safe_dump(cfg))  # no '# suggested:' markers left
    return p


def freeze_check(p):
    return p.cli("freeze", stdin=subprocess.DEVNULL)


def set_runner(p, text, recorded_from):
    """Put `text` in runner/data.py, recording `recorded_from` as the template it was copied from."""
    (p.root / "runner" / "data.py").write_text(text)
    rec_path = p.root / scaffold.OVERLAY_RECORD
    rec = json.loads(rec_path.read_text())
    rec["files"]["runner/data.py"] = hashlib.sha256(recorded_from.encode()).hexdigest()
    rec_path.write_text(json.dumps(rec))


@pytest.mark.parametrize("mode", list(MODES))
def test_unedited_runner_reads_the_frozen_folds(tmp_path, monkeypatch, mode):
    p = project(tmp_path, monkeypatch, mode)
    r = freeze_check(p)
    assert r.returncode == 0 and "Ready to freeze" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("mode", list(MODES))
def test_edited_runner_with_a_changed_template_blocks_freeze(tmp_path, monkeypatch, mode):
    p = project(tmp_path, monkeypatch, mode)
    set_runner(p, OLD_READER + "\n# a local edit\n", recorded_from=OLD_READER)
    build_splits_before = (p.root / "eval" / "build_splits.py").read_text()
    r = freeze_check(p)
    assert r.returncode == 2 and "runner/data.py" in r.stderr and "supermodel engine --diff" in r.stderr
    assert (p.root / "eval" / "build_splits.py").read_text() == build_splits_before  # nothing half-updated
    assert "load_plan" in p.cli("engine", "--diff", "runner/data.py").stdout
    assert p.cli("engine").returncode == 1


@pytest.mark.parametrize("mode", list(MODES))
def test_old_fold_reader_with_the_new_writer_is_refused(tmp_path, monkeypatch, mode):
    """The incident exactly: the reader is edited (so not refreshed) and its template record is current."""
    p = project(tmp_path, monkeypatch, mode)
    current = (scaffold.paths.PACKAGE_DIR / "kinds" / "supervised" / "template" / "runner" / "data.py").read_text()
    set_runner(p, OLD_READER, recorded_from=current)
    r = freeze_check(p)
    assert r.returncode == 2 and "runner would not train on these folds" in r.stderr, r.stdout + r.stderr


def test_unedited_old_runner_is_updated_before_freeze(tmp_path, monkeypatch):
    p = project(tmp_path, monkeypatch, "season")
    set_runner(p, OLD_READER, recorded_from=OLD_READER)  # copied from an older supermodel, never edited
    r = freeze_check(p)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "runner/data.py" in r.stdout and "load_plan" in (p.root / "runner" / "data.py").read_text()


def test_merged_engine_file_unblocks_freeze(tmp_path, monkeypatch):
    p = project(tmp_path, monkeypatch, "season")
    current = (scaffold.paths.PACKAGE_DIR / "kinds" / "supervised" / "template" / "runner" / "data.py").read_text()
    set_runner(p, current + "\n# my merged edit\n", recorded_from=OLD_READER)
    assert freeze_check(p).returncode == 2
    assert p.cli("engine", "--merged", "runner/data.py").returncode == 0
    r = freeze_check(p)
    assert r.returncode == 0, r.stdout + r.stderr


# ------------------------------------------------------------------ fail closed, one loader, checks before fit
@pytest.fixture(scope="module")
def bs(template_project):
    from eval import build_splits
    return build_splits


def cfg_for(mode):
    split, holdout = MODES[mode]
    return {"task": {"type": "regression", "target": "y", "time_col": "date"}, "split": split, "holdout": holdout}


@pytest.mark.parametrize("mode", list(MODES))
def test_shuffling_future_targets_never_changes_predictions(bs, mode):
    from sklearn.linear_model import LinearRegression
    c = cfg_for(mode)
    res = bs.build(season_frame(), c)
    dev = res.dev
    for k in range(res.fold_plan["n_folds"]):
        tr, va = bs.fold_masks(dev, res.fold_plan, k)
        X = dev[["x"]].to_numpy()
        before = LinearRegression().fit(X[tr], dev["y"].to_numpy()[tr]).predict(X[va])
        shuffled = dev["y"].to_numpy().copy()
        future = (dev["date"] >= dev.loc[va, "date"].min()).to_numpy()
        shuffled[future] = np.random.default_rng(k).permutation(shuffled[future]) + 1000
        after = LinearRegression().fit(X[tr], shuffled[tr]).predict(X[va])
        np.testing.assert_allclose(before, after)


def test_ordered_plan_without_its_membership_table_fails_closed(bs):
    res = bs.build(season_frame(), cfg_for("season"))
    plan = {k: v for k, v in res.fold_plan.items() if k != "_membership"}
    with pytest.raises(bs.SplitError, match="folds.parquet"):
        bs.training_mask(res.dev, plan, 0)
    legacy_unknown = {"policy": "period", "n_folds": 3, "folds": []}  # no format, unknown rule
    with pytest.raises(bs.SplitError, match="refusing to guess"):
        bs.training_mask(res.dev, legacy_unknown, 0)


def test_loader_checks_format_and_hash(bs, tmp_path):
    res = bs.build(season_frame(), cfg_for("rows"))
    splits = tmp_path / "eval" / "splits"
    splits.mkdir(parents=True)
    bs.save_plan(res.fold_plan, splits)
    assert "_membership" in bs.load_plan(tmp_path)
    m = pd.read_parquet(splits / "folds.parquet")
    m.iloc[0, 1] = 1 if m.iloc[0, 1] != 1 else 2
    m.to_parquet(splits / "folds.parquet", index=False)
    with pytest.raises(bs.SplitError, match="hash"):
        bs.load_plan(tmp_path)
    plan = json.loads((splits / "folds.json").read_text())
    plan["format"] = 99
    (splits / "folds.json").write_text(json.dumps(plan))
    with pytest.raises(bs.SplitError, match="newer"):
        bs.load_plan(tmp_path)


def test_check_before_fit_catches_wrong_counts_and_future_rows(bs):
    res = bs.build(season_frame(), cfg_for("season"))
    dev, plan = res.dev, res.fold_plan
    tr, va = bs.fold_masks(dev, plan, 0)
    bs.check_fold_before_fit(dev, plan, 0, tr, va)
    leaky = tr | (dev["date"] > dev.loc[va, "date"].max()).to_numpy()  # "every other fold"
    with pytest.raises(bs.SplitError, match="n_train"):
        bs.check_fold_before_fit(dev, plan, 0, leaky, va)
    no_counts = {**plan, "folds": [{k: v for k, v in f.items() if k not in ("n_train", "n_val")} for f in plan["folds"]]}
    with pytest.raises(bs.SplitError, match="leakage"):
        bs.check_fold_before_fit(dev, no_counts, 0, leaky, va)


def test_run_verification_rejects_folds_that_differ(bs, tmp_path):
    res = bs.build(season_frame(), cfg_for("season"))
    splits = tmp_path / "eval" / "splits"
    splits.mkdir(parents=True)
    bs.save_plan(res.fold_plan, splits)
    good = [{"n_train": f["n_train"], "n_val": f["n_val"]} for f in res.fold_plan["folds"]]
    bs.verify_fold_info(tmp_path, good)
    bad = [dict(g) for g in good]
    bad[0]["n_train"] += 500
    with pytest.raises(bs.SplitError, match="not scored"):
        bs.verify_fold_info(tmp_path, bad)


def test_training_size_warning(template_project):
    from runner.folds import training_size_warnings
    plan = {"order_by": "date", "train_on": "past", "format": 2, "split": {}, "folds": []}
    assert training_size_warnings(plan, [{"n_train": 11917}, {"n_train": 11851}, {"n_train": 11686}])
    assert not training_size_warnings(plan, [{"n_train": 1000}, {"n_train": 2000}, {"n_train": 3000}])
    assert not training_size_warnings({**plan, "split": {"train_window": "365d"}}, [{"n_train": 5}, {"n_train": 5}])


def test_no_refresh_from_an_uncommitted_package_checkout(tmp_path, monkeypatch):
    src = tmp_path / "pkg"
    (src / "supermodel" / "template").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=src, check=True)
    (src / "supermodel" / "template" / "x.py").write_text("work in progress\n")
    monkeypatch.delenv("SUPERMODEL_TEST_MODE", raising=False)
    monkeypatch.setattr(scaffold.paths, "PACKAGE_DIR", src / "supermodel")
    assert scaffold.package_dirty() == ["supermodel/template/x.py"]
    monkeypatch.setattr(scaffold, "package_dirty", lambda: ["supermodel/template/x.py"])
    assert scaffold.refresh_engine_files(tmp_path) == []
