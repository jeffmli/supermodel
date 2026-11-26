"""Layer 1: each split policy and its pre-freeze checks (group overlap, embargo, class coverage)."""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def bs(template_project):
    from eval import build_splits
    return build_splits


def frame(n=600, seed=0, groups=60):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"g": rng.integers(0, groups, n), "x": rng.normal(size=n),
                         "y": (rng.random(n) < 0.3).astype(int),
                         "t": pd.date_range("2022-01-01", periods=n, freq="D"),
                         "pf": rng.integers(0, 4, n)})


def cfg(split, holdout, task_type="classification"):
    return {"task": {"type": task_type, "target": "y"}, "split": split, "holdout": holdout}


@pytest.mark.parametrize("split,holdout", [
    ({"policy": "random", "n_folds": 5, "seed": 1}, {"method": "random", "frac": 0.2, "seed": 1}),
    ({"policy": "stratified", "n_folds": 5, "seed": 1, "stratify_col": "y"}, {"method": "stratified", "frac": 0.2, "seed": 1}),
    ({"policy": "group", "n_folds": 5, "group_col": "g"}, {"method": "group", "frac": 0.2, "seed": 1}),
    ({"policy": "stratified_group", "n_folds": 5, "seed": 1, "group_col": "g", "stratify_col": "y"},
     {"method": "stratified_group", "frac": 0.2, "seed": 1}),
    ({"policy": "predefined", "fold_col": "pf"}, {"method": "random", "frac": 0.2, "seed": 1}),
])
def test_policies_build_and_pass_checks(bs, split, holdout):
    c = cfg(split, holdout)
    res = bs.build(frame(), c)
    bs.check(res, c)
    assert set(res.dev["row_id"]).isdisjoint(res.holdout["row_id"])
    assert len(res.dev) + len(res.holdout) == 600
    assert (res.dev["fold"] >= 0).all()
    if split["policy"] in ("group", "stratified_group"):
        assert res.summary["groups_dev_and_holdout"] == 0
        assert res.summary["groups_in_multiple_val_folds"] == 0
    # deterministic: same seed -> same folds
    again = bs.build(frame(), c)
    assert res.dev["fold"].tolist() == again.dev["fold"].tolist()


def test_time_policy_embargo_and_unassigned_rows(bs):
    c = cfg({"policy": "time", "time_col": "t", "scheme": "expanding", "n_folds": 3, "val_window": "60d",
             "gap": "7d", "min_train": "180d"}, {"method": "last_window", "window": "60d"})
    res = bs.build(frame(), c)
    bs.check(res, c)
    dev, plan = res.dev, res.fold_plan
    assert (dev["fold"] == -1).any(), "earliest rows have no validation fold under time"
    assert dev["t"].max() + pd.Timedelta("7D") < res.holdout["t"].min()
    for k in range(3):
        tr = dev[bs.training_mask(dev, plan, k)]
        va = dev[dev["fold"] == k]
        assert tr["t"].max() + pd.Timedelta("7D") < va["t"].min()


def test_sliding_scheme_bounds_training_window(bs):
    c = cfg({"policy": "time", "time_col": "t", "scheme": "sliding", "n_folds": 2, "val_window": "60d",
             "gap": "0d", "min_train": "120d"}, {"method": "last_window", "window": "30d"})
    res = bs.build(frame(), c)
    bs.check(res, c)
    for k in range(2):
        tr = res.dev[bs.training_mask(res.dev, res.fold_plan, k)]
        assert tr["t"].max() - tr["t"].min() < pd.Timedelta("120D")


def test_time_min_train_too_long_names_field(bs):
    c = cfg({"policy": "time", "time_col": "t", "scheme": "expanding", "n_folds": 3, "val_window": "120d",
             "gap": "7d", "min_train": "400d"}, {"method": "last_window", "window": "60d"})
    with pytest.raises(bs.SplitError, match="split.min_train"):
        bs.build(frame(), c)


def test_gap_shorter_than_feature_lag_fails(bs):
    c = cfg({"policy": "time", "time_col": "t", "scheme": "expanding", "n_folds": 3, "val_window": "60d",
             "gap": "3d", "min_train": "120d", "max_feature_lag": "14d"}, {"method": "last_window", "window": "60d"})
    res = bs.build(frame(), c)
    with pytest.raises(bs.SplitError, match="split.gap"):
        bs.check(res, c)


def test_group_overlap_between_dev_and_holdout_detected(bs):
    c = cfg({"policy": "group", "n_folds": 5, "group_col": "g"}, {"method": "group", "frac": 0.2, "seed": 1})
    res = bs.build(frame(), c)
    leaked = res.holdout.iloc[:1].copy()
    leaked["g"] = res.dev["g"].iloc[0]
    res.holdout = pd.concat([res.holdout, leaked])
    with pytest.raises(bs.SplitError, match="both dev and holdout"):
        bs.check(res, c)


def test_group_in_two_validation_folds_detected(bs):
    c = cfg({"policy": "group", "n_folds": 5, "group_col": "g"}, {"method": "group", "frac": 0.2, "seed": 1})
    res = bs.build(frame(), c)
    g0 = res.dev["g"].iloc[0]
    rows = res.dev.index[res.dev["g"] == g0]
    res.dev.loc[rows[0], "fold"] = (res.dev.loc[rows[0], "fold"] + 1) % 5
    with pytest.raises(bs.SplitError, match="more than one validation fold"):
        bs.check(res, c)


def test_class_missing_from_a_training_fold_fails(bs):
    df = frame()
    df["y"] = 0
    df.loc[df.index[:3], "y"] = 1  # 3 positives: a predefined fold will hold them all
    df["pf"] = 0
    df.loc[df.index[:200], "pf"] = 1
    df.loc[df.index[200:400], "pf"] = 2
    c = cfg({"policy": "predefined", "fold_col": "pf"}, {"method": "random", "frac": 0.05, "seed": 3})
    res = bs.build(df, c)
    if not (res.holdout["y"] == 1).any() and not (res.dev["y"] == 1).any():
        pytest.skip("positives landed nowhere")
    with pytest.raises(bs.SplitError, match="missing classes"):
        bs.check(res, c)


def test_continuous_stratify_needs_n_bins(bs):
    df = frame()
    df["y"] = np.random.default_rng(0).normal(size=len(df))
    c = cfg({"policy": "stratified", "n_folds": 5, "seed": 1, "stratify_col": "y"},
            {"method": "random", "frac": 0.2, "seed": 1}, task_type="regression")
    with pytest.raises(bs.SplitError, match="n_bins"):
        bs.build(df, c)
    c["split"]["n_bins"] = 5
    bs.check(bs.build(df, c), c)


def test_reserved_columns_rejected(bs):
    df = frame()
    df["row_id"] = 1
    with pytest.raises(bs.SplitError, match="reserved"):
        bs.build(df, cfg({"policy": "random", "n_folds": 5, "seed": 1}, {"method": "random", "frac": 0.2, "seed": 1}))


def test_csv_time_column_is_parsed(bs, tmp_path):
    """CSV text dates load as object (pandas 2) or str (pandas 3); both must parse so day-based
    durations work. A numeric time index stays numeric."""
    path = tmp_path / "rows.csv"
    frame().to_csv(path, index=False)
    raw = bs.load_source(path)
    assert not pd.api.types.is_datetime64_any_dtype(raw["t"]), "fixture should load dates as text"
    c = cfg({"policy": "time", "time_col": "t", "scheme": "expanding", "n_folds": 3, "val_window": "60d",
             "gap": "7d", "min_train": "180d"}, {"method": "last_window", "window": "60d"})
    res = bs.build(raw, c)
    bs.check(res, c)
    assert pd.api.types.is_datetime64_any_dtype(res.dev["t"])
    assert sorted(res.dev.loc[res.dev["fold"] >= 0, "fold"].unique()) == [0, 1, 2]
    numeric = frame().assign(t=np.arange(600))
    n_cfg = cfg({"policy": "time", "time_col": "t", "scheme": "expanding", "n_folds": 3, "val_window": 60,
                 "gap": 7, "min_train": 180}, {"method": "last_window", "window": 60})
    assert pd.api.types.is_integer_dtype(bs.build(numeric, n_cfg).dev["t"])


def test_profile_recognizes_csv_dates(tmp_path):
    from supermodel import profile
    path = tmp_path / "rows.csv"
    frame().rename(columns={"t": "date"}).to_csv(path, index=False)
    prof = profile.schema_profile(path, "y")
    assert prof["time_columns"] == ["date"]
