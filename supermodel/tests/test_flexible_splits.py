"""Flexible folds, strict checks: nine dataset shapes through one fold model and the same checks.

See docs/superpowers/specs/2026-11-27-flexible-splits-design.md.
"""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def bs(template_project):
    from eval import build_splits
    return build_splits


def cfg(split, holdout, target="y", task_type="classification", **task):
    return {"task": {"type": task_type, "target": target, **task}, "split": split, "holdout": holdout}


def folds_of(bs, res):
    return [bs.fold_masks(res.dev, res.fold_plan, k) for k in range(res.fold_plan["n_folds"])]


def built(bs, df, c):
    res = bs.build(df, c)
    bs.check(res, c)
    assert set(res.dev["row_id"]).isdisjoint(res.holdout["row_id"])
    for tr, va in folds_of(bs, res):
        assert tr.any() and va.any() and not (tr & va).any()
    return res


# ------------------------------------------------------------------ the nine shapes
def daily(n=730):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"t": pd.date_range("2023-01-01", periods=n, freq="D"), "x": rng.normal(size=n),
                         "y": (rng.random(n) < .4).astype(int)})


def seasons(n_per=300):
    rng = np.random.default_rng(1)
    parts = []
    for s in (2021, 2022, 2023, 2024, 2025):
        days = pd.date_range(f"{s}-09-01", f"{s + 1}-02-15", freq="D")  # an offseason every spring/summer
        parts.append(pd.DataFrame({"t": np.sort(rng.choice(days, n_per)), "season": s, "x": rng.normal(size=n_per),
                                   "y": (rng.random(n_per) < .3).astype(int)}))
    return pd.concat(parts, ignore_index=True)


def events(n=900):
    rng = np.random.default_rng(2)
    t = pd.Timestamp("2022-01-01") + pd.to_timedelta(np.sort(rng.exponential(1.5, n)).cumsum(), unit="D")
    return pd.DataFrame({"t": t, "x": rng.normal(size=n), "y": (rng.random(n) < .5).astype(int)})


def panel(entities=40, days=120):
    rng = np.random.default_rng(3)
    t = pd.date_range("2024-01-01", periods=days, freq="D")
    df = pd.DataFrame([(e, d) for e in range(entities) for d in t], columns=["entity", "t"])
    df["x"] = rng.normal(size=len(df))
    df["y"] = (rng.random(len(df)) < .5).astype(int)
    return df


def cross_groups(n=800, groups=80):
    rng = np.random.default_rng(4)
    return pd.DataFrame({"g": rng.integers(0, groups, n), "x": rng.normal(size=n),
                         "y": (rng.random(n) < .3).astype(int)})


def rare(n=1000):
    rng = np.random.default_rng(5)
    y = np.zeros(n, int)
    y[rng.choice(n, 25, replace=False)] = 1  # 2.5% positives
    return pd.DataFrame({"x": rng.normal(size=n), "y": y})


def iid(n=600):
    rng = np.random.default_rng(6)
    return pd.DataFrame({"x": rng.normal(size=n), "y": rng.normal(size=n)})


def external(n=600):
    rng = np.random.default_rng(7)
    return pd.DataFrame({"t": pd.date_range("2023-01-01", periods=n, freq="D"), "ext": np.repeat(np.arange(6), n // 6),
                         "x": rng.normal(size=n), "y": (rng.random(n) < .4).astype(int)})


def test_continuous_daily_window_folds_train_only_on_the_past(bs):
    c = cfg({"folds": "window", "size": "60d", "n_folds": 3, "order_by": "t", "gap": "7d"},
            {"by": "window", "size": "90d"})
    res = built(bs, daily(), c)
    assert res.fold_plan["n_folds"] == 3
    for tr, va in folds_of(bs, res):
        assert res.dev.loc[tr, "t"].max() + pd.Timedelta("7D") < res.dev.loc[va, "t"].min()
    assert res.dev["t"].max() + pd.Timedelta("7D") < res.holdout["t"].min()


def test_seasonal_blocks_one_fold_per_season_offseason_ignored(bs):
    c = cfg({"folds": "period", "column": "season", "order_by": "t"}, {"by": "period", "size": 1})
    res = built(bs, seasons(), c)
    assert set(res.holdout["season"]) == {2025}
    assert [f["label"] for f in res.fold_plan["folds"]] == ["2022", "2023", "2024"]
    for (tr, va), s in zip(folds_of(bs, res), (2022, 2023, 2024)):
        assert set(res.dev.loc[va, "season"]) == {s} and res.dev.loc[tr, "season"].max() < s


def test_seasonal_gap_in_periods_and_sliding_window_in_periods(bs):
    c = cfg({"folds": "period", "column": "season", "order_by": "t", "n_folds": 1, "gap": {"periods": 1},
             "train_window": {"periods": 1}}, {"by": "period", "size": 1})
    res = built(bs, seasons(), c)
    assert set(res.holdout["season"]) == {2025} and 2024 not in set(res.dev["season"])  # 2024 is the embargo
    (tr, va), = folds_of(bs, res)
    assert set(res.dev.loc[va, "season"]) == {2023} and set(res.dev.loc[tr, "season"]) == {2021}


def test_irregular_events_row_blocks_with_row_gap_and_sliding_rows(bs):
    c = cfg({"folds": "rows", "size": 0.15, "n_folds": 3, "order_by": "t", "gap": {"rows": 10},
             "train_window": {"rows": 200}}, {"by": "rows", "size": 100})
    res = built(bs, events(), c)
    for tr, va in folds_of(bs, res):
        assert tr.sum() == 200
        between = (res.dev["t"] > res.dev.loc[tr, "t"].max()) & (res.dev["t"] < res.dev.loc[va, "t"].min())
        assert between.sum() >= 10


def test_panel_time_plus_unseen_entities(bs):
    c = cfg({"folds": "window", "size": "20d", "n_folds": 2, "order_by": "t", "keep_apart": "entity"},
            {"by": "window", "size": "20d"})
    df = panel()
    day = (df["t"] - df["t"].min()).dt.days
    df = df[(day >= 3 * df["entity"]) & (day < 3 * df["entity"] + 25)]  # staggered entity lifetimes
    res = built(bs, df, c)
    for tr, va in folds_of(bs, res):
        assert not set(res.dev.loc[tr, "entity"]) & set(res.dev.loc[va, "entity"])
        assert res.dev.loc[tr, "t"].max() < res.dev.loc[va, "t"].min()
    assert res.summary["entities_dev_and_holdout"] == 0


def test_cross_sectional_groups_never_split(bs):
    c = cfg({"folds": "group", "column": "g", "n_folds": 5}, {"by": "group", "size": 0.2})
    res = built(bs, cross_groups(), c)
    assert not set(res.dev["g"]) & set(res.holdout["g"])
    for tr, va in folds_of(bs, res):
        assert not set(res.dev.loc[tr, "g"]) & set(res.dev.loc[va, "g"])


def test_rare_class_stratified_repeated_cv(bs):
    c = cfg({"folds": "random", "stratify": True, "n_folds": 5, "repeats": 2}, {"by": "random", "size": 0.1, "stratify": "y"})
    res = built(bs, rare(), c)
    assert res.fold_plan["n_folds"] == 10
    mem = res.membership
    val_counts = (mem.drop(columns="row_id").to_numpy() == 2).sum(axis=1)
    assert (val_counts == 2).all()  # every dev row validates once per repeat
    for tr, va in folds_of(bs, res):
        assert res.dev.loc[va, "y"].sum() >= 3 and res.dev.loc[tr, "y"].sum() >= 10


def test_iid_rows_random_folds(bs):
    c = cfg({"folds": "random", "n_folds": 4}, {"by": "random", "size": 0.2}, task_type="regression")
    res = built(bs, iid(), c)
    assert len(res.holdout) == 120 and res.fold_plan["n_folds"] == 4


def test_external_folds_expanding_with_order_and_plain_without(bs):
    ordered = cfg({"folds": "column", "column": "ext", "order_by": "t"}, {"by": "period", "column": "ext", "size": 1})
    res = built(bs, external(), ordered)
    for (tr, va), e in zip(folds_of(bs, res), range(1, 5)):
        assert set(res.dev.loc[va, "ext"]) == {e} and res.dev.loc[tr, "ext"].max() < e
    plain = cfg({"folds": "column", "column": "ext"}, {"by": "random", "size": 0.1})
    res = built(bs, external(), plain)
    assert res.fold_plan["n_folds"] == 6  # every other fold trains


LEAKY = '''
import numpy as np

def make_folds(dev, cfg):
    ids = dev.sort_values("t")["row_id"].to_numpy()
    half = len(ids) // 2
    return [(ids[half:], ids[:half])]  # trains on the second half, validates on the first: the future leaks

def honest(dev, cfg):
    ids = dev.sort_values("t")["row_id"].to_numpy()
    return [{"train": ids[: len(ids) // 2], "val": ids[len(ids) // 2:], "label": "second half"}]
'''


def test_leaky_custom_splitter_is_rejected_and_an_honest_one_passes(bs, template_project):
    (template_project / "eval" / "custom_split.py").write_text(LEAKY)
    leaky = cfg({"folds": "custom", "function": "eval.custom_split:make_folds", "order_by": "t"},
                {"by": "window", "size": "60d"})
    with pytest.raises(bs.SplitError, match="future data"):
        bs.check(bs.build(daily(), leaky), leaky)
    honest = cfg({"folds": "custom", "function": "eval.custom_split:honest", "order_by": "t"},
                 {"by": "window", "size": "60d"})
    res = built(bs, daily(), honest)
    assert res.fold_plan["folds"][0]["label"] == "second half"


def test_custom_splitter_must_live_in_eval(bs):
    c = cfg({"folds": "custom", "function": "os:listdir"}, {"by": "random"})
    with pytest.raises(bs.SplitError, match="must live in eval/"):
        bs.build(iid(), c)


# ------------------------------------------------------------------ modifiers, degenerate folds, legacy keys
def test_cutoffs_define_blocks(bs):
    c = cfg({"folds": "cutoffs", "cutoffs": ["2023-07-01", "2023-10-01", "2024-01-01"], "order_by": "t"},
            {"by": "cutoffs", "cutoffs": ["2024-07-01"]})
    res = built(bs, daily(), c)
    assert res.fold_plan["n_folds"] == 3 and res.holdout["t"].min() == pd.Timestamp("2024-07-01")


def test_purged_kfold_trains_both_sides_outside_the_gap(bs):
    c = cfg({"folds": "random", "n_folds": 3, "order_by": "t", "train_on": "both", "gap": "5d"},
            {"by": "window", "size": "60d"})
    with pytest.raises(bs.SplitError, match="no training rows"):  # random blocks span the whole range
        bs.build(daily(), c)
    c = cfg({"folds": "column", "column": "q", "order_by": "t", "train_on": "both", "gap": "5d"},
            {"by": "window", "size": "60d"})
    df = daily()
    df["q"] = df["t"].dt.quarter.astype(str) + df["t"].dt.year.astype(str)
    res = built(bs, df, c)
    tr, va = folds_of(bs, res)[1]
    lo, hi = res.dev.loc[va, "t"].min(), res.dev.loc[va, "t"].max()
    t = res.dev.loc[tr, "t"]
    assert ((t < lo - pd.Timedelta("5D")) | (t > hi + pd.Timedelta("5D"))).all() and (t > hi).any()


@pytest.mark.parametrize("policy", ["error", "drop", "merge"])
def test_short_history_folds_error_or_drop(bs, policy):
    c = cfg({"folds": "window", "size": "30d", "n_folds": 4, "order_by": "t", "min_train": "640d",
             "on_degenerate": policy}, {"by": "window", "size": "30d"})
    if policy == "error":
        with pytest.raises(bs.SplitError, match="on_degenerate"):
            bs.build(daily(), c)
        return
    res = built(bs, daily(), c)  # merge can't add training history, so it drops too
    assert res.summary["removed"] and all("dropped" in r["status"] for r in res.summary["removed"])
    assert "dropped" in bs.format_table(res.summary)


def test_empty_offseason_windows_merge_into_the_next_block(bs):
    c = cfg({"folds": "window", "size": "60d", "n_folds": 6, "order_by": "t", "on_degenerate": "merge"},
            {"by": "period", "column": "season", "size": 1})
    res = built(bs, seasons(), c)
    assert any("merged into" in r["status"] for r in res.summary["removed"])
    assert "merged into" in bs.format_table(res.summary)
    with pytest.raises(bs.SplitError, match="no validation rows"):
        bs.build(seasons(), {**c, "split": {**c["split"], "on_degenerate": "error"}})


def test_errors_say_how_to_fix(bs):
    c = cfg({"folds": "period", "column": "season", "order_by": "t", "n_folds": 9}, {"by": "period", "size": 1})
    with pytest.raises(bs.SplitError, match="allow 1 to"):
        bs.build(seasons(), c)


@pytest.mark.parametrize("legacy,new", [
    ({"policy": "time", "time_col": "t", "val_size": 0.15, "n_folds": 3, "gap": "7d"},
     {"folds": "rows", "size": 0.15, "n_folds": 3, "order_by": "t", "gap": "7d"}),
    ({"policy": "time", "time_col": "t", "period_col": "season"}, {"folds": "period", "column": "season", "order_by": "t"}),
])
def test_legacy_keys_build_the_same_folds(bs, legacy, new):
    df = seasons()
    a = bs.build(df, cfg(legacy, {"method": "last_window", "periods": 1, "period_col": "season"}))
    b = bs.build(df, cfg(new, {"by": "period", "column": "season", "size": 1}))
    pd.testing.assert_frame_equal(a.membership, b.membership)
    assert a.holdout["row_id"].tolist() == b.holdout["row_id"].tolist()


def test_config_accepts_the_new_form():
    from supermodel import config as C
    c = {"project": {"id": "p"}, "data": {"source": "x.csv"}, "task": {"type": "classification", "target": "y"},
         "split": {"folds": "period", "column": "season", "order_by": "t", "gap": {"periods": 1},
                   "on_degenerate": "merge", "keep_apart": "team"},
         "holdout": {"by": "period", "size": 1}, "metric": {"primary": "roc_auc"}}
    C.validate(c, complete=True)
    bad = {**c, "holdout": {"by": "random"}}
    with pytest.raises(C.ConfigError, match="ordered holdout"):
        C.validate(bad, complete=True)


# ------------------------------------------------------------------ suggestions, preview, drift
@pytest.mark.parametrize("shape,task,expect", [
    (seasons, {"type": "classification", "target": "y"}, "one fold per season"),
    (rare, {"type": "classification", "target": "y"}, "random folds (stratified)"),
    (lambda: cross_groups().rename(columns={"g": "user_id"}), {"type": "classification", "target": "y"},
     "groups of user_id"),
    (daily, {"type": "classification", "target": "y", "time_col": "t"}, "calendar windows"),
])
def test_suggestions_follow_the_data_shape_and_all_pass_the_checks(bs, shape, task, expect):
    from supermodel import splits
    found = splits.suggest(shape(), {"task": task}, bs)
    names = [s["name"] for s in found]
    assert expect in names, names
    if "user_id" in expect:
        assert not any(n.startswith("random") for n in names)  # random folds would split an entity
    for s in found:  # every suggestion was built and checked before being shown
        res, err = splits.try_build(bs, shape(), {"task": task, "split": s["split"], "holdout": s["holdout"]})
        assert err is None, (s["name"], err)


def test_drift_warns_when_the_source_grows_past_the_frozen_range(tmp_path):
    import json
    from supermodel import splits
    df = daily()
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "manifest.json").write_text(json.dumps({"source": splits.fingerprint(df.iloc[:600], "t")}))
    warnings = splits.drift_warnings(tmp_path, {}, df)
    assert any("rows" in w for w in warnings) and any("now runs to" in w for w in warnings)
    assert splits.drift_warnings(tmp_path, {}, df.iloc[:600]) == []
