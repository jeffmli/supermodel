"""Rolling-origin forecasts (split.horizon), declared dependencies, and backtests in status."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml


def series_frame(n_days=200, n_series=2, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    df = pd.DataFrame([(d, f"s{s}") for d in dates for s in range(n_series)], columns=["date", "series"])
    df["sid"] = df["series"].str[1:].astype(int)
    df["sales"] = 100 + 10 * df["sid"] + np.cumsum(rng.normal(0, 3, len(df)))
    return df


def previous_day(df, target="sales"):
    """Each row's actual on the previous day, same series."""
    prev = df.assign(date=df["date"] + pd.Timedelta("1D"))[["series", "date", target]]
    return df.merge(prev, on=["series", "date"], how="left", suffixes=("", "_prev"))[target + "_prev"]


CFG = {"task": {"type": "forecasting", "target": "sales", "time_col": "date", "series_col": "series"},
       "split": {"policy": "time", "time_col": "date", "scheme": "expanding", "n_folds": 2, "val_window": "20d",
                 "gap": "3d", "min_train": "60d", "horizon": "1d"},
       "holdout": {"method": "last_window", "window": "20d"}}
NAIVE = {"model_class": "tabular", "steps": [], "seed": 0,
         "estimator": {"name": "naive_forecast", "params": {"series_col": "sid", "window": 1}}}


def test_rolling_origins_never_overlap(template_project):
    from eval import build_splits as bs
    t = pd.Series(pd.date_range("2024-01-01", periods=30, freq="D").repeat(2))
    forecast = (t >= "2024-01-21").to_numpy()
    blocks = list(bs.rolling_origins(t, forecast, "1d"))
    assert len(blocks) == 10
    for origin, block, hist in blocks:
        assert t[block].min() == origin and t[block].max() < origin + pd.Timedelta("1D")
        assert t[hist].max() < origin and not (block & hist).any()
    assert len(list(bs.rolling_origins(t, forecast, "7d"))) == 2
    with pytest.raises(bs.SplitError, match="horizon"):
        bs.check(bs.build(series_frame(), {**CFG, "split": {**CFG["split"], "horizon": "30d"}}),
                 {**CFG, "split": {**CFG["split"], "horizon": "30d"}})


def test_folds_forecast_each_day_from_the_previous_days_actuals(template_project):
    from eval import build_splits as bs
    from runner.folds import fit_folds
    res = bs.build(series_frame(), CFG)
    bs.check(res, CFG)
    assert res.fold_plan["horizon"] == "1d"
    oof, _ = fit_folds(CFG, NAIVE, res.dev, res.fold_plan)
    merged = oof.merge(res.dev.assign(prev=previous_day(res.dev)), on="row_id")
    # window=1 with the history: day d is forecast as day d-1's actual, never day d's own.
    np.testing.assert_allclose(merged["pred"], merged["prev"])
    static_plan = {k: v for k, v in res.fold_plan.items() if k != "horizon"}
    static, _ = fit_folds(CFG, NAIVE, res.dev, static_plan)
    assert static.groupby("fold")["pred"].nunique().max() <= 2, "without history the forecast is flat per series"


def test_promote_stream_reveals_holdout_actuals_only_after_forecasting(template_project, tmp_path):
    from eval import build_splits as bs
    from runner.train import build_model
    from runner import data as D
    from supermodel import scaffold
    from supermodel.kinds.supervised import kind
    root = tmp_path / "proj"
    root.mkdir()
    scaffold.copy_template(root, "supervised")
    res = bs.build(series_frame(), CFG)
    (root / "eval" / "splits").mkdir(parents=True, exist_ok=True)
    res.dev.to_parquet(root / "eval" / "splits" / "dev.parquet", index=False)
    X, y, meta = D.split_frame(res.dev, CFG)
    build_model(NAIVE, CFG).fit(X, y, meta).save(root / "champion" / "model")
    hold_X, hold_y = res.holdout.drop(columns=["sales"]), res.holdout[["row_id", "sales"]]
    manifest = {"config": CFG, "meta_columns": ["row_id", "date", "series"]}
    cmd = [sys.executable, "-m", "runner.predict", "--model", "champion/model", "--meta-cols", "row_id,date,series",
           "--stream", "--target", "sales"]
    worker = subprocess.Popen(cmd, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    preds, err = kind._stream_holdout(worker, root, manifest, hold_X, hold_y, bs, "1d")
    assert worker.returncode == 0, err.decode()
    full = pd.concat([res.dev.drop(columns=["fold"]), res.holdout], ignore_index=True)
    merged = preds.merge(full.assign(prev=previous_day(full)), on="row_id")
    assert len(merged) == len(res.holdout)
    first = merged["date"] == merged["date"].min()
    np.testing.assert_allclose(merged.loc[~first, "pred"], merged.loc[~first, "prev"])
    # The gap rows were never kept, so the first holdout day falls back to the last dev actual.
    last_dev = res.dev[res.dev["date"] == res.dev["date"].max()].set_index("series")["sales"]
    np.testing.assert_allclose(merged.loc[first, "pred"], merged.loc[first, "series"].map(last_dev))


def test_config_validates_horizon_and_dependencies():
    from supermodel import config as C
    from test_config import cfg as base
    ok = base()
    C.validate(ok, complete=False)
    with pytest.raises(C.ConfigError, match="split.horizon"):
        C.validate({**ok, "split": {**ok["split"], "horizon": "1d"}}, complete=False)  # not a time split
    C.validate({**ok, "dependencies": ["numpy>=1", "torch>=2; python_version < '3'"]}, complete=False)
    for bad in ("torch", ["torch>>2"], [3]):
        with pytest.raises(C.ConfigError, match="dependencies"):
            C.validate({**ok, "dependencies": bad}, complete=False)


def test_missing_dependencies_are_named_with_an_install_command():
    from supermodel import deps
    cfg = {"dependencies": ["numpy>=1", "numpy<1", "surely-not-installed-pkg-xyz>=1", "nope; python_version < '3'"]}
    gone = deps.missing(cfg)
    assert [g.split(" ")[0] for g in gone] == ["numpy<1", "surely-not-installed-pkg-xyz>=1"]
    msg = deps.refusal(cfg)
    assert "uv pip install --python" in msg and sys.executable in msg
    assert "'numpy<1'" in msg and "(installed" not in deps.install_command(gone)
    assert deps.refusal({"dependencies": ["numpy>=1"]}) is None


def test_csv_forecast_backtest_with_horizon_shows_in_status(tmp_path, anchor_env):
    root = tmp_path / "project"
    root.mkdir()
    series_frame(n_days=900).drop(columns=["sid"]).to_csv(root / "sales.csv", index=False)
    cli = [sys.executable, "-m", "supermodel.cli", "--root", str(root)]

    def run(*args, check=True):
        return subprocess.run([*cli, *args], check=check, capture_output=True, text=True)
    run("init", "--data", "sales.csv", "--target", "sales", "--task", "forecasting", "--time-col", "date",
        "--series-col", "series")
    split = {"n_folds": 2, "val_window": "30d", "gap": "1d", "min_train": "180d", "horizon": "1d"}
    out = run("backtest", "--set", json.dumps({"split": split}), "--reason", "next-day forecasts")
    assert "Backtest" not in out.stderr
    rec = json.loads(sorted((root / "experiments/backtests").glob("*/methodology.json"))[-1].read_text())
    assert rec["status"] == "completed" and rec["method"]["split"]["horizon"] == "1d"
    status = run("status").stdout
    assert "Best: none yet" in status
    assert "Backtests (development, unofficial): 1 run." in status and rec["run"] in status

    cfg = yaml.safe_load((root / "supermodel.yaml").read_text())
    cfg["dependencies"] = ["surely-not-installed-pkg-xyz>=1"]
    (root / "supermodel.yaml").write_text(yaml.safe_dump(cfg))
    refused = run("backtest", check=False)
    assert refused.returncode != 0 and "uv pip install" in refused.stderr
    deps = run("deps", check=False)
    assert deps.returncode == 1 and "surely-not-installed-pkg-xyz" in deps.stdout
