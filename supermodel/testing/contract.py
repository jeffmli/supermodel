"""The generic contract test, run over every registered step, estimator and model class.

Checks: output shape and index alignment, determinism with a fixed seed, save -> load
gives identical predictions, fit does not mutate its input, no file I/O during fit or
predict, and early-stopping eval rows come only from training rows.

Model classes pick their case with the `contract_case` class attribute: "tabular" (the
default: mixed-type columns through ordinal_encode + impute_median and an estimator) or
"forecasting" (series rows predicted one day at a time with a rolling History, as under
split.horizon). `contract_config` overrides the experiment config the case builds.
"""
from __future__ import annotations

import builtins
import contextlib
import copy
import io
import pathlib
import pickle
import tempfile

import numpy as np
import pandas as pd


class IOGuardError(AssertionError):
    pass


def _library_path(arg) -> bool:
    """Reads inside the Python installation (lazy imports, package metadata) are allowed."""
    import os
    import sys
    try:
        p = os.path.realpath(os.fspath(arg))
    except TypeError:
        return False
    roots = {os.path.realpath(r) for r in (sys.prefix, sys.base_prefix, sys.exec_prefix)}
    if any(p.startswith(r + os.sep) for r in roots):
        return True
    # Package metadata of editable installs lives beside the source (importlib.metadata entry points).
    return os.path.basename(os.path.dirname(p)).endswith((".dist-info", ".egg-info"))


@contextlib.contextmanager
def no_file_io():
    """Patch the common file-reading entry points; any read outside the Python
    installation raises IOGuardError."""
    patches = [(builtins, "open"), (io, "open"), (pathlib.Path, "open"), (pathlib.Path, "read_text"),
               (pathlib.Path, "read_bytes"), (pd, "read_csv"), (pd, "read_parquet"), (pd, "read_pickle"),
               (pd, "read_json"), (pd, "read_excel"), (np, "load"), (np, "loadtxt"), (np, "genfromtxt")]
    saved = [(obj, name, getattr(obj, name)) for obj, name in patches]

    def make(orig):
        def guarded(*a, **k):
            if a and _library_path(a[0]):
                return orig(*a, **k)
            raise IOGuardError(f"file I/O during fit/predict: {a[:1]}")
        return guarded
    try:
        for obj, name, orig in saved:
            setattr(obj, name, make(orig))
        yield
    finally:
        for obj, name, orig in saved:
            setattr(obj, name, orig)


def contract_frame(task_type: str, n: int = 240, seed: int = 0, numeric_only: bool = False):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"n{i}": rng.normal(size=n) for i in range(5)})
    X["n1"] = X["n1"].abs()
    if not numeric_only:
        X.loc[rng.random(n) < 0.05, "n2"] = np.nan
        X["cat"] = rng.choice(["a", "b", "c", "d"], n)
        X["d"] = pd.date_range("2024-01-01", periods=n, freq="D").astype(str)
    X.index = pd.Index(np.arange(1000, 1000 + n), name="row_id")
    signal = X["n0"].to_numpy() - 0.5 * X["n3"].to_numpy()
    if task_type == "classification":
        y = pd.Series((signal + rng.normal(0, 0.5, n) > 0).astype(int), index=X.index)
    elif task_type == "ranking":
        y = pd.Series(np.clip(np.round(signal + 1.5), 0, 3).astype(int), index=X.index)
    else:
        y = pd.Series(signal + rng.normal(0, 0.1, n), index=X.index)
    meta = pd.DataFrame({"row_id": X.index.to_numpy(), "grp": np.arange(n) // 4,
                         "t": pd.date_range("2024-01-01", periods=n, freq="D")}, index=X.index)
    return X, y, meta


def contract_series_frame(n_series: int = 3, n_days: int = 120, seed: int = 0):
    """Daily rows for a few series, sorted by date: X has the series id and day of week,
    meta has row_id, series id and date."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = pd.DataFrame([(d, f"s{s}") for d in dates for s in range(n_series)], columns=["date", "series_id"])
    level = rows["series_id"].str[1:].astype(int).to_numpy() * 10.0 + 50
    weekly = 3 * np.sin(2 * np.pi * rows["date"].dt.day_of_week.to_numpy() / 7)
    idx = pd.Index(np.arange(5000, 5000 + len(rows)), name="row_id")
    X = pd.DataFrame({"series_id": rows["series_id"].to_numpy(), "dow": rows["date"].dt.day_of_week.to_numpy()},
                     index=idx)
    y = pd.Series(level + weekly + rng.normal(0, 1, len(rows)), index=idx)
    meta = pd.DataFrame({"row_id": idx.to_numpy(), "series_id": X["series_id"].to_numpy(),
                         "date": rows["date"].to_numpy()}, index=idx)
    return X, y, meta


def _frames_equal(a, b):
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b)
    elif isinstance(a, pd.Series):
        pd.testing.assert_series_equal(a, b)
    else:
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ------------------------------------------------------------------ steps
def check_step(registry, name: str) -> None:
    from modeling.base import FunctionStep
    entry = registry.STEPS[name]
    params = entry.get("contract_params") or {}
    X, y, _ = contract_frame("regression")
    step = registry.make_step({"name": name, "params": params}, seed=0)
    X0 = X.copy()
    with no_file_io():
        (step.fit(X, y) if not isinstance(step, FunctionStep) else step.fit(X))
        out = step.transform(X)
    pd.testing.assert_frame_equal(X, X0, obj="input frame after fit (fit must not mutate it)")
    assert isinstance(out, pd.DataFrame), f"step {name} must return a DataFrame"
    assert len(out) == len(X) and out.index.equals(X.index), f"step {name} must keep rows and their index"
    step2 = registry.make_step({"name": name, "params": params}, seed=0)
    step2.fit(X, y)
    _frames_equal(out, step2.transform(X))  # deterministic
    restored = pickle.loads(pickle.dumps(step))
    _frames_equal(out, restored.transform(X))  # save -> load identical
    assert "target" not in out.columns


# ------------------------------------------------------------------ estimators / model classes
def _model(registry, est_name: str, task_type: str, es: bool):
    from modeling.base import InnerSplitSpec
    entry = registry.ESTIMATORS[est_name]
    est = {"name": est_name, "params": dict(entry.get("contract_params") or {})}
    if es:
        est["early_stopping"] = {"inner_frac": 0.2, "patience": 5, "refit": True, "scale_iterations": True}
    cfg = {"model_class": "tabular", "steps": [{"name": "ordinal_encode"}, {"name": "impute_median"}],
           "estimator": est, "seed": 7}
    return registry.build(cfg, task_type=task_type, inner_split=InnerSplitSpec(policy="random"))


def _predict(model, X, meta):
    if model.task_type == "classification":
        return model.predict_proba(X, meta)
    return model.predict(X, meta)


def check_estimator(registry, name: str, task_type: str) -> None:
    from modeling.base import ModelClass
    X, y, meta = contract_frame(task_type)
    tr, te = X.index[:180], X.index[180:]
    es_capable = getattr(registry.ESTIMATORS[name]["obj"], "supports_early_stopping", False)
    for es in ([False, True] if es_capable else [False]):
        m = _model(registry, name, task_type, es)
        Xtr, X0 = X.loc[tr].copy(), X.loc[tr].copy()
        with no_file_io():
            m.fit(Xtr, y.loc[tr], meta.loc[tr])
            p = _predict(m, X.loc[te], meta.loc[te])
        pd.testing.assert_frame_equal(Xtr, X0, obj="X after fit (fit must not mutate it)")
        assert p.index.equals(te), "predictions must be indexed by the input row_ids, in order"
        assert len(p) == len(te)
        if task_type == "classification":
            assert p.shape[1] == len(np.unique(y.loc[tr]))
            assert np.allclose(np.asarray(p).sum(axis=1), 1.0)
        m2 = _model(registry, name, task_type, es)
        m2.fit(X.loc[tr], y.loc[tr], meta.loc[tr])
        _frames_equal(p, _predict(m2, X.loc[te], meta.loc[te]))  # determinism
        with tempfile.TemporaryDirectory() as d:
            m.save(d)
            _frames_equal(p, _predict(ModelClass.load(d), X.loc[te], meta.loc[te]))  # save -> load
        if es:
            assert set(m.es_eval_row_ids_) <= set(tr), "early-stopping eval rows must come from training rows"
            check_es_eval_set_spy(registry, name, task_type)


def check_es_eval_set_spy(registry, name: str, task_type: str) -> None:
    """Spy on the estimator's fit: every eval_set it receives is a subset of the rows passed to ModelClass.fit."""
    cls = registry.ESTIMATORS[name]["obj"]
    seen = []
    orig = cls.fit

    def spy(self, X, y, eval_set=None, **kw):
        if eval_set is not None:
            seen.append(set(eval_set[0].index))
        return orig(self, X, y, eval_set=eval_set, **kw)
    X, y, meta = contract_frame(task_type)
    tr = X.index[:180]
    cls.fit = spy
    try:
        _model(registry, name, task_type, True).fit(X.loc[tr], y.loc[tr], meta.loc[tr])
    finally:
        cls.fit = orig
    assert seen, "early stopping never received an eval set"
    assert all(s <= set(tr) for s in seen), "eval_set contained rows that were not passed to fit"


def check_model_class(registry, name: str) -> None:
    from modeling.base import ModelClass, accepts_history
    cls = registry.MODEL_CLASSES[name]["obj"]
    assert issubclass(cls, ModelClass)
    for meth in ("fit", "fit_fixed", "predict", "predict_proba", "save", "load"):
        assert callable(getattr(cls, meth))
    assert accepts_history(cls.predict), "predict must accept history=None (rolling-origin evaluation passes it)"
    case = getattr(cls, "contract_case", "tabular")
    if case == "forecasting":
        return check_forecasting_model_class(registry, name)
    assert case == "tabular", f"unknown contract_case '{case}' (use 'tabular' or 'forecasting')"
    X, y, meta = contract_frame("regression")
    est_name = "linear" if "linear" in registry.ESTIMATORS else next(iter(registry.ESTIMATORS))
    from modeling.base import InnerSplitSpec
    m = registry.build({"model_class": name, "steps": [{"name": "ordinal_encode"}, {"name": "impute_median"}],
                        "estimator": {"name": est_name}, "seed": 0},
                       task_type="regression", inner_split=InnerSplitSpec())
    with no_file_io():
        m.fit(X.iloc[:180], y.iloc[:180], meta.iloc[:180])
        p = m.predict(X.iloc[180:], meta.iloc[180:])
    assert p.index.equals(X.index[180:])
    m2 = copy.deepcopy(m)
    m2.fit_fixed(X.iloc[:180], y.iloc[:180], meta.iloc[:180], None)
    _frames_equal(p, m2.predict(X.iloc[180:], meta.iloc[180:]))


def _forecast_config(registry, cls) -> dict:
    cfg = getattr(cls, "contract_config", None)
    if cfg:
        return {"seed": 0, **copy.deepcopy(cfg)}
    if "naive_forecast" in registry.ESTIMATORS:
        est = {"name": "naive_forecast", "params": {"series_col": "series_id", "window": 7}}
    else:
        est = {"name": next(n for n, e in sorted(registry.ESTIMATORS.items())
                            if not e["task_types"] or "forecasting" in e["task_types"])}
    return {"steps": [], "estimator": est, "seed": 0}


def rolling_forecast(model, X, y, meta, start: int):
    """Predict each day from position `start` on, given the actuals before that day."""
    from modeling.base import History
    days = meta["date"].iloc[start:].unique()
    parts = []
    for day in days:
        block, hist = (meta["date"] == day).to_numpy(), (meta["date"] < day).to_numpy()
        parts.append(model.predict(X[block], meta[block], history=History(X[hist], y[hist], meta[hist])))
    return pd.concat(parts)


def check_forecasting_model_class(registry, name: str) -> None:
    """A series model fit on the first days, then forecast one day at a time with a rolling History."""
    from modeling.base import InnerSplitSpec, ModelClass
    cls = registry.MODEL_CLASSES[name]["obj"]
    X, y, meta = contract_series_frame()
    cut = int(len(X) * 0.75)
    cfg = {"model_class": name, **_forecast_config(registry, cls)}

    def build():
        return registry.build(copy.deepcopy(cfg), task_type="forecasting",
                              inner_split=InnerSplitSpec(policy="time", time_col="date"))
    m = build()
    Xtr, ytr, mtr = X.iloc[:cut].copy(), y.iloc[:cut].copy(), meta.iloc[:cut].copy()
    snapshot = (X.copy(), y.copy(), meta.copy())
    with no_file_io():
        m.fit(Xtr, ytr, mtr)
        p = rolling_forecast(m, X, y, meta, cut)
    pd.testing.assert_frame_equal(X, snapshot[0], obj="X after fit/predict (must not be mutated)")
    pd.testing.assert_series_equal(y, snapshot[1], obj="y after fit/predict (history must not be mutated)")
    pd.testing.assert_frame_equal(meta, snapshot[2], obj="meta after fit/predict (must not be mutated)")
    assert p.index.equals(X.index[cut:]), "predictions must be indexed by the input row_ids, in order"
    assert np.isfinite(np.asarray(p, dtype=float)).all(), "forecasts must be finite"
    m2 = build()
    m2.fit(Xtr, ytr, mtr)
    _frames_equal(p, rolling_forecast(m2, X, y, meta, cut))  # determinism
    with tempfile.TemporaryDirectory() as d:
        m.save(d)
        _frames_equal(p, rolling_forecast(ModelClass.load(d), X, y, meta, cut))  # save -> load
    m3 = copy.deepcopy(m)
    m3.fit_fixed(Xtr, ytr, mtr, None)
    _frames_equal(p, rolling_forecast(m3, X, y, meta, cut))


def real_estimator_cases(registry):
    return [(n, t) for n, e in sorted(registry.ESTIMATORS.items()) if not e.get("fake")
            for t in e["task_types"] if t in ("classification", "regression", "ranking", "forecasting")]


def real_steps(registry):
    return [n for n, e in sorted(registry.STEPS.items()) if not e.get("fake")]
