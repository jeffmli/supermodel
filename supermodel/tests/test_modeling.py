"""Layers 1-2: ModelClass, registries, steps, estimators, and the generic contract test."""
import numpy as np
import pandas as pd
import pytest

from supermodel.testing import contract


@pytest.fixture(scope="module")
def reg(template_project):
    from modeling import registry
    registry.load_all()
    return registry


# ------------------------------------------------------------------ generic contract (layer 2)
def test_contract_steps(reg):
    names = contract.real_steps(reg)
    assert {"impute_median", "ordinal_encode", "one_hot", "standard_scale", "target_encode"} <= set(names)
    for n in names:
        contract.check_step(reg, n)


def test_contract_estimators(reg):
    cases = contract.real_estimator_cases(reg)
    tasks = {t for _, t in cases}
    assert tasks == {"classification", "regression", "ranking", "forecasting"}  # a baseline per task type
    for n, t in cases:
        contract.check_estimator(reg, n, t)


def test_contract_model_classes(reg):
    assert "tabular" in reg.MODEL_CLASSES
    for n in reg.MODEL_CLASSES:
        contract.check_model_class(reg, n)


def test_file_reading_step_fails_io_guard(reg):
    X, y, _ = contract.contract_frame("regression")
    step = reg.make_step({"name": "file_reading_step"})
    step.fit(X, y)  # reads fine without the guard...
    with pytest.raises(contract.IOGuardError):
        with contract.no_file_io():
            reg.make_step({"name": "file_reading_step"}).fit(X, y)


def test_leaky_step_cannot_see_target(reg):
    from modeling.base import InnerSplitSpec
    X, y, meta = contract.contract_frame("regression")
    m = reg.build({"steps": [{"name": "leaky_step", "params": {"target": "target"}}],
                   "estimator": {"name": "constant"}}, task_type="regression", inner_split=InnerSplitSpec())
    with pytest.raises(KeyError):
        m.fit(X, y.rename("target"), meta)


# ------------------------------------------------------------------ model class behavior
def build(reg, est, task="regression", es=None, policy="random", steps=None, seed=0, **spec_kw):
    from modeling.base import InnerSplitSpec
    e = dict(est)
    if es:
        e["early_stopping"] = es
    return reg.build({"steps": steps or [], "estimator": e, "seed": seed}, task_type=task,
                     inner_split=InnerSplitSpec(policy=policy, **spec_kw))


ES = {"inner_frac": 0.2, "patience": 5, "refit": True, "scale_iterations": True}


def test_early_stopping_refit_scales_iterations(reg):
    X, y, meta = contract.contract_frame("regression")
    m = build(reg, {"name": "recording_estimator"}, es=ES)
    m.fit(X, y, meta)
    assert m.best_iteration_ == round(m.inner_best_iteration_ / 0.8)
    assert m.estimator_.n_iterations_ == m.best_iteration_
    assert set(m.es_record_["eval_row_ids"]) <= set(X.index)
    assert set(m.es_record_["eval_row_ids"]).isdisjoint(m.es_record_["fit_row_ids"])


def test_early_stopping_without_refit_keeps_inner_model(reg):
    X, y, meta = contract.contract_frame("regression")
    m = build(reg, {"name": "recording_estimator"}, es={**ES, "refit": False})
    m.fit(X, y, meta)
    assert m.best_iteration_ == m.inner_best_iteration_


def test_inner_split_group_policy_keeps_groups_together(reg):
    X, y, meta = contract.contract_frame("regression")
    m = build(reg, {"name": "recording_estimator"}, es=ES, policy="group", group_col="grp")
    m.fit(X, y, meta)
    ev = set(m.es_record_["eval_row_ids"])
    tr = set(m.es_record_["fit_row_ids"])
    g = meta.set_index("row_id")["grp"]
    assert set(g[list(ev)]).isdisjoint(set(g[list(tr)]))


def test_inner_split_time_policy_is_ordered_with_gap(reg):
    X, y, meta = contract.contract_frame("regression")
    m = build(reg, {"name": "recording_estimator"}, es=ES, policy="time", time_col="t", gap="5d")
    m.fit(X, y, meta)
    t = meta.set_index("row_id")["t"]
    assert t[m.es_record_["fit_row_ids"]].max() + pd.Timedelta("5D") <= t[m.es_record_["eval_row_ids"]].min()


def test_lightgbm_early_stopping_and_fit_fixed(reg):
    X, y, meta = contract.contract_frame("regression", numeric_only=True)
    m = build(reg, {"name": "lightgbm", "params": {"n_estimators": 500, "learning_rate": 0.1}}, es=ES)
    m.fit(X, y, meta)
    assert 1 <= m.inner_best_iteration_ <= 500
    assert m.estimator_.n_estimators == m.best_iteration_
    m2 = build(reg, {"name": "lightgbm", "params": {"n_estimators": 500}}, es=ES)
    m2.fit_fixed(X, y, meta, 37)
    assert m2.estimator_.n_estimators == 37 and m2.best_iteration_ == 37


def test_x_meta_contract_enforced(reg):
    X, y, meta = contract.contract_frame("regression")
    m = build(reg, {"name": "constant"})
    with pytest.raises(ValueError, match="row_id"):
        m.fit(X.assign(row_id=1), y, meta)
    with pytest.raises(ValueError, match="indexed by meta.row_id"):
        m.fit(X, y, meta.iloc[::-1])


def test_shuffled_and_malformed_outputs_rejected(reg):
    from modeling.base import PredictionIndexError
    from supermodel.testing.data import latent
    n = len(latent("synth_regression"))
    X = pd.DataFrame({"a": np.zeros(50)}, index=pd.Index(np.arange(50), name="row_id"))
    y = pd.Series(latent("synth_regression")[:50], index=X.index)
    meta = pd.DataFrame({"row_id": X.index}, index=X.index)
    assert n == 5000
    m = build(reg, {"name": "shuffled", "params": {"dataset": "synth_regression"}})
    m.fit(X, y, meta)
    with pytest.raises(PredictionIndexError):
        m.predict(X, meta)
    for mode in ("missing_rows", "duplicate_ids"):
        mm = build(reg, {"name": "malformed", "params": {"mode": mode}})
        mm.fit(X, y, meta)
        with pytest.raises(PredictionIndexError):
            mm.predict(X, meta)


def test_save_load_identical_on_raw_rows(reg, tmp_path):
    from modeling.base import ModelClass
    X, y, meta = contract.contract_frame("classification")
    m = build(reg, {"name": "logistic"}, task="classification",
              steps=[{"name": "ordinal_encode"}, {"name": "impute_median"}, {"name": "standard_scale"}])
    m.fit(X, y, meta)
    m.save(tmp_path / "m")
    pd.testing.assert_frame_equal(m.predict_proba(X, meta), ModelClass.load(tmp_path / "m").predict_proba(X, meta))


def test_new_step_in_one_file_usable_from_config(reg):
    """A new step needs only registration; runner/ is untouched."""
    @reg.register_step("times_two_test")
    def times_two(df, col: str):
        df[col] = df[col] * 2
        return df
    X, y, meta = contract.contract_frame("regression", numeric_only=True)
    m = build(reg, {"name": "linear"}, steps=[{"name": "times_two_test", "params": {"col": "n0"}}])
    m.fit(X, y, meta)
    assert m.predict(X, meta).shape == (len(X),)


def test_registry_errors(reg):
    with pytest.raises(KeyError, match="unknown estimator"):
        build(reg, {"name": "nope"})
    with pytest.raises(ValueError, match="does not support"):
        build(reg, {"name": "logistic"}, task="regression")
    with pytest.raises(ValueError, match="already registered"):
        reg.register_step("impute_median")(lambda df: df)


def test_function_steps_never_receive_y(reg):
    from modeling.base import FunctionStep
    seen = {}

    def spy(df):
        seen["cols"] = list(df.columns)
        return df
    s = FunctionStep(spy)
    X, y, _ = contract.contract_frame("regression")
    s.fit(X, y)
    s.transform(X)
    assert seen["cols"] == list(X.columns)


# ------------------------------------------------------------------ forecasting contract and rolling history
def _series_class(reg, name, case):
    from modeling.base import ModelClass

    class LastWeek(ModelClass):
        """A series model with no steps: per-series mean of the last 7 actuals it has seen."""
        contract_case = case

        def __init__(self, steps, estimator, task_type, **kw):
            if steps:
                raise ValueError("LastWeek takes no steps")
            super().__init__(steps, estimator, task_type, **kw)

        def fit(self, X, y, meta):
            self.feature_columns_ = list(X.columns)
            self.steps_, self.estimator_ = [], None
            self.level_ = self._levels(y, meta)
            return self

        def fit_fixed(self, X, y, meta, n_iterations):
            return self.fit(X, y, meta)

        @staticmethod
        def _levels(y, meta):
            return y.groupby(meta["series_id"].to_numpy()).apply(lambda v: v.tail(7).mean()).to_dict()

        def predict(self, X, meta, history=None):
            level = self.level_ if history is None else self._levels(history.y, history.meta)
            return pd.Series([level[s] for s in meta["series_id"]], index=X.index, name="pred")

    LastWeek.__qualname__ = LastWeek.__name__ = f"LastWeek_{case}"
    globals()[LastWeek.__name__] = LastWeek  # picklable for the save -> load check
    reg.MODEL_CLASSES.pop(name, None)
    return reg.register_model_class(name)(LastWeek)


def test_series_model_class_runs_the_forecasting_contract(reg):
    try:
        _series_class(reg, "last_week_test", "forecasting")
        contract.check_model_class(reg, "last_week_test")
        _series_class(reg, "last_week_tabular_test", "tabular")
        with pytest.raises(ValueError, match="takes no steps"):
            contract.check_model_class(reg, "last_week_tabular_test")
    finally:
        reg.MODEL_CLASSES.pop("last_week_test", None)
        reg.MODEL_CLASSES.pop("last_week_tabular_test", None)


def test_contract_requires_predict_to_accept_history(reg):
    from modeling.base import ModelClass

    class NoHistory(ModelClass):
        def predict(self, X, meta):
            return super().predict(X, meta)
    reg.register_model_class("no_history_test")(NoHistory)
    try:
        with pytest.raises(AssertionError, match="history"):
            contract.check_model_class(reg, "no_history_test")
    finally:
        reg.MODEL_CLASSES.pop("no_history_test", None)


def test_naive_forecast_uses_rolling_history(reg):
    from modeling.base import History
    X, y, meta = contract.contract_series_frame()
    m = reg.build({"steps": [], "estimator": {"name": "naive_forecast",
                                              "params": {"series_col": "series_id", "window": 7}}},
                  task_type="forecasting")
    cut = len(X) // 2
    m.fit(X.iloc[:cut], y.iloc[:cut], meta.iloc[:cut])
    static = m.predict(X.iloc[cut:], meta.iloc[cut:])
    rolling = contract.rolling_forecast(m, X, y, meta, cut)
    assert not np.allclose(static, rolling)
    day = meta["date"].iloc[-1]
    last = (meta["date"] == day).to_numpy()
    before = (meta["date"] < day).to_numpy()
    expected = y[before].groupby(meta.loc[before, "series_id"].to_numpy()).apply(lambda v: v.tail(7).mean())
    got = m.predict(X[last], meta[last], history=History(X[before], y[before], meta[before]))
    np.testing.assert_allclose(got.to_numpy(), expected.loc[meta.loc[last, "series_id"]].to_numpy())
