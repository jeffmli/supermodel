"""Gradient-boosting adapters (LightGBM; XGBoost if installed). Both early-stop on an
eval set supplied by ModelClass.fit, which is always an inner split of training rows."""
from __future__ import annotations

import inspect

import pandas as pd

from modeling.base import Estimator
from modeling.registry import register_estimator


def _check_numeric(X):
    bad = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if bad:
        raise TypeError(f"non-numeric columns {bad}: add an encoding step (ordinal_encode / one_hot)")


@register_estimator("lightgbm", task_types=("classification", "regression", "ranking", "forecasting"),
                    contract_params={"n_estimators": 50})
class LightGBM(Estimator):
    supports_early_stopping = True

    def __init__(self, task_type: str = "regression", seed: int = 0, n_estimators: int = 500, **params):
        self.task_type, self.seed, self.n_estimators, self.params = task_type, seed, n_estimators, params

    def _model(self):
        import lightgbm as lgb
        kw = dict(n_estimators=self.n_estimators, random_state=self.seed, n_jobs=1, verbose=-1,
                  deterministic=True, force_row_wise=True)
        kw.update(self.params)
        return lgb.LGBMClassifier(**kw) if self.task_type == "classification" else lgb.LGBMRegressor(**kw)

    def fit(self, X, y, eval_set=None, early_stopping_rounds=None):
        import lightgbm as lgb
        _check_numeric(X)
        self.model_ = self._model()
        if eval_set is not None:
            Xv, yv = eval_set
            cb = [lgb.early_stopping(early_stopping_rounds or 50, verbose=False)]
            if "eval_X" in inspect.signature(self.model_.fit).parameters:
                self.model_.fit(X, y, eval_X=(Xv,), eval_y=(yv,), callbacks=cb)
            else:
                self.model_.fit(X, y, eval_set=[(Xv, yv)], callbacks=cb)
            bi = self.model_.best_iteration_
            self.best_iteration_ = int(bi) if bi and bi > 0 else self.n_estimators
        else:
            self.model_.fit(X, y)
            self.best_iteration_ = None
        if self.task_type == "classification":
            self.classes_ = self.model_.classes_
        return self

    def set_n_iterations(self, n: int):
        self.n_estimators = int(n)

    def get_n_iterations(self):
        return self.n_estimators

    def predict(self, X):
        if self.task_type == "classification":
            return self.model_.predict(X)
        return self.model_.predict(X, num_iteration=self.best_iteration_)

    def predict_proba(self, X):
        return self.model_.predict_proba(X, num_iteration=self.best_iteration_)


try:  # optional dependency
    import xgboost  # noqa: F401

    @register_estimator("xgboost", task_types=("classification", "regression", "ranking", "forecasting"),
                        contract_params={"n_estimators": 50})
    class XGBoost(Estimator):
        supports_early_stopping = True

        def __init__(self, task_type: str = "regression", seed: int = 0, n_estimators: int = 500, **params):
            self.task_type, self.seed, self.n_estimators, self.params = task_type, seed, n_estimators, params

        def fit(self, X, y, eval_set=None, early_stopping_rounds=None):
            import xgboost as xgb
            _check_numeric(X)
            cls = xgb.XGBClassifier if self.task_type == "classification" else xgb.XGBRegressor
            kw = dict(n_estimators=self.n_estimators, random_state=self.seed, n_jobs=1)
            kw.update(self.params)
            if eval_set is not None:
                kw["early_stopping_rounds"] = early_stopping_rounds or 50
            self.model_ = cls(**kw)
            if eval_set is not None:
                self.model_.fit(X, y, eval_set=[eval_set], verbose=False)
                self.best_iteration_ = int(self.model_.best_iteration) + 1
            else:
                self.model_.fit(X, y)
            if self.task_type == "classification":
                self.classes_ = self.model_.classes_
            return self

        def set_n_iterations(self, n: int):
            self.n_estimators = int(n)

        def get_n_iterations(self):
            return self.n_estimators

        def predict(self, X):
            return self.model_.predict(X)

        def predict_proba(self, X):
            return self.model_.predict_proba(X)
except ImportError:  # pragma: no cover
    pass
