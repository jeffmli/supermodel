"""Baseline estimators, one per task type: prior/majority, mean, linear/logistic, naive forecast."""
from __future__ import annotations

import numpy as np
import pandas as pd

from modeling.base import Estimator
from modeling.registry import register_estimator


def _matrix(X: pd.DataFrame) -> np.ndarray:
    bad = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if bad:
        raise TypeError(f"non-numeric columns {bad}: add an encoding step (ordinal_encode / one_hot)")
    arr = X.to_numpy(dtype=float)
    if np.isnan(arr).any():
        raise ValueError("NaN in X: add an imputation step (impute_median)")
    return arr


@register_estimator("prior", task_types=("classification",))
class Prior(Estimator):
    """Predicts the training class frequencies (majority class for labels)."""

    def fit(self, X, y, **_):
        vals, counts = np.unique(np.asarray(y), return_counts=True)  # sorted class order
        self.classes_ = vals
        self.p_ = counts / counts.sum()
        return self

    def predict_proba(self, X):
        return np.tile(self.p_, (len(X), 1))

    def predict(self, X):
        return np.repeat(self.classes_[np.argmax(self.p_)], len(X))


@register_estimator("mean", task_types=("regression", "ranking", "forecasting"))
class Mean(Estimator):
    def fit(self, X, y, **_):
        self.mean_ = float(np.mean(np.asarray(y, dtype=float)))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


@register_estimator("logistic", task_types=("classification",))
class Logistic(Estimator):
    def __init__(self, C: float = 1.0, max_iter: int = 2000, seed: int = 0):
        self.C, self.max_iter, self.seed = C, max_iter, seed

    def fit(self, X, y, **_):
        from sklearn.linear_model import LogisticRegression
        self.model_ = LogisticRegression(C=self.C, max_iter=self.max_iter, random_state=self.seed)
        self.model_.fit(_matrix(X), np.asarray(y))
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(_matrix(X))

    def predict(self, X):
        return self.model_.predict(_matrix(X))


@register_estimator("linear", task_types=("regression", "ranking", "forecasting"))
class Linear(Estimator):
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, y, **_):
        from sklearn.linear_model import Ridge
        self.model_ = Ridge(alpha=self.alpha).fit(_matrix(X), np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        return self.model_.predict(_matrix(X))


@register_estimator("naive_forecast", task_types=("forecasting", "regression"))
class NaiveForecast(Estimator):
    """Mean of the last `window` observations per series (ordered by `order_col`).
    With no series_col, one global series; with no order_col, input order. Under
    rolling-origin evaluation the levels are recomputed from the history the runner
    passes, so each forecast uses the actuals up to its origin."""

    def __init__(self, series_col: str | None = None, order_col: str | None = None, window: int = 28):
        self.series_col, self.order_col, self.window = series_col, order_col, window

    def _levels(self, X, y):
        df = pd.DataFrame({"y": np.asarray(y, dtype=float)}, index=X.index)
        df["s"] = X[self.series_col].to_numpy() if self.series_col else 0
        df["o"] = X[self.order_col].to_numpy() if self.order_col else np.arange(len(X))
        df = df.sort_values(["s", "o"], kind="mergesort")
        levels = df.groupby("s")["y"].apply(lambda v: float(v.tail(self.window).mean())).to_dict()
        return levels, float(df["y"].tail(self.window).mean())

    def fit(self, X, y, **_):
        self.level_, self.global_ = self._levels(X, y)
        return self

    def predict(self, X, history=None):
        level, glob = (self.level_, self.global_) if history is None or not len(history.y) \
            else self._levels(history.X, history.y)
        s = X[self.series_col].to_numpy() if self.series_col else np.zeros(len(X))
        return np.array([level.get(v, glob) for v in s], dtype=float)
