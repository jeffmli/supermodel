"""Preprocessing steps: impute, encode, scale, clip. Stateful steps are classes that
learn everything in fit(); stateless ones are plain functions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from modeling.registry import register_step


def _numeric(X):
    return [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]


def _categorical(X):
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]


@register_step("impute_median")
class ImputeMedian:
    """Fill numeric NaNs with the training median and add a was-missing flag for
    columns that had missing values in training."""

    def __init__(self, add_indicator: bool = False):
        self.add_indicator = add_indicator

    def fit(self, X, y=None):
        cols = _numeric(X)
        self.medians_ = X[cols].median().fillna(0.0).to_dict()
        self.flag_cols_ = [c for c in cols if X[c].isna().any()] if self.add_indicator else []
        return self

    def transform(self, X):
        X = X.copy()
        if self.flag_cols_:  # added in one concat: one column at a time fragments the frame
            flags = {f"{c}__missing": X[c].isna().astype(np.int8) for c in self.flag_cols_}
            X = pd.concat([X, pd.DataFrame(flags, index=X.index)], axis=1)
        for c, m in self.medians_.items():
            if c in X:
                X[c] = X[c].fillna(m)
        return X


@register_step("ordinal_encode")
class OrdinalEncode:
    """Map each categorical column to integer codes learned in fit; unseen -> -1."""

    def __init__(self, cols: list | None = None):
        self.cols = cols

    def fit(self, X, y=None):
        cols = self.cols or _categorical(X)
        self.maps_ = {c: {v: i for i, v in enumerate(sorted(X[c].dropna().astype(str).unique()))} for c in cols}
        return self

    def transform(self, X):
        X = X.copy()
        for c, mp in self.maps_.items():
            X[c] = X[c].astype(str).map(mp).fillna(-1).astype(np.int64)
        return X


@register_step("one_hot")
class OneHot:
    """One-hot encode categorical columns, keeping the top `max_categories` levels seen in fit."""

    def __init__(self, cols: list | None = None, max_categories: int = 20):
        self.cols, self.max_categories = cols, max_categories

    def fit(self, X, y=None):
        cols = self.cols or _categorical(X)
        self.levels_ = {c: X[c].astype(str).value_counts().index[: self.max_categories].tolist() for c in cols}
        return self

    def transform(self, X):
        X = X.copy()
        dummies = {}
        for c, levels in self.levels_.items():
            v = X.pop(c).astype(str)
            for lv in levels:
                dummies[f"{c}=={lv}"] = (v == lv).astype(np.int8)
        return pd.concat([X, pd.DataFrame(dummies, index=X.index)], axis=1) if dummies else X


@register_step("standard_scale")
class StandardScale:
    def fit(self, X, y=None):
        cols = _numeric(X)
        self.mean_ = X[cols].mean().to_dict()
        self.std_ = X[cols].std(ddof=0).replace(0, 1.0).fillna(1.0).to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.mean_:
            if c in X:
                X[c] = (X[c] - self.mean_[c]) / self.std_[c]
        return X


@register_step("clip_quantiles")
class ClipQuantiles:
    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        cols = _numeric(X)
        self.lo_ = X[cols].quantile(self.lower).to_dict()
        self.hi_ = X[cols].quantile(self.upper).to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.lo_:
            if c in X:
                X[c] = X[c].clip(self.lo_[c], self.hi_[c])
        return X


@register_step("target_encode", contract_params={"cols": ["cat"]})
class TargetEncode:
    """Replace categories with a smoothed target mean learned from the training rows
    passed to fit (binary classification uses the positive-class rate)."""

    def __init__(self, cols: list, smoothing: float = 20.0):
        self.cols, self.smoothing = cols, smoothing

    def fit(self, X, y):
        yy = pd.Series(pd.factorize(y, sort=True)[0], index=y.index).astype(float) \
            if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y) else y.astype(float)
        self.prior_ = float(yy.mean())
        self.maps_ = {}
        for c in self.cols:
            g = yy.groupby(X[c].astype(str))
            stats = pd.DataFrame({"mean": g.mean(), "n": g.size()})
            enc = (stats["mean"] * stats["n"] + self.prior_ * self.smoothing) / (stats["n"] + self.smoothing)
            self.maps_[c] = enc.to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        for c, mp in self.maps_.items():
            X[c] = X[c].astype(str).map(mp).astype(float).fillna(self.prior_)
        return X


@register_step("drop_columns", contract_params={"cols": ["n0"]})
def drop_columns(df, cols: list):
    return df.drop(columns=[c for c in cols if c in df.columns])
