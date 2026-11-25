"""Fake steps and estimators with known behavior, for proving the pipeline's guarantees.

Register them into a project's registry with `register_all(registry)`; a project's
modeling/estimators/testing_fakes.py does exactly that in the test suite.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from supermodel.testing.data import latent


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class _Base:
    supports_early_stopping = False
    task_types = ("classification", "regression", "ranking", "forecasting", "custom")
    best_iteration_ = None

    def __init__(self, task_type: str = "regression", **_):
        self.task_type = task_type

    def _fit_target(self, y):
        if self.task_type == "classification":
            vals, counts = np.unique(np.asarray(y), return_counts=True)
            self.classes_, self.prior_ = vals, counts / counts.sum()
        else:
            self.mean_ = float(np.mean(np.asarray(y, dtype=float)))

    def _proba_from_score(self, s):
        p = _sigmoid(np.asarray(s, dtype=float))
        return np.column_stack([1 - p, p])

    def set_n_iterations(self, n):
        self.n_iterations_ = int(n)

    def get_n_iterations(self):
        return getattr(self, "n_iterations_", None)


class _Iterative(_Base):
    """Deterministic fake early stopper: best_iteration depends only on the eval set size."""
    supports_early_stopping = True

    def fit(self, X, y, eval_set=None, early_stopping_rounds=None):
        self._fit_target(y)
        self._fit_rows(X, y)
        if eval_set is not None:
            self.best_iteration_ = 40 + (len(eval_set[0]) % 23)
            self.record_ = {"eval_row_ids": [int(v) for v in eval_set[0].index],
                            "fit_row_ids": [int(v) for v in X.index]}
        else:
            self.best_iteration_ = None
        return self

    def _fit_rows(self, X, y):
        pass


class ConstantEstimator(_Base):
    """Predicts the training prior (classification) or mean."""

    def fit(self, X, y, **_):
        self._fit_target(y)
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_) if self.task_type != "classification" else \
            np.repeat(self.classes_[np.argmax(self.prior_)], len(X))

    def predict_proba(self, X):
        return np.tile(self.prior_, (len(X), 1))


class OracleEstimator(_Base):
    """Predicts the true latent signal of each row, looked up by row_id."""

    def __init__(self, dataset: str, task_type: str = "regression", **_):
        super().__init__(task_type)
        self.dataset = dataset

    def fit(self, X, y, **_):
        self._fit_target(y)
        lat = latent(self.dataset)[X.index.to_numpy()]
        self.center_, self.scale_ = float(np.median(lat)), float(np.std(lat) or 1.0)
        return self

    def _score(self, X):
        return latent(self.dataset)[X.index.to_numpy()]

    def predict(self, X):
        return self._score(X)

    def predict_proba(self, X):
        return self._proba_from_score((self._score(X) - self.center_) / self.scale_ * 4)


class ShuffledEstimator(OracleEstimator):
    """Correct predictions, but returned with a scrambled index."""

    def _scramble(self, out, X):
        idx = X.index.to_numpy().copy()
        np.random.default_rng(0).shuffle(idx)
        return out.set_axis(pd.Index(idx, name=X.index.name))

    def predict(self, X):
        return self._scramble(pd.Series(self._score(X), index=X.index), X)

    def predict_proba(self, X):
        return self._scramble(pd.DataFrame(super().predict_proba(X), index=X.index), X)


class BetterBy(_Iterative):
    """Oracle blended with per-row noise (noise_frac x the training latent sd), landing
    a set gap above a reference. Early-stops deterministically. Per-row noise depends only
    on (seed, row_id), so a reloaded model reproduces its predictions exactly."""

    def __init__(self, dataset: str, noise_frac: float = 0.3, seed: int = 0, task_type: str = "regression", **_):
        super().__init__(task_type)
        self.dataset, self.noise_frac, self.seed = dataset, noise_frac, seed

    def _fit_rows(self, X, y):
        lat = latent(self.dataset)[X.index.to_numpy()]
        self.center_, self.sd_ = float(np.median(lat)), float(np.std(lat) or 1.0)

    def _score(self, X):
        lat_all = latent(self.dataset)
        noise = np.random.default_rng(self.seed).normal(size=len(lat_all))
        ids = X.index.to_numpy()
        return lat_all[ids] + self.noise_frac * self.sd_ * noise[ids]

    def predict(self, X):
        return self._score(X)

    def predict_proba(self, X):
        return self._proba_from_score((self._score(X) - self.center_) / self.sd_ * 4)


class CrashingEstimator(ConstantEstimator):
    """Raises during fit on fold `crash_on_fold` (counting fits within one run process)."""
    _fits = 0

    def __init__(self, crash_on_fold: int = 3, task_type: str = "regression", **_):
        super().__init__(task_type)
        self.crash_on_fold = crash_on_fold

    def fit(self, X, y, **kw):
        n = CrashingEstimator._fits
        CrashingEstimator._fits += 1
        if n == self.crash_on_fold:
            raise RuntimeError(f"CrashingEstimator: planned crash on fold {n}")
        return super().fit(X, y, **kw)


class MalformedPredictor(ConstantEstimator):
    """mode: out_of_range (probabilities outside [0, 1]; NaN for non-probability tasks),
    missing_rows, or duplicate_ids."""

    def __init__(self, mode: str = "out_of_range", task_type: str = "regression", **_):
        super().__init__(task_type)
        self.mode = mode

    def _bad(self, out, X):
        if self.mode == "missing_rows":
            return out[:-5]
        if self.mode == "duplicate_ids":
            idx = X.index.to_numpy().copy()
            idx[1] = idx[0]
            frame = pd.DataFrame(out, index=idx) if np.ndim(out) == 2 else pd.Series(out, index=idx)
            return frame
        return out

    def predict(self, X):
        out = super().predict(X).astype(float)
        if self.mode == "out_of_range":
            out = out.copy()
            out[::7] = np.nan
        return self._bad(out, X)

    def predict_proba(self, X):
        out = super().predict_proba(X)
        if self.mode == "out_of_range":
            out = out.copy()
            out[:, -1] += 1.0  # probabilities above 1
        return self._bad(out, X)


class ValPeekingEstimator(_Iterative):
    """Memorizes the target of every row it is shown (training rows and the eval set).
    Unseen rows get the prior/mean. Near-perfect only if validation rows leak into fit."""

    def _fit_rows(self, X, y):
        self.memory_ = dict(zip(X.index.tolist(), np.asarray(y).tolist()))

    def fit(self, X, y, eval_set=None, early_stopping_rounds=None):
        super().fit(X, y, eval_set, early_stopping_rounds)
        if eval_set is not None:
            self.memory_.update(zip(eval_set[0].index.tolist(), np.asarray(eval_set[1]).tolist()))
        return self

    def _lookup(self, X, default):
        return np.array([self.memory_.get(i, default) for i in X.index.tolist()], dtype=float)

    def predict(self, X):
        return self._lookup(X, getattr(self, "mean_", 0.0))

    def predict_proba(self, X):
        pos = self.classes_[-1]
        known = np.array([i in self.memory_ for i in X.index.tolist()])
        p = np.full(len(X), float(self.prior_[-1]))
        vals = [self.memory_.get(i) for i in X.index.tolist()]
        p[known] = [1.0 if v == pos else 0.0 for v, k in zip(vals, known) if k]
        return np.column_stack([1 - p, p])


class RecordingEstimator(_Iterative):
    """Early-stopping estimator recording which row IDs formed its eval set (record_).
    Predicts the prior/mean."""

    def predict(self, X):
        return np.full(len(X), self.mean_)

    def predict_proba(self, X):
        return np.tile(self.prior_, (len(X), 1))


class SlowEstimator(ConstantEstimator):
    def __init__(self, seconds: float = 30.0, task_type: str = "regression", **_):
        super().__init__(task_type)
        self.seconds = seconds

    def fit(self, X, y, **kw):
        time.sleep(self.seconds)
        return super().fit(X, y, **kw)


class RecordingStep:
    """Stateful identity step recording which row IDs reached fit."""

    def fit(self, X, y=None):
        self.fit_row_ids_ = [int(v) for v in X.index]
        return self

    def transform(self, X):
        return X


class FileReadingStep:
    """Reads a file during fit. The contract test's I/O guard must fail it."""

    def __init__(self, path: str = "/etc/hosts"):
        self.path = path

    def fit(self, X, y=None):
        with open(self.path) as f:
            self.n_bytes_ = len(f.read())
        return self

    def transform(self, X):
        return X


def leaky_step(df, target: str):
    """A function step trying to use the target. The target is never in X, so this fails."""
    df["target_copy"] = df[target]
    return df


def seed_only_change(parent_config: dict, seed: int) -> dict:
    """SeedOnlyChange: the parent's config with only the seed changed."""
    import copy
    cfg = copy.deepcopy(parent_config)
    cfg["seed"] = seed
    return cfg


ESTIMATORS = {
    "constant": ConstantEstimator, "oracle": OracleEstimator, "shuffled": ShuffledEstimator,
    "better_by": BetterBy, "crashing": CrashingEstimator, "malformed": MalformedPredictor,
    "val_peeking": ValPeekingEstimator, "recording_estimator": RecordingEstimator, "slow": SlowEstimator,
}
STEPS = {"recording_step": RecordingStep, "file_reading_step": FileReadingStep, "leaky_step": leaky_step}


def register_all(registry) -> None:
    for name, cls in ESTIMATORS.items():
        if name not in registry.ESTIMATORS:
            registry.register_estimator(name, task_types=cls.task_types, fake=True)(cls)
    for name, obj in STEPS.items():
        if name not in registry.STEPS:
            registry.register_step(name, fake=True)(obj)
