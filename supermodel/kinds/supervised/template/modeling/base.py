"""ModelClass: preprocessing steps + an estimator as one object with one fit,
one predict and one saved artifact.

Contract:
  * fit(X, y, meta) receives training rows only. There is no X_val parameter.
  * Early stopping carves an inner split from (X, y) using the project's split
    policy; validation rows never reach fit, not even as an eval set.
  * X holds features only. meta holds row_id/group/time/query columns, used for
    structure (inner splits, windowing), never as features.
  * Outputs are indexed by meta.row_id, in input order. An estimator that returns
    output with a different index is rejected.
  * predict(X, meta, history=None): under rolling-origin evaluation (split.horizon) the
    runner passes a History of actuals known at the forecast origin (rows with time <
    origin, target included). It never holds the rows being predicted. Estimators whose
    predict accepts `history` receive it with X already run through the fitted steps.
"""
from __future__ import annotations

import copy
import inspect
import json
import math
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd


class PredictionIndexError(ValueError):
    """Model output whose index does not match the input rows."""


@dataclass
class EarlyStoppingConfig:
    inner_frac: float = 0.1
    patience: int = 50
    refit: bool = True
    scale_iterations: bool = True


@dataclass
class InnerSplitSpec:
    """How to carve inner splits, mirroring the project's split policy."""
    policy: str = "random"
    group_col: str | None = None
    time_col: str | None = None
    stratify: bool = False
    gap: object = None
    seed: int = 0


@dataclass(frozen=True)
class History:
    """Actuals known at a forecast origin, shaped like fit's arguments. Built by the
    runner, which guarantees every row is strictly before the origin."""
    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame


def accepts_history(fn) -> bool:
    try:
        return "history" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------------ steps
class FunctionStep:
    """A stateless step: a plain function df -> df registered with @register_step.
    It receives X only, never y, so it cannot use the target."""

    def __init__(self, fn, name: str | None = None, **params):
        self.fn = fn
        self.name = name or fn.__name__
        self.params = params

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self.fn(X.copy(), **self.params)

    def __deepcopy__(self, memo):
        return FunctionStep(self.fn, name=self.name, **copy.deepcopy(self.params, memo))

    def __getstate__(self):
        return {"fn_module": self.fn.__module__, "fn_name": self.fn.__qualname__,
                "name": self.name, "params": self.params}

    def __setstate__(self, state):
        import importlib
        mod = importlib.import_module(state["fn_module"])
        fn = getattr(mod, state["fn_name"])
        self.fn = getattr(fn, "__wrapped_step__", fn)
        self.name, self.params = state["name"], state["params"]


def _as_frame(out, X: pd.DataFrame, step) -> pd.DataFrame:
    if isinstance(out, pd.DataFrame):
        if len(out) != len(X):
            raise ValueError(f"step {step!r} changed the number of rows")
        if not out.index.equals(X.index):
            out = out.set_axis(X.index)
        return out
    arr = np.asarray(out)
    if hasattr(step, "get_feature_names_out"):
        try:
            cols = list(step.get_feature_names_out())
        except Exception:  # noqa: BLE001
            cols = [f"f{i}" for i in range(arr.shape[1])]
    elif arr.shape[1] == X.shape[1]:
        cols = list(X.columns)
    else:
        cols = [f"f{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, index=X.index, columns=cols)


def _fit_step(step, X, y):
    try:
        sig = inspect.signature(step.fit)
        takes_y = "y" in sig.parameters or len(sig.parameters) >= 2
    except (TypeError, ValueError):
        takes_y = True
    step.fit(X, y) if takes_y else step.fit(X)
    return step


# ------------------------------------------------------------------ estimator base
class Estimator:
    """Base for estimators: fit(X, y, eval_set=None, early_stopping_rounds=None) / predict(X).
    Early-stopping estimators set supports_early_stopping, record best_iteration_ and
    implement set_n_iterations(n) for fixed-iteration refits."""
    supports_early_stopping = False
    task_types: tuple = ("classification", "regression", "ranking", "forecasting", "custom")
    best_iteration_ = None

    def set_n_iterations(self, n: int):
        raise NotImplementedError(f"{type(self).__name__} has no iteration count")

    def get_n_iterations(self):
        return None


# ------------------------------------------------------------------ model class
class ModelClass:
    name = "base"
    # Which generic contract case modeling/tests runs on this class: "tabular" (mixed-type
    # columns through steps + an estimator) or "forecasting" (series rows, rolling history).
    contract_case = "tabular"

    def __init__(self, steps, estimator, task_type: str, early_stopping: EarlyStoppingConfig | None = None,
                 inner_split: InnerSplitSpec | None = None, seed: int = 0, config: dict | None = None):
        self._step_protos = list(steps)
        self._est_proto = estimator
        self.task_type = task_type
        self.early_stopping = early_stopping
        self.inner_split = inner_split or InnerSplitSpec(seed=seed)
        self.seed = seed
        self.config = config or {}
        self.steps_ = None
        self.estimator_ = None
        self.best_iteration_ = None
        self.inner_best_iteration_ = None
        self.feature_columns_ = None
        self.classes_ = None

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _check(X: pd.DataFrame, y, meta: pd.DataFrame | None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a DataFrame")
        if "row_id" in X.columns:
            raise ValueError("row_id is metadata and must not be in X")
        if meta is not None:
            if "row_id" not in meta.columns:
                raise ValueError("meta must contain row_id")
            if not X.index.equals(pd.Index(meta["row_id"].to_numpy())):
                raise ValueError("X must be indexed by meta.row_id in the same order")
        if y is not None and not y.index.equals(X.index):
            raise ValueError("y must share X's index")

    def _fresh(self):
        return [copy.deepcopy(s) for s in self._step_protos], copy.deepcopy(self._est_proto)

    @staticmethod
    def _fit_transform(steps, X, y):
        for s in steps:
            _fit_step(s, X, y)
            X = _as_frame(s.transform(X), X, s)
        return X

    @staticmethod
    def _transform(steps, X):
        for s in steps:
            X = _as_frame(s.transform(X), X, s)
        return X

    def _record_classes(self, y):
        if self.task_type == "classification":
            self.classes_ = np.array(sorted(pd.unique(y), key=lambda v: (str(type(v)), v)))

    def inner_split_indices(self, X, y, meta) -> tuple[pd.Index, pd.Index]:
        """Carve (inner_train, inner_val) from the training rows, by the project's policy."""
        frac = self.early_stopping.inner_frac
        spec = self.inner_split
        rng = np.random.default_rng(spec.seed)
        idx = X.index
        n = len(idx)
        if spec.policy == "time" and spec.time_col:
            t = meta.set_index("row_id")[spec.time_col].reindex(idx)
            uniq = np.sort(t.unique())
            cut = uniq[min(len(uniq) - 1, max(1, int(math.floor(len(uniq) * (1 - frac)))))]
            val = t >= cut
            gap = spec.gap
            if gap is not None and gap != 0:
                if pd.api.types.is_datetime64_any_dtype(t) and isinstance(gap, str):
                    gap = pd.Timedelta(gap.strip().replace("d", "D") if gap.strip().endswith("d") else gap)
                tr = t < (cut - gap)
            else:
                tr = t < cut
            return idx[tr.to_numpy()], idx[val.to_numpy()]
        if spec.policy in ("group", "stratified_group") and spec.group_col:
            g = meta.set_index("row_id")[spec.group_col].reindex(idx).to_numpy()
            uniq = np.array(sorted(pd.unique(g), key=str), dtype=object)
            order = uniq[rng.permutation(len(uniq))]
            n_val_groups = max(1, int(round(len(uniq) * frac)))
            val_groups = set(order[:n_val_groups].tolist())
            val = np.array([v in val_groups for v in g])
            return idx[~val], idx[val]
        if spec.policy in ("stratified",) and self.task_type == "classification":
            from sklearn.model_selection import StratifiedShuffleSplit
            sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=spec.seed)
            tr, va = next(sss.split(np.zeros(n), y.to_numpy()))
            return idx[np.sort(tr)], idx[np.sort(va)]
        perm = rng.permutation(n)
        n_val = max(1, int(round(n * frac)))
        va = np.sort(perm[:n_val])
        tr = np.sort(perm[n_val:])
        return idx[tr], idx[va]

    # -------------------------------------------------------------- fit
    def fit(self, X: pd.DataFrame, y: pd.Series, meta: pd.DataFrame):
        """Fit on training rows only. If the estimator early-stops, the eval set is an
        inner split of these rows."""
        self._check(X, y, meta)
        X, y, meta = X.copy(), y.copy(), meta.copy()
        self.feature_columns_ = list(X.columns)
        self._record_classes(y)
        steps, est = self._fresh()
        es = self.early_stopping
        if es is not None and getattr(est, "supports_early_stopping", False):
            tr, va = self.inner_split_indices(X, y, meta)
            if len(tr) == 0 or len(va) == 0:
                raise ValueError("inner split for early stopping produced an empty side")
            Xt = self._fit_transform(steps, X.loc[tr], y.loc[tr])
            Xv = self._transform(steps, X.loc[va])
            est.fit(Xt, y.loc[tr], eval_set=(Xv, y.loc[va]), early_stopping_rounds=es.patience)
            best = int(est.best_iteration_)
            self.inner_best_iteration_ = best
            self.es_eval_row_ids_ = va.tolist()          # audit trail: always a subset of the training rows
            self.es_record_ = getattr(est, "record_", None)  # estimators may record what they saw
            if es.refit:
                n = best / (1 - es.inner_frac) if es.scale_iterations else best
                n = max(1, int(round(n)))
                steps, est = self._fresh()
                Xa = self._fit_transform(steps, X, y)
                est.set_n_iterations(n)
                est.fit(Xa, y)
                self.best_iteration_ = n
            else:
                self.best_iteration_ = best
        else:
            Xa = self._fit_transform(steps, X, y)
            est.fit(Xa, y)
            self.best_iteration_ = est.get_n_iterations() if hasattr(est, "get_n_iterations") else None
        self.steps_, self.estimator_ = steps, est
        return self

    def fit_fixed(self, X, y, meta, n_iterations: int | None):
        """Fit on all rows with a fixed iteration count and no early stopping
        (used by `supermodel crown` for the final refit on all dev rows)."""
        self._check(X, y, meta)
        X, y = X.copy(), y.copy()
        self.feature_columns_ = list(X.columns)
        self._record_classes(y)
        steps, est = self._fresh()
        Xa = self._fit_transform(steps, X, y)
        if n_iterations is not None and getattr(est, "supports_early_stopping", False):
            est.set_n_iterations(int(n_iterations))
        est.fit(Xa, y)
        self.best_iteration_ = n_iterations
        self.steps_, self.estimator_ = steps, est
        return self

    # -------------------------------------------------------------- predict
    def _prepare(self, X, meta):
        if self.steps_ is None:
            raise RuntimeError("model is not fitted")
        self._check(X, None, meta)
        missing = [c for c in self.feature_columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"X is missing feature columns {missing}")
        return self._transform(self.steps_, X[self.feature_columns_].copy())

    @staticmethod
    def _wrap(out, index: pd.Index, columns=None):
        if isinstance(out, (pd.Series, pd.DataFrame)):
            if not out.index.equals(index):
                raise PredictionIndexError(
                    "estimator output index does not match the input row_ids (scrambled, missing or duplicated rows)")
            return out
        arr = np.asarray(out)
        if arr.shape[0] != len(index):
            raise PredictionIndexError(f"estimator returned {arr.shape[0]} rows for {len(index)} inputs")
        if arr.ndim == 1:
            return pd.Series(arr, index=index, name="pred")
        return pd.DataFrame(arr, index=index, columns=columns)

    def _call(self, fn, Xt, history: History | None):
        """Call an estimator method, handing it the history when it asks for one."""
        if history is None or not accepts_history(fn):
            return fn(Xt)
        self._check(history.X, history.y, history.meta)
        hX = self._transform(self.steps_, history.X[self.feature_columns_].copy())
        return fn(Xt, history=History(hX, history.y.copy(), history.meta.copy()))

    def predict(self, X: pd.DataFrame, meta: pd.DataFrame, history: History | None = None):
        Xt = self._prepare(X, meta)
        return self._wrap(self._call(self.estimator_.predict, Xt, history), X.index)

    def predict_proba(self, X: pd.DataFrame, meta: pd.DataFrame, history: History | None = None) -> pd.DataFrame:
        if self.task_type != "classification":
            raise TypeError("predict_proba is for classification only")
        Xt = self._prepare(X, meta)
        out = self._call(self.estimator_.predict_proba, Xt, history)
        return self._wrap(out, X.index, columns=list(self.classes_))

    # -------------------------------------------------------------- persistence
    def save(self, path):
        import joblib
        import sklearn
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / "model.joblib")
        meta = {
            "model_class": self.name, "task_type": self.task_type, "config": self.config,
            "feature_columns": self.feature_columns_,
            "classes": None if self.classes_ is None else [c.item() if hasattr(c, "item") else c for c in self.classes_],
            "best_iteration": self.best_iteration_,
            "early_stopping": None if self.early_stopping is None else asdict(self.early_stopping),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "sklearn": sklearn.__version__},
        }
        try:
            import lightgbm
            meta["versions"]["lightgbm"] = lightgbm.__version__
        except ImportError:
            pass
        (path / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        return path

    @classmethod
    def load(cls, path):
        import joblib
        obj = joblib.load(Path(path) / "model.joblib")
        if not isinstance(obj, ModelClass):
            raise TypeError("artifact is not a ModelClass")
        return obj
