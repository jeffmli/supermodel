"""Metric implementations. Frozen with the rest of eval/.

Every metric takes (y_true, y_pred, **context) and returns a float. Ranking metrics
receive `groups` (query ids) and `row_ids` (deterministic tie-breaking); forecasting
metrics like MASE receive `groups` (series) and `order` (time).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

EPS = 1e-15


def _arr(x):
    return np.asarray(x, dtype=float)


# ------------------------------------------------------------------ classification
def roc_auc(y_true, y_score, **_):
    """Mann-Whitney AUC with average ranks for ties."""
    y = np.asarray(y_true).astype(int)
    s = _arr(y_score)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("roc_auc needs both classes present")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def log_loss(y_true, y_prob, **_):
    p = _arr(y_prob)
    if p.ndim == 1:
        y = np.asarray(y_true).astype(int)
        p = np.clip(p, EPS, 1 - EPS)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    y = np.asarray(y_true).astype(int)  # class indices
    p = np.clip(p, EPS, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def pr_auc(y_true, y_score, **_):
    return float(average_precision_score(np.asarray(y_true).astype(int), _arr(y_score)))


def accuracy(y_true, y_prob, **_):
    p = _arr(y_prob)
    y = np.asarray(y_true).astype(int)
    pred = (p >= 0.5).astype(int) if p.ndim == 1 else p.argmax(axis=1)
    return float(np.mean(pred == y))


def macro_f1(y_true, y_prob, **_):
    p = _arr(y_prob)
    y = np.asarray(y_true).astype(int)
    pred = (p >= 0.5).astype(int) if p.ndim == 1 else p.argmax(axis=1)
    return float(f1_score(y, pred, average="macro"))


def calibration_error(y_true, y_prob, n_bins: int = 10, **_):
    """Expected calibration error (binary), equal-width bins."""
    y = np.asarray(y_true).astype(float)
    p = _arr(y_prob)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    err = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


# ------------------------------------------------------------------ regression
def rmse(y_true, y_pred, **_):
    return float(np.sqrt(np.mean((_arr(y_true) - _arr(y_pred)) ** 2)))


def pinball(y_true, y_pred, q=0.5, **_):
    """Quantile (pinball) loss at quantile q; scored on the q__<q> prediction column when there is one."""
    import numpy as _np
    d = _np.asarray(y_true, float) - _np.asarray(y_pred, float)
    return float(_np.mean(_np.maximum(q * d, (q - 1) * d)))


def mae(y_true, y_pred, **_):
    return float(np.mean(np.abs(_arr(y_true) - _arr(y_pred))))


def r2(y_true, y_pred, **_):
    y, p = _arr(y_true), _arr(y_pred)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


# ------------------------------------------------------------------ forecasting
def wape(y_true, y_pred, **_):
    y, p = _arr(y_true), _arr(y_pred)
    return float(np.sum(np.abs(y - p)) / np.sum(np.abs(y)))


def bias(y_true, y_pred, **_):
    y, p = _arr(y_true), _arr(y_pred)
    return float(np.sum(p - y) / np.sum(np.abs(y)))


def mase(y_true, y_pred, groups=None, order=None, **_):
    """MAE scaled by the in-sample one-step naive MAE within each series."""
    y, p = _arr(y_true), _arr(y_pred)
    g = np.zeros(len(y)) if groups is None else np.asarray(groups)
    o = np.arange(len(y)) if order is None else np.asarray(order)
    diffs = []
    for key in np.unique(g):
        m = g == key
        yy = y[m][np.argsort(o[m], kind="mergesort")]
        if len(yy) > 1:
            diffs.append(np.abs(np.diff(yy)))
    scale = np.mean(np.concatenate(diffs)) if diffs else np.nan
    return float(np.mean(np.abs(y - p)) / scale)


# ------------------------------------------------------------------ ranking
def _per_query(y_true, y_score, groups, row_ids):
    y, s = _arr(y_true), _arr(y_score)
    g = np.asarray(groups)
    r = np.arange(len(y)) if row_ids is None else np.asarray(row_ids)
    # Sort by query, then score descending, then row_id ascending: ties broken by row_id.
    order = np.lexsort((r, -s, g))
    y, g = y[order], g[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(g)]
    for a, b in zip(starts, ends):
        yield y[a:b]


def ndcg(y_true, y_score, groups, row_ids=None, k: int = 10, **_):
    vals = []
    for rel in _per_query(y_true, y_score, groups, row_ids):
        disc = 1.0 / np.log2(np.arange(2, min(k, len(rel)) + 2))
        dcg = np.sum((2 ** rel[:k] - 1) * disc)
        ideal = np.sort(rel)[::-1]
        idcg = np.sum((2 ** ideal[:k] - 1) * disc)
        if idcg > 0:
            vals.append(dcg / idcg)
    return float(np.mean(vals)) if vals else 0.0


def map_at(y_true, y_score, groups, row_ids=None, k: int = 10, **_):
    vals = []
    for rel in _per_query(y_true, y_score, groups, row_ids):
        hit = (rel[:k] > 0).astype(float)
        n_rel = int((rel > 0).sum())
        if n_rel == 0:
            continue
        prec = np.cumsum(hit) / np.arange(1, len(hit) + 1)
        vals.append(float(np.sum(prec * hit) / min(k, n_rel)))
    return float(np.mean(vals)) if vals else 0.0


def recall_at(y_true, y_score, groups, row_ids=None, k: int = 10, **_):
    vals = []
    for rel in _per_query(y_true, y_score, groups, row_ids):
        n_rel = int((rel > 0).sum())
        if n_rel:
            vals.append(float((rel[:k] > 0).sum() / n_rel))
    return float(np.mean(vals)) if vals else 0.0


# ------------------------------------------------------------------ registry
# name -> (function, direction, kind). kind tells evaluate.py what predictions it needs.
METRICS = {
    "roc_auc": (roc_auc, "higher", "binary_score"),
    "pr_auc": (pr_auc, "higher", "binary_score"),
    "log_loss": (log_loss, "lower", "proba"),
    "accuracy": (accuracy, "higher", "proba"),
    "macro_f1": (macro_f1, "higher", "proba"),
    "calibration_error": (calibration_error, "lower", "binary_score"),
    "rmse": (rmse, "lower", "value"),
    "mae": (mae, "lower", "value"),
    "pinball": (pinball, "lower", "quantile"),
    "r2": (r2, "higher", "value"),
    "wape": (wape, "lower", "value"),
    "bias": (bias, "none", "value"),
    "mase": (mase, "lower", "series"),
    "ndcg": (ndcg, "higher", "ranking"),
    "map": (map_at, "higher", "ranking"),
    "recall": (recall_at, "higher", "ranking"),
}


def custom_metric(name: str):
    """Custom metrics, referenced as custom:<fn>: a function in eval/custom_metrics.py (the project's own file,
    frozen with eval/; set fn.direction = "lower" / fn.kind as needed), or one defined in this file."""
    fn = None
    try:
        import importlib
        fn = getattr(importlib.import_module("eval.custom_metrics"), name, None)
    except ModuleNotFoundError:
        pass
    fn = fn or globals().get(name)
    if fn is None or not callable(fn):
        raise KeyError(f"custom metric '{name}' is not defined in eval/custom_metrics.py")
    return fn, getattr(fn, "direction", "higher"), getattr(fn, "kind", "value")


def resolve(name: str):
    """'ndcg@10' -> (fn with k bound, direction, kind)."""
    if name.startswith("custom:"):
        return custom_metric(name.split(":", 1)[1])
    base, _, k = name.partition("@")
    if base not in METRICS:
        raise KeyError(f"unknown metric '{name}'")
    fn, direction, kind = METRICS[base]
    if base == "pinball":
        q = float(k or 0.5)
        return (lambda *a, _fn=fn, **kw: _fn(*a, q=q, **kw)), direction, kind
    if k:
        kk = int(k)
        return (lambda *a, _fn=fn, **kw: _fn(*a, k=kk, **kw)), direction, kind
    return fn, direction, kind
