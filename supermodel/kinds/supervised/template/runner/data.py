"""Loading frozen splits and cutting frames into X / y / meta. Pinned."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from supermodel import config as C

ROOT = Path(__file__).resolve().parents[1]


def load_cfg(root: Path = ROOT) -> dict:
    return C.load(root, complete=True)


def load_manifest(root: Path = ROOT) -> dict:
    return json.loads((root / "eval" / "manifest.json").read_text())


def load_dev(root: Path = ROOT) -> pd.DataFrame:
    return pd.read_parquet(root / "eval" / "splits" / "dev.parquet")


def load_fold_plan(root: Path = ROOT) -> dict:
    """The fold plan, read by the loader frozen with the split code (format and hash checked)."""
    import importlib
    bs = importlib.import_module("eval.build_splits")
    if hasattr(bs, "load_plan"):
        return bs.load_plan(root)
    return json.loads((root / "eval" / "splits" / "folds.json").read_text())


def split_frame(df: pd.DataFrame, cfg: dict, feature_cols: list[str] | None = None, with_target: bool = True):
    """Return (X, y, meta), all indexed by row_id. X never contains the target, fold,
    row_id or meta columns unless explicitly listed as features."""
    feats = feature_cols if feature_cols is not None else C.feature_columns(
        [c for c in df.columns if c != "fold"], cfg)
    target = cfg["task"]["target"]
    if target in feats:
        raise ValueError("the target can never be a feature")
    idx = pd.Index(df["row_id"].to_numpy(), name="row_id")
    X = df[feats].copy()
    X.index = idx
    meta_cols = [c for c in C.meta_columns(cfg) if c in df.columns]
    meta = df[meta_cols].copy()
    meta.index = idx
    y = None
    if with_target and target in df.columns:
        y = df[target].copy()
        y.index = idx
        y.name = target
    return X, y, meta


def folds(dev: pd.DataFrame, plan: dict):
    """Yield (k, train_mask, val_mask) for each fold from the membership table (the one fold model)."""
    import importlib
    bs = importlib.import_module("eval.build_splits")
    for k in range(plan["n_folds"]):
        if "_membership" in plan:
            tr, va = bs.fold_masks(dev, plan, k)
        else:  # frozen before the membership table existed (training_mask fails closed on anything unknown)
            tr, va = bs.training_mask(dev, plan, k), (dev["fold"] == k).to_numpy()
        yield k, tr, va


def inner_split_spec(cfg: dict, seed: int = 0):
    from modeling.base import InnerSplitSpec
    s = cfg["split"]
    pol = s["policy"]
    return InnerSplitSpec(policy=pol, group_col=s.get("group_col"), time_col=s.get("time_col"),
                          stratify=pol in ("stratified", "stratified_group"), gap=s.get("gap"), seed=seed)


def prediction_frame(model, X, meta, task_type: str, classes=None, history=None, quantiles=None) -> pd.DataFrame:
    """Predictions in the evaluate.py format, indexed by row_id. Rejects output whose
    index doesn't match the input rows. `history` (actuals before a forecast origin) is
    passed through only under rolling-origin evaluation. With task.quantiles, the model's
    predict_quantiles(X, meta, quantiles) adds one `q__<q>` column per quantile."""
    extra = {} if history is None else {"history": history}
    if task_type == "classification":
        proba = model.predict_proba(X, meta, **extra)
        if not proba.index.equals(X.index):
            raise ValueError("prediction index does not match the input row_ids")
        cls = list(model.classes_)
        if len(cls) <= 2:
            out = pd.DataFrame({"pred": proba.iloc[:, -1].to_numpy(dtype=float)}, index=X.index)
        else:
            out = pd.DataFrame({f"proba__{c}": proba.iloc[:, i].to_numpy(dtype=float) for i, c in enumerate(cls)},
                               index=X.index)
    else:
        p = model.predict(X, meta, **extra)
        if not p.index.equals(X.index):
            raise ValueError("prediction index does not match the input row_ids")
        out = pd.DataFrame({"pred": pd.Series(p).to_numpy(dtype=float)}, index=X.index)
        if quantiles:
            fn = getattr(model, "predict_quantiles", None)
            if fn is None:
                raise ValueError("task.quantiles is set but the model has no predict_quantiles(X, meta, quantiles)")
            q = fn(X, meta, list(quantiles), **extra)
            if not q.index.equals(X.index) or list(q.columns) != list(quantiles):
                raise ValueError("predict_quantiles must return one column per quantile, in order, indexed by row_id")
            for c in quantiles:
                out[f"q__{c}"] = q[c].to_numpy(dtype=float)
    out.insert(0, "row_id", X.index.to_numpy())
    return out.reset_index(drop=True)


def rolling_predictions(model, frame: pd.DataFrame, blocks, cfg: dict, feature_cols, task_type: str) -> pd.DataFrame:
    """Predict each rolling-origin block of `frame`, giving the model only the actuals before
    that block's origin. `blocks` yields (origin, block_mask, history_mask) over frame's rows."""
    from modeling.base import History
    parts = []
    for _, block, hist in blocks:
        if (block & hist).any():
            raise ValueError("rolling-origin history overlaps the rows being forecast")
        Xb, _, mb = split_frame(frame[block], cfg, feature_cols=feature_cols, with_target=False)
        hX, hy, hm = split_frame(frame[hist], cfg, feature_cols=feature_cols)
        parts.append(prediction_frame(model, Xb, mb, task_type, history=History(hX, hy, hm),
                                      quantiles=cfg["task"].get("quantiles")))
    if not parts:
        raise ValueError("no rows to forecast")
    return pd.concat(parts, ignore_index=True)
