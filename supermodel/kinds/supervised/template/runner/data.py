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
    """Yield (k, train_mask, val_mask) for each fold, honoring time gaps."""
    import importlib
    bs = importlib.import_module("eval.build_splits")
    for k in range(plan["n_folds"]):
        yield k, bs.training_mask(dev, plan, k), (dev["fold"] == k).to_numpy()


def inner_split_spec(cfg: dict, seed: int = 0):
    from modeling.base import InnerSplitSpec
    s = cfg["split"]
    pol = s["policy"]
    return InnerSplitSpec(policy=pol, group_col=s.get("group_col"), time_col=s.get("time_col"),
                          stratify=pol in ("stratified", "stratified_group"), gap=s.get("gap"), seed=seed)


def prediction_frame(model, X, meta, task_type: str, classes=None) -> pd.DataFrame:
    """Predictions in the evaluate.py format, indexed by row_id. Rejects output whose
    index doesn't match the input rows."""
    if task_type == "classification":
        proba = model.predict_proba(X, meta)
        if not proba.index.equals(X.index):
            raise ValueError("prediction index does not match the input row_ids")
        cls = list(model.classes_)
        if len(cls) <= 2:
            out = pd.DataFrame({"pred": proba.iloc[:, -1].to_numpy(dtype=float)}, index=X.index)
        else:
            out = pd.DataFrame({f"proba__{c}": proba.iloc[:, i].to_numpy(dtype=float) for i, c in enumerate(cls)},
                               index=X.index)
    else:
        p = model.predict(X, meta)
        if not p.index.equals(X.index):
            raise ValueError("prediction index does not match the input row_ids")
        out = pd.DataFrame({"pred": pd.Series(p).to_numpy(dtype=float)}, index=X.index)
    out.insert(0, "row_id", X.index.to_numpy())
    return out.reset_index(drop=True)
