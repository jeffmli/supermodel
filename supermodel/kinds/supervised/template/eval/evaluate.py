"""The only scoring entry point. Frozen with the rest of eval/.

    evaluate(predictions, split="dev") -> dict

Predictions are a DataFrame keyed by row_id (plus the fold column for dev: a row that validates in
several folds, as in repeated CV, has one prediction per fold) with
  * binary classification: `pred` = probability of the positive class
  * multiclass: `proba__<class>` columns in the manifest's fixed class order
  * everything else: `pred`
Malformed predictions raise PredictionError: a crash, never a score.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

try:  # imported as the `eval` package from the project root
    from eval import metrics as M
except ImportError:  # pragma: no cover - direct script use
    import metrics as M  # type: ignore

EVAL_DIR = Path(__file__).resolve().parent


class PredictionError(ValueError):
    """Predictions that cannot be scored."""


def load_manifest(root: Path | None = None) -> dict:
    root = Path(root) if root else EVAL_DIR.parent
    return json.loads((root / "eval" / "manifest.json").read_text())


def load_dev_truth(root: Path | None = None) -> pd.DataFrame:
    root = Path(root) if root else EVAL_DIR.parent
    return pd.read_parquet(root / "eval" / "splits" / "dev.parquet")


def load_validation_pairs(dev: pd.DataFrame, root: Path | None = None) -> pd.DataFrame:
    """(row_id, fold) for every validation row of every fold, from the membership table when there is one."""
    root = Path(root) if root else EVAL_DIR.parent
    mem_path = root / "eval" / "splits" / "folds.parquet"
    if not mem_path.exists():
        return dev.loc[dev["fold"] >= 0, ["row_id", "fold"]]
    mem = pd.read_parquet(mem_path)
    parts = [pd.DataFrame({"row_id": mem.loc[mem[c] == 2, "row_id"].to_numpy(), "fold": int(c[1:])})
             for c in mem.columns if c != "row_id"]
    return pd.concat(parts, ignore_index=True)


def _pred_columns(manifest: dict) -> list[str]:
    classes = manifest.get("classes")
    if manifest["config"]["task"]["type"] == "classification" and classes and len(classes) > 2:
        return [f"proba__{c}" for c in classes]
    return ["pred"]


def validate_predictions(pred: pd.DataFrame, truth: pd.DataFrame, manifest: dict, split: str) -> pd.DataFrame:
    if not isinstance(pred, pd.DataFrame):
        raise PredictionError("predictions must be a pandas DataFrame")
    if "row_id" not in pred.columns:
        raise PredictionError("predictions have no row_id column")
    key = ["row_id", "fold"] if split == "dev" else ["row_id"]
    if split == "dev" and "fold" not in pred.columns:
        raise PredictionError("dev predictions need the fold column")
    if pred.duplicated(key).any():
        raise PredictionError(f"{int(pred.duplicated(key).sum())} duplicate {'/'.join(key)} values in predictions")
    expected = set(map(tuple, truth[key].to_numpy().tolist()))
    got = set(map(tuple, pred[key].to_numpy().tolist()))
    if got != expected:
        what = "(row_id, fold) pairs" if split == "dev" else "row_id values"
        raise PredictionError(f"{what} do not match the {split} split's frozen fold assignment: "
                              f"{len(expected - got)} missing, {len(got - expected)} unexpected")
    cols = _pred_columns(manifest)
    missing = [c for c in cols if c not in pred.columns]
    if missing:
        raise PredictionError(f"prediction columns missing: {missing}")
    extra = [c for c in pred.columns if c.startswith("proba__") and c not in cols]
    if extra or (len(cols) > 1 and [c for c in pred.columns if c.startswith("proba__")] != cols):
        raise PredictionError(f"probability columns must be exactly {cols} in that order")
    cols = cols + [c for c in pred.columns if c.startswith("q__")]
    vals = pred[cols].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise PredictionError("predictions contain NaN or infinite values")
    task = manifest["config"]["task"]["type"]
    if task == "classification":
        if (vals < 0).any() or (vals > 1).any():
            raise PredictionError("probabilities must lie in [0, 1]")
        if len(cols) > 1 and not np.allclose(vals.sum(axis=1), 1.0, atol=1e-6):
            raise PredictionError("multiclass probabilities must sum to 1 per row")
    return truth.merge(pred, on=key, how="left", suffixes=("", "_pred"))


def _score(name: str, df: pd.DataFrame, manifest: dict) -> float:
    cfg = manifest["config"]
    task = cfg["task"]
    fn, _, kind = M.resolve(name)
    target = task["target"]
    classes = manifest.get("classes")
    y = df[target].to_numpy()
    if task["type"] == "classification":
        idx = pd.Series(range(len(classes)), index=[str(c) for c in classes])
        y_idx = idx.loc[[str(v) for v in y]].to_numpy()
        if len(classes) > 2:
            proba = df[[f"proba__{c}" for c in classes]].to_numpy(dtype=float)
            return fn(y_idx, proba)
        return fn(y_idx, df["pred"].to_numpy(dtype=float))
    if kind == "quantile":
        col = f"q__{float(name.partition('@')[2] or 0.5)}"
        col = col if col in df.columns else next((c for c in df.columns if c.startswith("q__")
                                                  and float(c[3:]) == float(col[3:])), "pred")
        return fn(y, df[col].to_numpy(dtype=float))
    p = df["pred"].to_numpy(dtype=float)
    if kind == "ranking":
        return fn(y, p, groups=df[task["query_col"]].to_numpy(), row_ids=df["row_id"].to_numpy())
    if kind == "series":
        series = task.get("series_col") or (task.get("id_cols") or [None])[0]
        order = task.get("time_col") or (cfg.get("split") or {}).get("time_col")
        return fn(y, p, groups=df[series].to_numpy() if series else None,
                  order=df[order].to_numpy() if order else None)
    return fn(y, p)


def _summarize(name: str, df: pd.DataFrame, manifest: dict, split: str, aggregation: str) -> dict:
    if split == "holdout":
        v = _score(name, df, manifest)
        return {"name": name, "value": v, "std": None, "per_fold": None}
    folds = sorted(int(k) for k in df["fold"].unique())
    per_fold = [_score(name, df[df["fold"] == k], manifest) for k in folds]
    std = float(np.std(per_fold, ddof=1)) if len(per_fold) > 1 else 0.0
    value = _score(name, df, manifest) if aggregation == "pooled" else float(np.mean(per_fold))
    return {"name": name, "value": float(value), "std": std, "per_fold": [float(x) for x in per_fold]}


TRAIN_SCORE_MAX_ROWS = 100_000


def score_training(pred: pd.DataFrame, truth: pd.DataFrame, cfg: dict, classes=None) -> dict:
    """In-sample scores on a fold's own training rows, with the same metrics as validation, so a run
    can report train beside validation (overfitting). `truth` has row_id, the target and meta columns.
    Metrics that fail on a training sample are reported as None."""
    df = truth.merge(pred, on="row_id", how="inner")
    m = cfg["metric"]
    if m.get("filter"):
        try:
            df = df.query(m["filter"])
        except Exception:  # noqa: BLE001
            pass
    manifest = {"config": cfg, "classes": list(classes) if classes is not None else None}
    out = {}
    for name in [m["primary"]] + list(m.get("secondary") or []):
        try:
            out[name] = float(_score(name, df, manifest))
        except Exception:  # noqa: BLE001 - e.g. a ranking metric without groups in the sample
            out[name] = None
    return out


def score_training_folds(train_preds: pd.DataFrame, dev: pd.DataFrame, cfg: dict, classes=None) -> list[dict]:
    """Per-fold in-sample scores from the training-row predictions a run wrote (train_oof.parquet)."""
    keep = ["row_id", cfg["task"]["target"]] + [c for c in dev.columns
                                               if c in _meta_columns(cfg) and c not in ("row_id", "fold")]
    truth = dev[list(dict.fromkeys(keep))]
    return [{"fold": int(k), "train_score": score_training(part.drop(columns=["fold"]), truth, cfg, classes)}
            for k, part in train_preds.groupby("fold")]


def _meta_columns(cfg: dict) -> list[str]:
    from supermodel import config as C
    return C.meta_columns(cfg)


def train_summary(fold_info: list | None, cfg: dict) -> dict | None:
    """Mean train score per metric across folds (each entry has a "train_score" mapping)."""
    folds = [f.get("train_score") for f in fold_info or [] if f.get("train_score")]
    if not folds:
        return None
    names = list(dict.fromkeys(k for f in folds for k in f))
    summary = {}
    for name in names:
        vals = [f.get(name) for f in folds]
        ok = [v for v in vals if v is not None]
        summary[name] = {"value": float(np.mean(ok)) if ok else None, "per_fold": vals}
    return summary


def evaluate(predictions: pd.DataFrame, split: str = "dev", y_true: pd.DataFrame | None = None,
             root: Path | None = None) -> dict:
    """Score predictions against the frozen split.

    For split="holdout" the caller (only `supermodel promote`) supplies `y_true`: a
    frame with row_id, the target, and any meta columns needed for grouping.
    """
    manifest = load_manifest(root)
    cfg = manifest["config"]
    if split == "dev":
        dev = load_dev_truth(root)
        keep = ["row_id", cfg["task"]["target"]] + [c for c in manifest["meta_columns"]
                                                     if c in dev.columns and c not in ("row_id", "fold")]
        truth = load_validation_pairs(dev, root).merge(dev[list(dict.fromkeys(keep))], on="row_id", how="left")
    elif split == "holdout":
        if y_true is None:
            raise PredictionError("holdout scoring needs y_true (only `supermodel promote` holds it)")
        truth = y_true
    else:
        raise PredictionError(f"unknown split '{split}'")
    merged = validate_predictions(predictions, truth, manifest, split)
    m = cfg["metric"]
    if m.get("filter"):  # score only the rows the modeler cares about, e.g. "season_type == 'REG'"
        try:
            merged = merged.query(m["filter"])
        except Exception as exc:  # noqa: BLE001
            raise PredictionError(f"metric.filter {m['filter']!r} could not be applied ({exc}); it can use the "
                                  "target and the meta columns (id, time, group columns)") from None
        if merged.empty:
            raise PredictionError(f"metric.filter {m['filter']!r} leaves no rows to score")
    agg = m.get("aggregation", "fold_mean")
    out = {
        "split": split,
        "eval_version": manifest["eval_version"],
        "n_rows": int(len(merged)),
        "primary": _summarize(m["primary"], merged, manifest, split, agg),
        "direction": m["direction"],
        "aggregation": agg,
        "secondary": {s: _summarize(s, merged, manifest, split, agg) for s in m.get("secondary", []) or []},
    }
    segs = m.get("segments") or []
    if segs:
        out["segments"] = {}
        for col in segs:
            out["segments"][col] = {}
            for val, part in merged.groupby(col):
                try:
                    out["segments"][col][str(val)] = _score(m["primary"], part, manifest)
                except ValueError:
                    out["segments"][col][str(val)] = None
    return out
