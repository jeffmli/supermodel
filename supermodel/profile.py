"""Schema-only profile of a data source, and evaluation-design suggestions.

Before freeze nothing may study target relationships (rows may end up in the
holdout), so this looks at structure only: columns, dtypes, row count, ID
uniqueness, repeated entities and time range.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_source(path) -> pd.DataFrame:
    p = str(path)
    if p.endswith(".parquet"):
        return pd.read_parquet(p)
    if p.endswith(".csv"):
        return pd.read_csv(p)
    raise ValueError(f"unsupported data file '{p}' (use .parquet or .csv)")


def _is_text(s: pd.Series) -> bool:
    """Text columns: object dtype under pandas 2, str dtype under pandas 3."""
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def _looks_like_id(name: str) -> bool:
    n = name.lower()
    return n == "id" or n.endswith("_id") or n.endswith("id") and len(n) <= 6


def schema_profile(path, target: str | None = None) -> dict:
    df = read_source(path)
    cols = []
    for c in df.columns:
        s = df[c]
        info = {"name": c, "dtype": str(s.dtype), "n_unique": int(s.nunique(dropna=True)),
                "missing_frac": round(float(s.isna().mean()), 4)}
        if _looks_like_id(c):
            info["id_like"] = True
            info["unique_per_row"] = bool(s.nunique() == len(s))
            info["mean_rows_per_value"] = round(len(s) / max(1, s.nunique()), 2)
        if pd.api.types.is_datetime64_any_dtype(s) or (_is_text(s) and c.lower() in ("date", "time", "timestamp", "ds")):
            t = pd.to_datetime(s, errors="coerce")
            if t.notna().mean() > 0.9:
                info["time_range"] = [str(t.min()), str(t.max())]
                info["is_time"] = True
        cols.append(info)
    prof = {"source": str(path), "n_rows": int(len(df)), "n_columns": int(df.shape[1]), "columns": cols}
    prof["repeated_entities"] = [c["name"] for c in cols if c.get("id_like") and not c.get("unique_per_row")]
    prof["time_columns"] = [c["name"] for c in cols if c.get("is_time")]
    if target and target in df.columns:
        prof["target"] = {"name": target, "dtype": str(df[target].dtype), "n_unique": int(df[target].nunique())}
    return prof


def render_profile(prof: dict) -> str:
    lines = [f"Source: {prof['source']} — {prof['n_rows']} rows × {prof['n_columns']} columns", ""]
    for c in prof["columns"]:
        extra = []
        if c.get("id_like"):
            extra.append("unique per row" if c["unique_per_row"] else f"repeats ~{c['mean_rows_per_value']}× per value")
        if c.get("time_range"):
            extra.append(f"time {c['time_range'][0]} → {c['time_range'][1]}")
        if c["missing_frac"]:
            extra.append(f"{c['missing_frac']:.1%} missing")
        lines.append(f"- {c['name']}: {c['dtype']}, {c['n_unique']} unique" + (f" ({'; '.join(extra)})" if extra else ""))
    if prof["repeated_entities"]:
        lines += ["", f"Repeated entities: {', '.join(prof['repeated_entities'])}"]
    return "\n".join(lines)


def suggest(prof: dict, task_type: str, *, target: str, entity_col: str | None = None,
            time_col: str | None = None, query_col: str | None = None, n_classes: int | None = None) -> dict:
    """Suggest split, holdout and metric from the intake answers and data structure.
    Returns {section: (value, reason)}. Never applied without the modeler confirming."""
    entity = entity_col or (prof["repeated_entities"][0] if prof.get("repeated_entities") else None)
    tcol = time_col or (prof["time_columns"][0] if prof.get("time_columns") else None)
    n_classes = n_classes or (prof.get("target") or {}).get("n_unique")
    if task_type == "forecasting" or (task_type != "ranking" and time_col):
        return {
            "split": ({"policy": "time", "time_col": tcol, "n_folds": 3, "val_window": "90d", "gap": "7d"},
                      "time order matters: train on the past, validate on later windows, with a gap as embargo "
                      "(val_size or period_col size folds by rows or season instead)"),
            "holdout": ({"method": "last_window", "window": "90d"}, "time splits need the most recent window held out"),
            "metric": ({"primary": "wape", "aggregation": "fold_mean", "direction": "lower", "secondary": ["mase", "bias"]},
                       "WAPE is scale-free and robust to zeros; MASE compares with a naive forecast"),
        }
    if task_type == "ranking":
        q = query_col or entity
        return {
            "split": ({"policy": "group", "group_col": q, "n_folds": 5}, "all items of a query must stay together"),
            "holdout": ({"method": "group", "frac": 0.15, "seed": 42}, "hold out whole queries"),
            "metric": ({"primary": "ndcg@10", "aggregation": "fold_mean", "direction": "higher",
                        "secondary": ["map@10", "recall@10"]}, "NDCG@10 rewards getting the top of each list right"),
        }
    if task_type == "classification":
        multi = bool(n_classes and n_classes > 2)
        metric = ({"primary": "macro_f1", "aggregation": "fold_mean", "direction": "higher", "secondary": ["log_loss"]},
                  "macro F1 weighs every class equally") if multi else \
                 ({"primary": "roc_auc", "aggregation": "fold_mean", "direction": "higher",
                   "secondary": ["log_loss", "pr_auc"]}, "ROC AUC is threshold-free; log loss and PR AUC watch calibration and the rare class")
        if entity:
            return {
                "split": ({"policy": "stratified_group", "group_col": entity, "stratify_col": target, "n_folds": 5, "seed": 42},
                          f"rows repeat per {entity}: keep each {entity} in one fold, and stratify the class balance"),
                "holdout": ({"method": "stratified_group", "frac": 0.15, "seed": 42},
                            f"no {entity} may appear in both dev and holdout"),
                "metric": metric,
            }
        return {
            "split": ({"policy": "stratified", "stratify_col": target, "n_folds": 5, "seed": 42},
                      "rows look independent; stratify to keep class balance per fold"),
            "holdout": ({"method": "stratified", "frac": 0.15, "seed": 42}, "stratified random holdout"),
            "metric": metric,
        }
    # regression / custom
    metric = ({"primary": "rmse", "aggregation": "fold_mean", "direction": "lower", "secondary": ["mae", "r2"]},
              "RMSE penalizes large errors; MAE and R² for context")
    if entity:
        return {
            "split": ({"policy": "group", "group_col": entity, "n_folds": 5},
                      f"rows repeat per {entity}: keep each {entity} in one fold"),
            "holdout": ({"method": "group", "frac": 0.15, "seed": 42}, f"no {entity} in both dev and holdout"),
            "metric": metric,
        }
    return {
        "split": ({"policy": "random", "n_folds": 5, "seed": 42}, "rows look independent"),
        "holdout": ({"method": "random", "frac": 0.15, "seed": 42}, "random holdout"),
        "metric": metric,
    }


def source_path(root: Path, source: str) -> Path:
    p = Path(source)
    return p if p.is_absolute() else Path(root) / p
