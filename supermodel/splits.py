"""`supermodel splits`: preview folds, suggest splits from the data's shape, warn about drift.

Previews never freeze anything. Every suggestion is built against the data and run through the
same checks as freeze before it is shown.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from supermodel import config as C


def _bs(root: Path):
    from supermodel.modeler import _import_project
    from supermodel import scaffold
    scaffold.refresh_engine_files(root)
    return _import_project(root, "eval.build_splits")


def _source(root: Path, cfg: dict, bs) -> pd.DataFrame:
    src = Path(cfg["data"]["source"])
    return bs.load_source(src if src.is_absolute() else root / src)


def _merge(cfg: dict, changes: dict | None) -> dict:
    out = dict(cfg)
    for sec, val in (changes or {}).items():
        if sec not in ("split", "holdout"):
            raise ValueError(f"--set takes split and holdout sections only (got '{sec}')")
        out[sec] = val if not isinstance(out.get(sec), dict) or "folds" in val or "policy" in val or \
            "by" in val or "method" in val else {**out[sec], **val}
    return out


def load_cfg(root: Path, changes: dict | None = None) -> dict:
    from supermodel.modeler import _strip_markers
    cfg = C.parse(_strip_markers(C.read_text(root)))
    cfg = _merge(cfg, changes)
    return C.validate(cfg, complete=False)


def try_build(bs, df: pd.DataFrame, cfg: dict):
    """(result, None) if the split builds and passes every check, else (None, message)."""
    try:
        res = bs.build(df, cfg)
        bs.check(res, cfg)
        return res, None
    except (bs.SplitError, ValueError, KeyError) as exc:
        return None, str(exc)


def preview(root: Path, changes: dict | None = None) -> int:
    root = Path(root)
    cfg = load_cfg(root, changes)
    bs = _bs(root)
    df = _source(root, cfg, bs)
    for w in drift_warnings(root, cfg, df):
        print(f"drift: {w}")
    res, err = try_build(bs, df, cfg)
    if err:
        print(f"split refused: {err}")
        return 2
    print(bs.format_table(res.summary))
    extra = fold_stats(res.summary)
    if extra:
        print(extra)
    return 0


def fold_stats(summary: dict) -> str:
    """What the fold table leaves out but the summary has: each validation fold's class balance (is the
    stratification doing its job?) and entity overlaps (must be 0). Display only, from the pinned
    builder's own summary."""
    lines = []
    bal = [(f["fold"], f["val_class_balance"]) for f in summary.get("folds", []) if f.get("val_class_balance")]
    if bal:
        classes = sorted({c for _, b in bal for c in b}, key=str)
        lines.append("validation class balance: " + "; ".join(
            f"fold {k} " + " ".join(f"{c}:{b.get(c, 0.0):.2f}" for c in classes) for k, b in bal))
    for key, label in (("entities_dev_and_holdout", "entities in both dev and holdout"),
                       ("groups_in_multiple_val_folds", "entities in more than one validation fold")):
        if key in summary:
            lines.append(f"{label}: {summary[key]}" + ("" if summary[key] == 0 else "  <- should be 0"))
    return "\n".join(lines)


# ------------------------------------------------------------------ suggestions from the data's shape
def _order_col(df: pd.DataFrame, task: dict) -> str | None:
    if task.get("time_col") in df.columns:
        return task["time_col"]
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
    for c in df.columns:
        if df[c].dtype == object and c.lower() in ("date", "time", "timestamp", "datetime", "day", "ds"):
            return c
    return None


def _period_cols(df: pd.DataFrame, o: pd.Series, exclude: set) -> list[str]:
    """Low-cardinality columns whose values occupy disjoint stretches of time (season, term, quarter)."""
    out = []
    for c in df.columns:
        if c in exclude or o.name == c:
            continue
        n = df[c].nunique()
        if not 3 <= n <= 60:
            continue
        rng = o.groupby(df[c].to_numpy()).agg(["min", "max"]).sort_values("min")
        if (rng["min"].to_numpy()[1:] > rng["max"].to_numpy()[:-1]).all():
            out.append(c)
    return out


def _entity_col(df: pd.DataFrame, task: dict, o_col: str | None) -> str | None:
    for c in (task.get("id_cols") or []) + [task.get("series_col"), task.get("query_col")]:
        if c and c in df.columns and df[c].nunique() < len(df):
            return c
    for c in df.columns:
        if c in (o_col, task.get("target")) or pd.api.types.is_float_dtype(df[c]):
            continue
        n = df[c].nunique()
        if 10 <= n <= len(df) / 3 and any(k in c.lower() for k in ("id", "user", "customer", "entity", "team",
                                                                      "player", "account", "patient", "store")):
            return c
    return None


def candidates(df: pd.DataFrame, task: dict) -> list[tuple[str, str, dict, dict]]:
    """(name, why, split, holdout) proposals from the data's shape, before test-building."""
    target = task.get("target")
    o_col = _order_col(df, task)
    ent = _entity_col(df, task, o_col)
    out = []
    strat = None
    if task.get("type") == "classification" and target in df.columns:
        minority = df[target].value_counts(normalize=True).min()
        strat = target if minority < 0.2 else None
    if o_col:
        o = pd.to_datetime(df[o_col]) if df[o_col].dtype == object else df[o_col]
        uo = np.sort(pd.unique(o.dropna()))
        diffs = np.diff(uo)
        cadence = np.median(diffs) if len(diffs) else None
        for pc in _period_cols(df, o, {target, ent}):
            out.append((f"one fold per {pc}", f"'{pc}' values occupy separate stretches of '{o_col}' (blocks with "
                        "breaks between them), so each fold validates one whole block and trains on earlier ones",
                        {"folds": "period", "column": pc, "order_by": o_col},
                        {"by": "period", "column": pc, "size": 1}))
        if cadence is not None and len(diffs) and (diffs > 20 * cadence).any():
            starts = uo[1:][diffs > 20 * cadence]
            cuts = [pd.Timestamp(x).date().isoformat() if hasattr(pd.Timestamp(x), "date") else x for x in starts]
            if len(cuts) >= 2:
                out.append(("cutoffs at the breaks", f"'{o_col}' has {len(cuts)} long breaks (an offseason or "
                            "shutdowns); blocks start after each break",
                            {"folds": "cutoffs", "cutoffs": cuts[:-1], "order_by": o_col},
                            {"by": "cutoffs", "cutoffs": [cuts[-1]]}))
        out.append(("row blocks over time", f"ordered by '{o_col}': 3 validation blocks of 15% of rows each, "
                    "equal sizes even when the data is irregular",
                    {"folds": "rows", "size": 0.15, "n_folds": 3, "order_by": o_col}, {"by": "rows", "size": 0.15}))
        if pd.api.types.is_datetime64_any_dtype(o):
            span_days = (o.max() - o.min()).days
            win = max(1, span_days // 8)
            out.append(("calendar windows", f"ordered by '{o_col}': 3 validation windows of {win} days",
                        {"folds": "window", "size": f"{win}d", "n_folds": 3, "order_by": o_col},
                        {"by": "window", "size": f"{win}d"}))
        if ent:
            out.append((f"over time, unseen {ent}", f"rows repeat per '{ent}': validate on later rows of entities "
                        "the fold never trained on",
                        {"folds": "rows", "size": 0.15, "n_folds": 3, "order_by": o_col, "keep_apart": ent,
                         "on_degenerate": "drop"}, {"by": "rows", "size": 0.15}))
    else:
        if ent:
            out.append((f"groups of {ent}", f"rows repeat per '{ent}': whole entities stay on one side",
                        {"folds": "group", "column": ent, "n_folds": 5, **({"stratify": strat} if strat else {})},
                        {"by": "group", "column": ent, "size": 0.15}))
    if not o_col and not ent:
        out.append(("random folds" + (" (stratified)" if strat else ""),
                    "rows look independent" + (f"; '{target}' is imbalanced, so folds keep its balance" if strat else ""),
                    {"folds": "random", "n_folds": 5, **({"stratify": strat, "repeats": 2 if len(df) < 5000 else 1}
                                                         if strat else {})},
                    {"by": "random", "size": 0.15, **({"stratify": strat} if strat else {})}))
    for c in df.columns:
        if c.lower() in ("fold", "folds", "fold_id", "cv_fold", "split_id"):
            out.append((f"external folds in '{c}'", f"'{c}' looks like fold assignments made outside this project",
                        {"folds": "column", "column": c, **({"order_by": o_col} if o_col else {})},
                        {"by": "rows", "size": 0.15} if o_col else {"by": "random", "size": 0.15}))
    return out


def suggest(df: pd.DataFrame, cfg: dict, bs) -> list[dict]:
    """Proposals that build and pass every check, each with its fold table."""
    out = []
    for name, why, split, holdout in candidates(df, cfg.get("task") or {}):
        trial = {**cfg, "split": split, "holdout": holdout}
        res, err = try_build(bs, df, trial)
        if res is not None:
            out.append({"name": name, "why": why, "split": split, "holdout": holdout,
                        "table": bs.format_table(res.summary)})
    return out


def print_suggestions(root: Path) -> int:
    import yaml
    root = Path(root)
    cfg = load_cfg(root)
    bs = _bs(root)
    df = _source(root, cfg, bs)
    found = suggest(df, cfg, bs)
    if not found:
        print("No split could be suggested from the data's shape; describe the folds in supermodel.yaml and "
              "preview them with `supermodel splits`.")
        return 1
    for i, s in enumerate(found, 1):
        print(f"\n{i}. {s['name']}: {s['why']}")
        print("   " + yaml.safe_dump({"split": s["split"], "holdout": s["holdout"]}, sort_keys=False,
                                     default_flow_style=None).rstrip().replace("\n", "\n   "))
        print("   " + s["table"].replace("\n", "\n   "))
    return 0


# ------------------------------------------------------------------ drift
def fingerprint(df: pd.DataFrame, order_col: str | None) -> dict:
    fp = {"rows": int(len(df)), "columns": sorted(map(str, df.columns))}
    if order_col and order_col in df.columns:
        o = df[order_col]
        if o.dtype == object:
            o = pd.to_datetime(o, errors="coerce")
        fp["order_col"] = order_col
        fp["order_range"] = [str(o.min()), str(o.max())]
    return fp


def drift_warnings(root: Path, cfg: dict, df: pd.DataFrame) -> list[str]:
    """How data.source differs from what was frozen (nothing before freeze)."""
    mp = Path(root) / "eval" / "manifest.json"
    if not mp.exists():
        return []
    frozen = json.loads(mp.read_text()).get("source")
    if not frozen:
        return []
    now = fingerprint(df, frozen.get("order_col"))
    out = []
    if now["rows"] != frozen["rows"]:
        out.append(f"data.source has {now['rows']} rows; {frozen['rows']} were frozen")
    added = sorted(set(now["columns"]) - set(frozen["columns"]))
    gone = sorted(set(frozen["columns"]) - set(now["columns"]))
    if added or gone:
        out.append("columns changed since freeze" + (f": added {added}" if added else "")
                   + (f", removed {gone}" if gone else ""))
    if frozen.get("order_range") and now.get("order_range") and now["order_range"][1] > frozen["order_range"][1]:
        out.append(f"data.source now runs to {now['order_range'][1]} (frozen through {frozen['order_range'][1]}); "
                   "new rows are not in dev or holdout until the modeler unfreezes and freezes again")
    return out


def drift_for_status(root: Path) -> list[str]:
    try:
        cfg = C.load(root, complete=False)
        if C.kind_name(cfg) != "supervised" or not (Path(root) / "eval" / "manifest.json").exists():
            return []
        bs = __import__("supermodel.modeler", fromlist=["_import_project"])._import_project(root, "eval.build_splits")
        return drift_warnings(root, cfg, _source(Path(root), cfg, bs))
    except Exception:  # status must never fail on a drift probe
        return []
