"""Build the dev set, its folds and the holdout. Run by `supermodel freeze` (and previewed by `supermodel splits`).

Flexible ways to make folds, strict leakage rules. Every split, however it is described, becomes
one fold model: a list of folds, each naming the dev rows that train and the dev rows that validate
(the membership table). The runner and evaluator only see that table. Every fold set passes the
same checks before freeze, which is what makes a custom splitter safe to allow.

Blocks (split.folds / holdout.by): window, rows, period, cutoffs, group, random, column, custom.
Modifiers: order_by (train only on the past), keep_apart (no entity in train and validation),
gap (duration, {rows: n} or {periods: n}), train_window (sliding), stratify, repeats.
Degenerate folds: on_degenerate error | drop | merge, always shown in the fold table.
The legacy keys (split.policy, holdout.method) are mapped onto the same model by normalize().
"""
from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold


class SplitError(ValueError):
    """A split that fails one of the pre-freeze checks. The message names the field and a fix."""


@dataclass
class SplitResult:
    dev: pd.DataFrame          # row_id, fold (first validation fold, -1 for none), all source columns
    holdout: pd.DataFrame      # row_id, all source columns
    fold_plan: dict            # labels, status and ranges per fold; "_membership" holds the table in memory
    summary: dict = field(default_factory=dict)

    @property
    def membership(self) -> pd.DataFrame:
        return self.fold_plan["_membership"]


ORDERED_BLOCKS = ("window", "rows", "period", "cutoffs")
BLOCKS = ORDERED_BLOCKS + ("group", "random", "column", "custom")
HOLDOUT_BY = ("window", "rows", "period", "cutoffs", "group", "random")
TRAIN, VAL = 1, 2
PLAN_FORMAT = 2
# Legacy plans (no membership table) whose rule is "train on every other fold". Anything else
# without a membership table is refused: failing open here once trained season folds on the future.
OTHER_FOLDS_POLICIES = ("random", "stratified", "group", "stratified_group", "predefined")


# ------------------------------------------------------------------ time helpers
def is_datetime(s: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(s)


def to_delta(value, time_series: pd.Series):
    if is_datetime(time_series):
        if isinstance(value, str):
            v = value.strip()
            return pd.Timedelta(v[:-1] + "D" if v.endswith("d") else v)
        return pd.Timedelta(days=float(value))
    if isinstance(value, str):
        raise SplitError(f"duration '{value}' given for a non-datetime order column; use a number")
    return value


def ser_time(v):
    return v.isoformat() if hasattr(v, "isoformat") else (v.item() if hasattr(v, "item") else v)


def needs_time_parse(s: pd.Series) -> bool:
    """Text time columns get parsed to datetimes; numeric order columns (day numbers, seasons) stay numbers."""
    return not is_datetime(s) and not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def parse_time(v, like: pd.Series):
    return pd.Timestamp(v) if is_datetime(like) else v


# ------------------------------------------------------------------ normalize: legacy and new keys -> one model
def _gap_spec(g):
    """A gap or window as ('duration', v) | ('rows', n) | ('periods', n) | None."""
    if g is None or g == 0 or g == "0" or g == "0d":
        return None
    if isinstance(g, dict):
        (unit, n), = g.items()
        if unit not in ("rows", "periods"):
            raise SplitError(f"gap: unknown unit '{unit}' (use a duration like '7d', {{rows: n}} or {{periods: n}})")
        return (unit, int(n))
    return ("duration", g)


def normalize(cfg: dict) -> dict:
    """Return {"split": ..., "holdout": ...} in the block/modifier form, from new or legacy keys."""
    task = cfg.get("task") or {}
    s = dict(cfg.get("split") or {})
    h = dict(cfg.get("holdout") or {})
    time_col = s.get("time_col") or task.get("time_col")
    out = {k: s[k] for k in ("n_folds", "seed", "n_bins", "horizon", "max_feature_lag", "min_train", "repeats",
                             "on_degenerate", "keep_apart", "train_on", "train_window", "gap", "order_by",
                             "stratify", "size", "column", "cutoffs", "function", "folds") if s.get(k) is not None}
    pol = s.get("policy")
    if pol is not None and "folds" not in out:
        if pol in ("random", "stratified"):
            out["folds"] = "random"
            if pol == "stratified":
                out["stratify"] = s.get("stratify_col") or task.get("target")
        elif pol in ("group", "stratified_group"):
            out.update(folds="group", column=s.get("group_col"))
            if pol == "stratified_group":
                out["stratify"] = s.get("stratify_col") or task.get("target")
        elif pol == "time":
            out["order_by"] = time_col
            if s.get("val_window") is not None:
                out.update(folds="window", size=s["val_window"])
            elif s.get("val_size") is not None:
                out.update(folds="rows", size=s["val_size"])
            elif s.get("period_col") is not None:
                out.update(folds="period", column=s["period_col"])
            else:
                raise SplitError("split: a time split needs val_window (e.g. '364d'), val_size (rows, or a fraction "
                                 "like 0.15) or period_col (one fold per season)")
            if s.get("scheme") == "sliding":
                out["train_window"] = s.get("min_train")
        elif pol == "predefined":
            out.update(folds="column", column=s.get("fold_col"))
        else:
            raise SplitError(f"split.policy: unknown policy '{pol}'")
    if out.get("stratify") is True:
        out["stratify"] = task.get("target")
    if "folds" not in out:
        raise SplitError("split.folds: say how to make folds (window, rows, period, cutoffs, group, random, column "
                         "or custom), or use split.policy")
    if out["folds"] not in BLOCKS:
        raise SplitError(f"split.folds: unknown block type '{out['folds']}' (use one of {', '.join(BLOCKS)})")
    if out["folds"] in ("window", "rows", "cutoffs") and not out.get("order_by"):
        if not time_col:
            raise SplitError(f"split.order_by: '{out['folds']}' blocks need an order column (set split.order_by or "
                             "task.time_col)")
        out["order_by"] = time_col
    if out["folds"] == "period" and not out.get("order_by") and time_col:
        out["order_by"] = time_col
    out.setdefault("train_on", "past")
    out.setdefault("on_degenerate", "error")
    out.setdefault("repeats", 1)
    out.setdefault("seed", 42)

    m = h.get("method")
    hold = {k: h[k] for k in ("by", "size", "column", "cutoffs", "seed", "stratify", "keep_apart", "order_by")
            if h.get(k) is not None}
    if m is not None and "by" not in hold:
        if m in ("random", "stratified"):
            hold.update(by="random", size=h.get("frac", 0.15))
            if m == "stratified":
                hold["stratify"] = s.get("stratify_col") or task.get("target")
        elif m in ("group", "stratified_group"):
            hold.update(by="group", size=h.get("frac", 0.15), column=h.get("group_col") or s.get("group_col"))
            if m == "stratified_group":
                hold["stratify"] = s.get("stratify_col") or task.get("target")
        elif m == "last_window":
            if h.get("window") is not None:
                hold.update(by="window", size=h["window"])
            elif h.get("periods") is not None:
                hold.update(by="period", size=h["periods"], column=h.get("period_col") or s.get("period_col"))
            elif h.get("n_rows") is not None:
                hold.update(by="rows", size=int(h["n_rows"]))
            else:
                hold.update(by="rows", size=float(h.get("frac", 0.15)))
        else:
            raise SplitError(f"holdout.method: unknown method '{m}'")
    hold.setdefault("by", "rows" if out.get("order_by") else "random")
    if hold["by"] not in HOLDOUT_BY:
        raise SplitError(f"holdout.by: unknown block type '{hold['by']}' (use one of {', '.join(HOLDOUT_BY)})")
    hold.setdefault("size", 0.15)
    hold.setdefault("seed", out["seed"])
    if hold["by"] in ORDERED_BLOCKS:
        hold.setdefault("order_by", out.get("order_by") or time_col)
        if not hold.get("order_by"):
            raise SplitError(f"holdout.order_by: a '{hold['by']}' holdout takes the last block along an order "
                             "column; set holdout.order_by or task.time_col")
        if hold["by"] == "period":
            hold.setdefault("column", out.get("column") if out["folds"] in ("period", "column") else None)
    if hold["by"] == "group" and not hold.get("column"):
        hold["column"] = out.get("keep_apart") or (out.get("column") if out["folds"] == "group" else None)
    if not hold.get("keep_apart"):
        ent = hold.get("column") if hold["by"] == "group" else None
        ent = ent or out.get("keep_apart") or (out.get("column") if out["folds"] == "group" else None)
        if ent:
            hold["keep_apart"] = ent
    return {"split": out, "holdout": hold}


# ------------------------------------------------------------------ small helpers
def _stratify_labels(values: pd.Series, n_bins: int | None, field_name: str) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(values) and values.nunique() > 20:
        return pd.qcut(values.rank(method="first"), q=n_bins or 5, labels=False).to_numpy()
    return pd.factorize(values.astype(str))[0]


def _rows(size, n: int) -> int:
    return max(1, int(round(size * n))) if isinstance(size, float) and size < 1 else int(size)


def _last_rows_start(o: pd.Series, n: int):
    """The earliest order value such that rows at or after it number at least n (never splits a value)."""
    counts = o.value_counts().sort_index(ascending=False)
    total = 0
    for value, c in counts.items():
        total += c
        if total >= n:
            return value
    return counts.index[-1] if len(counts) else None


def _ordered_values(df: pd.DataFrame, col: str, o: pd.Series | None) -> list:
    """Distinct values of col, ordered by when each starts (or by value without an order column)."""
    vals = df[col]
    if o is None:
        return sorted(pd.unique(vals.dropna()), key=lambda v: (str(type(v)), v))
    starts = o.groupby(vals.to_numpy()).min()
    return list(starts.sort_values(kind="stable").index)


def _order(df: pd.DataFrame, col: str | None) -> pd.Series | None:
    if not col:
        return None
    if col not in df.columns:
        raise SplitError(f"order_by: column '{col}' is not in the data")
    return df[col]


def _gap_mask_before(df, o, start, gap, period_col):
    """Rows strictly before `start`, minus the gap (duration, rows or periods)."""
    before = np.array((o < start).to_numpy(), dtype=bool)
    if gap is None:
        return before
    unit, v = gap
    if unit == "duration":
        return (o < start - to_delta(v, o)).to_numpy()
    if unit == "rows":
        idx = np.flatnonzero(before)
        drop = idx[np.argsort(o.to_numpy()[idx], kind="stable")][-v:] if v else idx[:0]
        before[drop] = False
        return before
    col = period_col
    vals = df[col] if col else o
    prior = _ordered_values(df[before], col, o[before]) if col else sorted(pd.unique(o[before]))
    banned = set(prior[-v:]) if v else set()
    return before & ~vals.isin(banned).to_numpy()


def _window_mask(df, o, train, window, period_col):
    """Restrict training rows to the most recent `window` (duration, rows or periods)."""
    if window is None or not train.any():
        return train
    unit, v = window
    ot = o[train]
    if unit == "duration":
        return train & (o > ot.max() - to_delta(v, o)).to_numpy()
    if unit == "rows":
        idx = np.flatnonzero(train)
        keep = idx[np.argsort(o.to_numpy()[idx], kind="stable")][-v:]
        out = np.zeros(len(train), bool)
        out[keep] = True
        return out
    col = period_col
    vals = df[col] if col else o
    prior = _ordered_values(df[train], col, ot) if col else sorted(pd.unique(ot))
    return train & vals.isin(set(prior[-v:])).to_numpy()


# ------------------------------------------------------------------ holdout
def carve_holdout(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    norm = normalize(cfg)
    h, s = norm["holdout"], norm["split"]
    n = len(df)
    by = h["by"]
    if by in ORDERED_BLOCKS:
        o = _order(df, h["order_by"])
        if by == "window":
            start_excl = o.max() - to_delta(h["size"], o)
            hold = (o > start_excl).to_numpy()
        elif by == "rows":
            start = _last_rows_start(o, _rows(h["size"], n))
            hold = (o >= start).to_numpy()
        elif by == "period":
            col = h.get("column")
            if not col:
                raise SplitError("holdout.column: a 'period' holdout needs the period column (e.g. season)")
            last = _ordered_values(df, col, o)[-int(h["size"]):]
            hold = df[col].isin(last).to_numpy()
        else:  # cutoffs: the holdout starts at the (last) cutoff
            cuts = h.get("cutoffs")
            if not cuts:
                raise SplitError("holdout.cutoffs: give the date the holdout starts, e.g. [2025-09-01]")
            hold = (o >= parse_time(cuts[-1] if isinstance(cuts, list) else cuts, o)).to_numpy()
        if not hold.any():
            raise SplitError(f"holdout: the '{by}' holdout is empty; use a larger holdout.size")
        start = o[hold].min()
        dev = ~hold & _gap_mask_before(df, o, start, _gap_spec(s.get("gap")), h.get("column") or
                                        (s.get("column") if s["folds"] in ("period", "column") else None))
        if h.get("keep_apart"):  # holdout entities are unseen in dev too
            ent = df[h["keep_apart"]]
            dev &= ~ent.isin(set(ent[hold])).to_numpy()
        return df[dev].copy(), df[hold].copy()
    size = h["size"]
    frac = size if isinstance(size, float) and size < 1 else size / n
    rng = np.random.default_rng(h["seed"])
    if by == "random":
        if h.get("stratify"):
            from sklearn.model_selection import StratifiedShuffleSplit
            labels = _stratify_labels(df[h["stratify"]], s.get("n_bins"), "holdout.stratify")
            sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=h["seed"])
            _, test = next(sss.split(np.zeros(n), labels))
            hold = np.zeros(n, bool)
            hold[test] = True
        else:
            hold = np.zeros(n, bool)
            hold[rng.permutation(n)[: int(round(frac * n))]] = True
    else:  # group
        gc = h.get("column")
        if not gc:
            raise SplitError("holdout.column: a 'group' holdout needs the entity column (or set split.keep_apart)")
        groups = df[gc].to_numpy()
        if h.get("stratify"):
            labels = _stratify_labels(df[h["stratify"]], s.get("n_bins"), "holdout.stratify")
            k = max(2, int(round(1 / frac)))
            sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=h["seed"])
            _, test = next(sgk.split(np.zeros(n), labels, groups))
            hold = np.zeros(n, bool)
            hold[test] = True
        else:
            uniq = np.array(sorted(pd.unique(groups), key=str))
            order = uniq[rng.permutation(len(uniq))]
            counts = pd.Series(groups).value_counts()
            chosen, total = [], 0
            for g in order:
                if total >= frac * n:
                    break
                chosen.append(g)
                total += counts[g]
            hold = np.isin(groups, np.array(chosen, dtype=groups.dtype))
    return df[~hold].copy(), df[hold].copy()


# ------------------------------------------------------------------ blocks -> validation masks
def _ordered_val_blocks(dev: pd.DataFrame, s: dict, o: pd.Series) -> tuple[list[np.ndarray], list[str]]:
    """Validation blocks along the order, oldest first, and their labels."""
    by, n = s["folds"], len(dev)
    if by == "window":
        K = s.get("n_folds", 3)
        W, end = to_delta(s["size"], o), o.max()
        blocks = [((o > end - (K - k) * W) & (o <= end - (K - k - 1) * W)).to_numpy() for k in range(K)]
        return blocks, [f"window {k}" for k in range(K)]
    if by == "rows":
        K = s.get("n_folds", 3)
        size = _rows(s["size"], n)
        remaining, blocks = np.ones(n, bool), []
        for _ in range(K):
            if not remaining.any():
                break
            start = _last_rows_start(o[remaining], size)
            block = remaining & (o >= start).to_numpy()
            blocks.insert(0, block)
            remaining &= ~block
        return blocks, [f"rows {k}" for k in range(len(blocks))]
    if by in ("period", "column"):
        col = s.get("column")
        if not col or col not in dev.columns:
            raise SplitError(f"split.column: '{by}' folds need a column that is in the data (got {col!r})")
        values = _ordered_values(dev, col, o)
        per = int(s.get("size") or 1) if by == "period" else 1
        chunks = [values[max(0, i - per):i] for i in range(len(values), 0, -per)][::-1]
        K = s.get("n_folds") or len(chunks) - 1
        if K < 1 or K >= len(chunks):
            raise SplitError(f"split.n_folds: {len(chunks)} blocks of '{col}' allow 1 to {len(chunks) - 1} "
                             f"validation folds (the oldest block only trains); got {K}")
        chunks = chunks[-K:]
        return [dev[col].isin(c).to_numpy() for c in chunks], ["+".join(map(str, c)) for c in chunks]
    # cutoffs
    cuts = sorted(parse_time(c, o) for c in (s.get("cutoffs") or []))
    if not cuts:
        raise SplitError("split.cutoffs: give the boundaries, e.g. [2023-09-01, 2024-09-01, 2025-09-01]")
    edges = cuts + [None]
    blocks = [((o >= lo) & (o < hi) if hi is not None else (o >= lo)).to_numpy() for lo, hi in zip(edges, edges[1:])]
    labels = [f"from {ser_time(c)}" for c in cuts]
    if s.get("n_folds"):
        blocks, labels = blocks[-s["n_folds"]:], labels[-s["n_folds"]:]
    return blocks, labels


def _unordered_val_blocks(dev: pd.DataFrame, s: dict) -> tuple[list[np.ndarray], list[str]]:
    by, n = s["folds"], len(dev)
    K, R, seed = s.get("n_folds", 5), int(s.get("repeats") or 1), s.get("seed", 42)
    X = np.zeros(n)
    y = _stratify_labels(dev[s["stratify"]], s.get("n_bins"), "split.stratify") if s.get("stratify") else None
    blocks, labels = [], []
    for r in range(R):
        if by == "random":
            it = (StratifiedKFold(K, shuffle=True, random_state=seed + r).split(X, y) if y is not None
                  else KFold(K, shuffle=True, random_state=seed + r).split(X))
            masks = []
            for _, val in it:
                m = np.zeros(n, bool)
                m[val] = True
                masks.append(m)
        elif by == "group":
            col = s.get("column")
            if not col or col not in dev.columns:
                raise SplitError(f"split.column: group folds need the entity column (got {col!r})")
            g = dev[col].to_numpy()
            if y is not None:
                masks = []
                for _, val in StratifiedGroupKFold(K, shuffle=True, random_state=seed + r).split(X, y, g):
                    m = np.zeros(n, bool)
                    m[val] = True
                    masks.append(m)
            elif R == 1:  # sklearn's deterministic GroupKFold (what the legacy 'group' policy always used)
                masks = []
                for _, val in GroupKFold(K).split(X, groups=g):
                    m = np.zeros(n, bool)
                    m[val] = True
                    masks.append(m)
            else:  # repeated: balanced by size, shuffled by seed per repeat
                rng = np.random.default_rng(seed + r)
                counts = pd.Series(g).value_counts()
                uniq = np.array(sorted(counts.index, key=str))
                uniq = uniq[rng.permutation(len(uniq))]
                load, assign = np.zeros(K), {}
                for grp in sorted(uniq, key=lambda v: -counts[v]):
                    k = int(np.argmin(load))
                    assign[grp] = k
                    load[k] += counts[grp]
                fk = np.array([assign[v] for v in g])
                masks = [fk == k for k in range(K)]
        else:  # column without an order: one block per value
            col = s.get("column")
            if not col or col not in dev.columns:
                raise SplitError(f"split.column: column folds need a fold column that is in the data (got {col!r})")
            values = _ordered_values(dev, col, None)
            masks = [(dev[col] == v).to_numpy() for v in values]
            blocks += masks
            labels += [str(v) for v in values]
            break
        blocks += masks
        labels += [f"{'repeat ' + str(r) + ' ' if R > 1 else ''}fold {k}" for k in range(len(masks))]
    return blocks, labels


def _custom_folds(dev: pd.DataFrame, s: dict, cfg: dict) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Call the project's splitter (frozen with eval/). It returns a list of (train_row_ids, val_row_ids)
    or of dicts {train, val, label}; its folds then go through the same checks as any other."""
    spec = s.get("function") or ""
    mod_name, _, fn_name = spec.partition(":")
    if not mod_name or not fn_name:
        raise SplitError("split.function: name the project splitter as 'module:function', e.g. "
                         "'eval.custom_split:make_folds' (it must live in eval/ so it is frozen)")
    if not mod_name.startswith("eval."):
        raise SplitError("split.function: the splitter must live in eval/ (e.g. 'eval.custom_split:make_folds') "
                         "so it is frozen and pinned with the evaluation")
    fn = getattr(importlib.import_module(mod_name), fn_name)
    pos = pd.Series(np.arange(len(dev)), index=dev["row_id"].to_numpy())
    out = []
    for i, f in enumerate(fn(dev.drop(columns=["fold"], errors="ignore").copy(), cfg)):
        tr, va, label = (f["train"], f["val"], f.get("label", f"fold {i}")) if isinstance(f, dict) else (*f, f"fold {i}")
        tr_ids, va_ids = np.asarray(list(tr)), np.asarray(list(va))
        unknown = set(tr_ids.tolist()) | set(va_ids.tolist())
        unknown -= set(pos.index.tolist())
        if unknown:
            raise SplitError(f"split.function: fold {i} names {len(unknown)} row_ids that are not dev rows "
                             "(holdout rows, or ids that don't exist)")
        trm, vam = np.zeros(len(dev), bool), np.zeros(len(dev), bool)
        trm[pos.loc[tr_ids].to_numpy()] = True
        vam[pos.loc[va_ids].to_numpy()] = True
        out.append((trm, vam, str(label)))
    if not out:
        raise SplitError("split.function: the splitter returned no folds")
    return out


# ------------------------------------------------------------------ folds
def _train_for(dev, s, o, val, period_col):
    gap, window = _gap_spec(s.get("gap")), _gap_spec(s.get("train_window"))
    if o is not None and s.get("train_on", "past") == "past":
        train = _gap_mask_before(dev, o, o[val].min(), gap, period_col)
        train = _window_mask(dev, o, train, window, period_col)
    elif o is not None:  # both sides, purged around the validation range
        lo, hi = o[val].min(), o[val].max()
        if gap is not None and gap[0] == "duration":
            d = to_delta(gap[1], o)
            train = ((o < lo - d) | (o > hi + d)).to_numpy()
        else:
            train = ~((o >= lo) & (o <= hi)).to_numpy()
    else:
        train = ~val
    return train & ~val


def _degenerate(dev, s, o, train, val) -> str | None:
    if not val.any():
        return "no validation rows"
    if not train.any():
        return "no training rows"
    mt = s.get("min_train")
    if mt is not None:
        if isinstance(mt, dict) and "rows" in mt:
            if train.sum() < int(mt["rows"]):
                return f"{int(train.sum())} training rows (split.min_train {mt['rows']})"
        elif o is not None:
            span = o[train].max() - o.min()
            if span < to_delta(mt, o):
                return f"{span} of training history (split.min_train {mt})"
    return None


def build_folds(dev: pd.DataFrame, cfg: dict) -> dict:
    """Turn the split description into the fold model: a plan with the membership table."""
    s = normalize(cfg)["split"]
    o = _order(dev, s.get("order_by"))
    period_col = s.get("column") if s["folds"] in ("period", "column") else None
    if s["folds"] == "custom":
        built = _custom_folds(dev, s, cfg)
        keep_order = o is not None
    else:
        if s["folds"] in ORDERED_BLOCKS and o is None:
            raise SplitError(f"split.order_by: '{s['folds']}' folds need an order column")
        ordered = o is not None and s["folds"] in ORDERED_BLOCKS + ("column",) and s.get("train_on", "past") == "past"
        blocks, labels = (_ordered_val_blocks(dev, s, o) if ordered else _unordered_val_blocks(dev, s))
        keep_order = ordered
        built = None
    statuses = []
    while True:
        if built is None:
            folds = [(_train_for(dev, s, o, v, period_col), v, lab) for v, lab in zip(blocks, labels)]
        else:
            folds = built
        if s.get("keep_apart"):
            ent = dev[s["keep_apart"]]
            folds = [(tr & ~ent.isin(set(ent[va])).to_numpy(), va, lab) for tr, va, lab in folds]
        bad = [(i, why) for i, (tr, va, _) in enumerate(folds) if (why := _degenerate(dev, s, o, tr, va))]
        if not bad:
            break
        i, why = bad[0]
        policy = s.get("on_degenerate", "error")
        if policy == "error":
            raise SplitError(
                f"split: fold {i} ({folds[i][2]}) has {why}. Fix: use fewer folds (n_folds), smaller blocks "
                "(size), a shorter min_train, or set split.on_degenerate to 'drop' or 'merge'.")
        if len(folds) == 1:
            raise SplitError(f"split: the only fold ({folds[0][2]}) has {why}; there is nothing to {policy} it into")
        if built is not None:
            statuses.append({"label": folds[i][2], "status": f"dropped: {why}"})
            built = [f for j, f in enumerate(folds) if j != i]
            continue
        if policy == "drop" or "train" in why:  # merging blocks never adds training history
            statuses.append({"label": labels[i], "status": f"dropped: {why}"})
            blocks, labels = blocks[:i] + blocks[i + 1:], labels[:i] + labels[i + 1:]
        else:  # merge into the next block (the newer one when ordered); the newest merges into the previous
            j = i + 1 if i + 1 < len(blocks) else i - 1
            statuses.append({"label": labels[i], "status": f"merged into {labels[j]}: {why}"})
            blocks[j] = blocks[j] | blocks[i]
            labels[j] = f"{labels[min(i, j)]}+{labels[max(i, j)]}" if keep_order else labels[j]
            blocks, labels = blocks[:i] + blocks[i + 1:], labels[:i] + labels[i + 1:]
    membership = pd.DataFrame({"row_id": dev["row_id"].to_numpy()})
    meta = []
    for k, (tr, va, lab) in enumerate(folds):
        col = np.zeros(len(dev), np.int8)
        col[tr] = TRAIN
        col[va] = VAL
        membership[f"f{k}"] = col
        f = {"fold": k, "label": lab, "status": "ok", "n_train": int(tr.sum()), "n_val": int(va.sum())}
        if o is not None:
            f.update(val_lo=ser_time(o[va].min()), val_hi=ser_time(o[va].max()),
                     train_lo=ser_time(o[tr].min()), train_hi=ser_time(o[tr].max()))
        meta.append(f)
    plan = {"format": 2, "policy": s["folds"], "n_folds": len(folds), "order_by": s.get("order_by"),
            "time_col": s.get("order_by"), "train_on": s.get("train_on"), "folds": meta,
            "removed": statuses, "split": {k: v for k, v in s.items()}, "_membership": membership}
    if s.get("horizon") is not None:
        plan["horizon"] = s["horizon"]
    return plan


def assign_folds(dev: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, dict]:
    """(first validation fold per row, plan). The plan carries the membership table."""
    plan = build_folds(dev, cfg)
    return _first_val_fold(plan["_membership"]), plan


def _first_val_fold(membership: pd.DataFrame) -> np.ndarray:
    cols = [c for c in membership.columns if c != "row_id"]
    m = membership[cols].to_numpy() == VAL
    return np.where(m.any(axis=1), m.argmax(axis=1), -1)


def fold_masks(dev: pd.DataFrame, plan: dict, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(train_mask, val_mask) over dev rows for fold k, from the membership table."""
    mem = plan["_membership"]
    if not np.array_equal(mem["row_id"].to_numpy(), dev["row_id"].to_numpy()):
        mem = dev[["row_id"]].merge(mem, on="row_id", how="left").fillna(0)
    col = mem[f"f{k}"].to_numpy()
    return col == TRAIN, col == VAL


def _require_membership(plan: dict) -> None:
    if plan.get("format", 1) >= 2 and "_membership" not in plan:
        raise SplitError("this fold plan stores its folds in eval/splits/folds.parquet, but the plan was loaded "
                         "without it. Load plans with eval.build_splits.load_plan(root); an older or edited "
                         "runner/data.py can't read this format (run `supermodel engine` to see the diff).")


def training_mask(dev: pd.DataFrame, plan: dict, k: int) -> np.ndarray:
    """Rows allowed to train fold k. Fails closed: an ordered or unknown plan never falls back to
    'train on every other fold'."""
    _require_membership(plan)
    if "_membership" in plan:
        return fold_masks(dev, plan, k)[0]
    if plan.get("policy") == "time":
        t = dev[plan["time_col"]]
        f = plan["folds"][k]
        m = t <= parse_time(f["train_hi"], t)
        if f.get("train_lo") is not None:
            m &= t > parse_time(f["train_lo"], t)
        return m.to_numpy()
    if plan.get("policy") in OTHER_FOLDS_POLICIES and not plan.get("order_by"):
        fold = dev["fold"].to_numpy()
        return (fold != k) & (fold >= 0)
    raise SplitError(f"fold plan policy '{plan.get('policy')}' has no membership table and no known training "
                     "rule; refusing to guess which rows train")


def validation_mask(dev: pd.DataFrame, plan: dict, k: int) -> np.ndarray:
    _require_membership(plan)
    if "_membership" in plan:
        return fold_masks(dev, plan, k)[1]
    return (dev["fold"] == k).to_numpy()


# ------------------------------------------------------------------ one loader, and the runner's folds checked
def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_plan(plan: dict, splits_dir: Path) -> dict:
    """Write folds.json (+ folds.parquet); the plan records the format and the membership file's hash."""
    splits_dir = Path(splits_dir)
    out = {k: v for k, v in plan.items() if k != "_membership"}
    if "_membership" in plan:
        plan["_membership"].to_parquet(splits_dir / "folds.parquet", index=False)
        out["membership_sha256"] = _sha256(splits_dir / "folds.parquet")
    (splits_dir / "folds.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def load_plan(root: Path) -> dict:
    """The only way to read a fold plan: checks the format version and the membership file's hash."""
    splits = Path(root) / "eval" / "splits"
    plan = json.loads((splits / "folds.json").read_text())
    fmt = plan.get("format", 1)
    if fmt > PLAN_FORMAT:
        raise SplitError(f"fold plan format {fmt} is newer than this eval/build_splits.py understands ({PLAN_FORMAT})")
    if fmt >= 2:
        mem = splits / "folds.parquet"
        if not mem.exists():
            raise SplitError("fold plan format 2 needs eval/splits/folds.parquet, which is missing")
        if plan.get("membership_sha256") and _sha256(mem) != plan["membership_sha256"]:
            raise SplitError("eval/splits/folds.parquet does not match the hash recorded in folds.json")
        plan["_membership"] = pd.read_parquet(mem)
    return plan


def fold_ranges(dev: pd.DataFrame, plan: dict, tr: np.ndarray, va: np.ndarray) -> dict:
    """What a fold actually trains and validates on: counts and order ranges (for fold_info)."""
    out = {"n_train": int(tr.sum()), "n_val": int(va.sum())}
    o_col = plan.get("order_by") or plan.get("time_col")
    if o_col and o_col in dev.columns and tr.any() and va.any():
        out["train_range"] = [str(dev.loc[tr, o_col].min()), str(dev.loc[tr, o_col].max())]
        out["val_range"] = [str(dev.loc[va, o_col].min()), str(dev.loc[va, o_col].max())]
    return out


def check_fold_before_fit(dev: pd.DataFrame, plan: dict, k: int, tr: np.ndarray, va: np.ndarray) -> None:
    """Run by the runner before fitting fold k: the masks it is about to use match the frozen plan,
    and (ordered plans) the latest training row is more than the gap before the earliest validation row."""
    metas = plan.get("folds") or []
    meta = metas[k] if k < len(metas) else {}
    for key, got in (("n_train", int(tr.sum())), ("n_val", int(va.sum()))):
        if meta.get(key) is not None and int(meta[key]) != got:
            raise SplitError(f"fold {k}: the runner's folds have {key}={got}, the frozen plan says {meta[key]}; "
                             "the runner is not reading the frozen folds (stale or edited runner/data.py?)")
    o_col = plan.get("order_by") or (plan.get("time_col") if plan.get("policy") == "time" else None)
    if o_col and plan.get("train_on", "past") == "past" and tr.any() and va.any():
        o = dev[o_col]
        gap = _gap_spec((plan.get("split") or {}).get("gap"))
        latest, earliest = o[tr].max(), o[va].min()
        d = to_delta(gap[1], o) if gap and gap[0] == "duration" else None
        if (latest + d >= earliest) if d is not None else (latest >= earliest):
            raise SplitError(f"fold {k}: leakage: latest training {o_col} {latest} is not before the earliest "
                             f"validation {o_col} {earliest}" + (f" minus the gap {gap[1]}" if d is not None else ""))


def verify_fold_info(root: Path, fold_info: list | None) -> None:
    """Run by runner/run.py after a run: the folds the worker trained on are the frozen ones."""
    plan = load_plan(root)
    if plan.get("format", 1) < 2 and not fold_info:
        return  # frozen before folds were verified
    if not fold_info or len(fold_info) != plan["n_folds"]:
        raise SplitError(f"the run reported {len(fold_info or [])} folds; the frozen plan has {plan['n_folds']}")
    for k, (meta, got) in enumerate(zip(plan["folds"], fold_info)):
        for key in ("n_train", "n_val"):
            if meta.get(key) is not None and got.get(key) != meta[key]:
                raise SplitError(f"fold {k}: the run trained with {key}={got.get(key)}, the frozen plan says "
                                 f"{meta[key]}; the runner did not use the frozen folds, so this run is not scored")


def rolling_origins(t: pd.Series, forecast: np.ndarray, horizon):
    """Rolling-origin forecasts over the rows in `forecast`. Yields (origin, block, history)
    boolean masks over t: block rows have origin <= t < origin + horizon, history rows have
    t < origin. With horizon "1d", each day is forecast from the actuals through the day before."""
    h = to_delta(horizon, t)
    if not h > to_delta(0, t):
        raise SplitError("split.horizon: must be positive")
    forecast = np.asarray(forecast, bool)
    ft = t[forecast]
    if ft.empty:
        return
    origin, end = ft.min(), ft.max()
    while origin <= end:
        block = forecast & ((t >= origin) & (t < origin + h)).to_numpy()
        if block.any():
            yield origin, block, (t < origin).to_numpy()
        origin = origin + h


def forecast_blocks(dev: pd.DataFrame, plan: dict, k: int):
    """Rolling origins for validation fold k when the plan has a horizon (see rolling_origins)."""
    return rolling_origins(dev[plan["time_col"]], validation_mask(dev, plan, k), plan["horizon"])


# ------------------------------------------------------------------ build + checks
def build(df: pd.DataFrame, cfg: dict) -> SplitResult:
    if "row_id" in df.columns or "fold" in df.columns:
        raise SplitError("data.source: columns 'row_id' and 'fold' are reserved; rename them in the source")
    norm = normalize(cfg)
    df = df.reset_index(drop=True).copy()
    for tc in {norm["split"].get("order_by"), norm["holdout"].get("order_by")} - {None}:
        if tc not in df.columns:
            raise SplitError(f"order_by: column '{tc}' is not in the data")
        if needs_time_parse(df[tc]):
            try:
                df[tc] = pd.to_datetime(df[tc])
            except (ValueError, TypeError):
                pass
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    dev, holdout = carve_holdout(df, cfg)
    dev = dev.reset_index(drop=True)
    if dev.empty:
        raise SplitError("holdout: the holdout (plus the gap) takes every row; use a smaller holdout.size or gap")
    fold, plan = assign_folds(dev, cfg)
    dev.insert(1, "fold", fold)
    fc = (cfg.get("split") or {}).get("fold_col")
    if fc and fc in dev.columns:
        dev = dev.drop(columns=[fc])
        holdout = holdout.drop(columns=[fc])
    res = SplitResult(dev=dev, holdout=holdout.reset_index(drop=True), fold_plan=plan)
    res.summary = summarize(res, cfg)
    return res


def summarize(res: SplitResult, cfg: dict) -> dict:
    dev, plan = res.dev, res.fold_plan
    task = cfg["task"]
    o_col = plan.get("order_by")
    out = {"policy": plan["policy"], "n_dev": len(dev), "n_holdout": len(res.holdout),
           "n_no_validation_fold": int((dev["fold"] < 0).sum()), "folds": [], "removed": plan.get("removed", [])}
    for k in range(plan["n_folds"]):
        tr, va = fold_masks(dev, plan, k)
        info = {"fold": k, "label": plan["folds"][k]["label"], "status": "ok",
                "n_train": int(tr.sum()), "n_val": int(va.sum())}
        if task["type"] == "classification":
            info["val_class_balance"] = {str(c): round(float(v), 4) for c, v in
                                         dev.loc[va, task["target"]].value_counts(normalize=True).sort_index().items()}
        if o_col:
            info["val_range"] = [str(dev.loc[va, o_col].min()), str(dev.loc[va, o_col].max())]
            info["train_range"] = [str(dev.loc[tr, o_col].min()), str(dev.loc[tr, o_col].max())]
        out["folds"].append(info)
    if o_col and len(res.holdout):
        out["holdout_range"] = [str(res.holdout[o_col].min()), str(res.holdout[o_col].max())]
    s = normalize(cfg)
    ent = s["split"].get("keep_apart") or (s["split"].get("column") if s["split"]["folds"] == "group" else None)
    if ent and ent in dev.columns:
        out["entities_dev_and_holdout"] = int(len(set(dev[ent]) & set(res.holdout[ent])))
        out["groups_dev_and_holdout"] = out["entities_dev_and_holdout"]
        per = dev[dev["fold"] >= 0].groupby(ent)["fold"].nunique()
        out["groups_in_multiple_val_folds"] = int((per > 1).sum())
    return out


def format_table(summary: dict) -> str:
    """The fold table shown by `supermodel splits` and freeze."""
    rows = [("fold", "label", "status", "train", "val", "validation range", "training range")]
    for f in summary["folds"]:
        rows.append((str(f["fold"]), str(f["label"]), f["status"], str(f["n_train"]), str(f["n_val"]),
                     " .. ".join(f.get("val_range", ["", ""])).strip(" ."),
                     " .. ".join(f.get("train_range", ["", ""])).strip(" .")))
    for r in summary.get("removed", []):
        rows.append(("-", str(r["label"]), r["status"], "", "", "", ""))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    tail = f"dev {summary['n_dev']} rows, holdout {summary['n_holdout']} rows"
    if summary.get("holdout_range"):
        tail += f" ({summary['holdout_range'][0]} .. {summary['holdout_range'][1]})"
    if summary.get("n_no_validation_fold"):
        tail += f", {summary['n_no_validation_fold']} dev rows never validate (they only train)"
    lines.append(tail)
    for w in summary.get("warnings", []):
        lines.append(f"warning: {w}")
    return "\n".join(lines)


def check(res: SplitResult, cfg: dict) -> None:
    """The pre-freeze checks, the same for every fold set. Raises SplitError naming the rule and fold."""
    dev, hold, plan = res.dev, res.holdout, res.fold_plan
    norm = normalize(cfg)
    s, h, task = norm["split"], norm["holdout"], cfg["task"]
    if len(hold) == 0:
        raise SplitError("holdout: the holdout is empty; use a larger holdout.size")
    if set(dev["row_id"]) & set(hold["row_id"]):
        raise SplitError("holdout: some rows are in both dev and holdout")
    o_col = s.get("order_by")
    gap = _gap_spec(s.get("gap"))
    lag = s.get("max_feature_lag")
    if lag is not None:
        if not (gap and gap[0] == "duration") or (o_col and to_delta(lag, dev[o_col]) > to_delta(gap[1], dev[o_col])):
            raise SplitError("split.gap: must be at least split.max_feature_lag (the longest feature lag/window)")
    if s.get("horizon") is not None:
        if not o_col:
            raise SplitError("split.horizon: rolling-origin forecasts need an order column (split.order_by)")
        hz = to_delta(s["horizon"], dev[o_col])
        if not hz > to_delta(0, dev[o_col]):
            raise SplitError("split.horizon: must be positive")
        if s["folds"] == "window" and hz > to_delta(s["size"], dev[o_col]):
            raise SplitError("split.horizon: must be no longer than the validation window (split.size)")
    ent = s.get("keep_apart") or (s.get("column") if s["folds"] == "group" else None)
    period_col = s.get("column") if s["folds"] in ("period", "column") else None
    for k in range(plan["n_folds"]):
        tr, va = fold_masks(dev, plan, k)
        label = plan["folds"][k]["label"]
        if (tr & va).any():
            raise SplitError(f"split: fold {k} ({label}) uses {int((tr & va).sum())} rows to both train and validate")
        if not va.any():
            raise SplitError(f"split: fold {k} ({label}) has no validation rows")
        if not tr.any():
            raise SplitError(f"split: fold {k} ({label}) has no training rows")
        if o_col:
            o = dev[o_col]
            if s.get("train_on", "past") == "past":
                allowed = _gap_mask_before(dev, o, o[va].min(), gap, period_col)
                if (tr & ~allowed).any():
                    raise SplitError(
                        f"split: fold {k} ({label}) trains on {int((tr & ~allowed).sum())} rows at or after its "
                        f"validation start{' or within the gap' if gap else ''} (order_by {o_col}): that is future data")
            elif gap is not None and gap[0] == "duration":
                d = to_delta(gap[1], o)
                near = ((o >= o[va].min() - d) & (o <= o[va].max() + d)).to_numpy()
                if (tr & near).any():
                    raise SplitError(f"split: fold {k} ({label}) trains on rows within the gap of its validation range")
        if ent:
            both = set(dev.loc[tr, ent]) & set(dev.loc[va, ent])
            if both:
                raise SplitError(f"split: fold {k} ({label}): {len(both)} values of '{ent}' are in both training "
                                 "and validation")
    if s["folds"] == "group" and int(s.get("repeats") or 1) == 1:
        per = dev[dev["fold"] >= 0].groupby(s["column"])["fold"].nunique()
        if (per > 1).any():
            raise SplitError(f"split: {(per > 1).sum()} groups appear in more than one validation fold")
    if h.get("keep_apart") and h["keep_apart"] in dev.columns:
        both = set(dev[h["keep_apart"]]) & set(hold[h["keep_apart"]])
        if both:
            raise SplitError(f"holdout: {len(both)} values of '{h['keep_apart']}' appear in both dev and holdout")
    h_order = h.get("order_by")
    if h["by"] in ORDERED_BLOCKS and h_order:
        ho, do = hold[h_order], dev[h_order]
        if len(ho) and len(do):
            # Row and period gaps were cut from the full data at carve time (those rows are in neither
            # side), so here dev must simply end before the holdout; durations are re-checked exactly.
            dur = gap if gap is not None and gap[0] == "duration" else None
            allowed = _gap_mask_before(dev, do, ho.min(), dur, None)
            if not allowed.all():
                raise SplitError("split.gap: dev and holdout are closer than the gap (or dev has rows after the "
                                 "holdout starts)")
    if task["type"] == "classification":  # worth knowing, not worth refusing the freeze over
        classes = set(dev[task["target"]].unique()) | set(hold[task["target"]].unique())
        for k in range(plan["n_folds"]):
            present = set(dev.loc[fold_masks(dev, plan, k)[0], task["target"]].unique())
            if present != classes:
                res.summary.setdefault("warnings", []).append(
                    f"training rows of fold {k} are missing classes {sorted(classes - present, key=str)}; "
                    "stratify, larger blocks or on_degenerate: merge would avoid this")


def load_source(path) -> pd.DataFrame:
    p = str(path)
    if p.endswith(".parquet"):
        return pd.read_parquet(p)
    if p.endswith(".csv"):
        return pd.read_csv(p)
    raise SplitError(f"data.source: unsupported file type '{p}' (use .parquet or .csv)")
