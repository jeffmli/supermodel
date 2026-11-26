"""Build the dev set (with fold assignments) and the holdout. Run once, by `supermodel freeze`.

There are no defaults: every field a policy needs must be in supermodel.yaml
(config validation names any missing field before this runs). The holdout is
carved first, then the remaining dev rows are assigned to folds.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold


class SplitError(ValueError):
    """A split that fails one of the pre-freeze checks."""


@dataclass
class SplitResult:
    dev: pd.DataFrame          # row_id, fold, all source columns
    holdout: pd.DataFrame      # row_id, all source columns
    fold_plan: dict            # per-fold training membership rules
    summary: dict = field(default_factory=dict)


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
        raise SplitError(f"duration '{value}' given for a non-datetime time column")
    return value


def ser_time(v):
    return v.isoformat() if hasattr(v, "isoformat") else (v.item() if hasattr(v, "item") else v)


def needs_time_parse(s: pd.Series) -> bool:
    """Text time columns (object under pandas 2, str under pandas 3) get parsed to datetimes.
    Datetimes are already parsed; numeric time indexes (day numbers) are kept as numbers."""
    return not is_datetime(s) and not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def parse_time(v, like: pd.Series):
    return pd.Timestamp(v) if is_datetime(like) else v


# ------------------------------------------------------------------ helpers
def _stratify_labels(values: pd.Series, n_bins: int | None, field_name: str) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(values) and values.nunique() > 20:
        if not n_bins:
            raise SplitError(f"{field_name}: column is continuous; split.n_bins is required to stratify it")
        return pd.qcut(values.rank(method="first"), q=n_bins, labels=False).to_numpy()
    return pd.factorize(values.astype(str))[0]


def _group_col(cfg) -> str | None:
    return (cfg.get("holdout") or {}).get("group_col") or (cfg.get("split") or {}).get("group_col")


def _time_col(cfg) -> str | None:
    return (cfg.get("split") or {}).get("time_col") or cfg["task"].get("time_col")


# ------------------------------------------------------------------ holdout
def carve_holdout(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    h = cfg["holdout"]
    method = h["method"]
    split = cfg["split"]
    n = len(df)
    if method == "last_window":
        tc = _time_col(cfg)
        t = df[tc]
        window = to_delta(h["window"], t)
        gap = to_delta(split.get("gap", 0) or 0, t)
        cutoff = t.max() - window
        hold_mask = t > cutoff
        dev_mask = t <= cutoff - gap  # embargo between dev and holdout
        return df[dev_mask].copy(), df[hold_mask].copy()
    frac = float(h["frac"])
    if method == "random":
        rng = np.random.default_rng(h["seed"])
        idx = rng.permutation(n)[: int(round(frac * n))]
        mask = np.zeros(n, bool)
        mask[idx] = True
    elif method == "stratified":
        labels = _stratify_labels(df[split.get("stratify_col") or cfg["task"]["target"]],
                                  split.get("n_bins"), "split.stratify_col")
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=h["seed"])
        _, test = next(sss.split(np.zeros(n), labels))
        mask = np.zeros(n, bool)
        mask[test] = True
    elif method == "group":
        gc = _group_col(cfg)
        groups = df[gc].to_numpy()
        uniq = np.array(sorted(pd.unique(groups), key=str))
        rng = np.random.default_rng(h.get("seed", 0))
        order = uniq[rng.permutation(len(uniq))]
        counts = pd.Series(groups).value_counts()
        chosen, total = [], 0
        for g in order:
            if total >= frac * n:
                break
            chosen.append(g)
            total += counts[g]
        mask = np.isin(groups, np.array(chosen, dtype=groups.dtype))
    elif method == "stratified_group":
        gc = _group_col(cfg)
        labels = _stratify_labels(df[split.get("stratify_col") or cfg["task"]["target"]],
                                  split.get("n_bins"), "split.stratify_col")
        k = max(2, int(round(1 / frac)))
        sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=h["seed"])
        _, test = next(sgk.split(np.zeros(n), labels, df[gc].to_numpy()))
        mask = np.zeros(n, bool)
        mask[test] = True
    else:
        raise SplitError(f"holdout.method: unknown method '{method}'")
    return df[~mask].copy(), df[mask].copy()


# ------------------------------------------------------------------ folds
def assign_folds(dev: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, dict]:
    s = cfg["split"]
    pol = s["policy"]
    n = len(dev)
    fold = np.full(n, -1, dtype=int)
    plan: dict = {"policy": pol}
    X = np.zeros(n)
    if pol == "random":
        it = KFold(s["n_folds"], shuffle=True, random_state=s["seed"]).split(X)
    elif pol == "stratified":
        y = _stratify_labels(dev[s["stratify_col"]], s.get("n_bins"), "split.stratify_col")
        it = StratifiedKFold(s["n_folds"], shuffle=True, random_state=s["seed"]).split(X, y)
    elif pol == "group":
        it = GroupKFold(s["n_folds"]).split(X, groups=dev[s["group_col"]].to_numpy())
    elif pol == "stratified_group":
        y = _stratify_labels(dev[s["stratify_col"]], s.get("n_bins"), "split.stratify_col")
        it = StratifiedGroupKFold(s["n_folds"], shuffle=True, random_state=s["seed"]).split(
            X, y, dev[s["group_col"]].to_numpy())
    elif pol == "predefined":
        vals = dev[s["fold_col"]]
        uniq = sorted(pd.unique(vals.dropna()), key=str)
        mapping = {v: i for i, v in enumerate(uniq)}
        fold = vals.map(mapping).fillna(-1).astype(int).to_numpy()
        plan["n_folds"] = len(uniq)
        return fold, plan
    elif pol == "time":
        return _time_folds(dev, cfg)
    else:
        raise SplitError(f"split.policy: unknown policy '{pol}'")
    for k, (_, val) in enumerate(it):
        fold[val] = k
    plan["n_folds"] = s["n_folds"]
    return fold, plan


def _time_folds(dev: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, dict]:
    s = cfg["split"]
    t = dev[s["time_col"]]
    W = to_delta(s["val_window"], t)
    gap = to_delta(s["gap"], t)
    min_train = to_delta(s["min_train"], t)
    K = s["n_folds"]
    end, start = t.max(), t.min()
    fold = np.full(len(dev), -1, dtype=int)
    folds = []
    for k in range(K):
        val_lo = end - (K - k) * W          # exclusive
        val_hi = end - (K - k - 1) * W      # inclusive
        train_hi = val_lo - gap             # inclusive upper bound for training times
        train_lo = None if s["scheme"] == "expanding" else train_hi - min_train  # exclusive
        if train_hi - start < min_train:
            raise SplitError(
                f"split.min_train: fold {k} would have only {train_hi - start} of training history "
                f"(needs {s['min_train']}); reduce n_folds, val_window or min_train")
        fold[((t > val_lo) & (t <= val_hi)).to_numpy()] = k
        folds.append({"val_lo": ser_time(val_lo), "val_hi": ser_time(val_hi),
                      "train_hi": ser_time(train_hi), "train_lo": None if train_lo is None else ser_time(train_lo)})
    plan = {"policy": "time", "n_folds": K, "time_col": s["time_col"], "folds": folds}
    if s.get("horizon") is not None:
        plan["horizon"] = s["horizon"]
    return fold, plan


def training_mask(dev: pd.DataFrame, plan: dict, k: int) -> np.ndarray:
    """Rows allowed to train fold k. For time splits this honors the gap (embargo)."""
    if plan["policy"] == "time":
        t = dev[plan["time_col"]]
        f = plan["folds"][k]
        m = t <= parse_time(f["train_hi"], t)
        if f["train_lo"] is not None:
            m &= t > parse_time(f["train_lo"], t)
        return m.to_numpy()
    fold = dev["fold"].to_numpy()
    return (fold != k) & (fold >= 0)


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
    return rolling_origins(dev[plan["time_col"]], (dev["fold"] == k).to_numpy(), plan["horizon"])


# ------------------------------------------------------------------ build + checks
def build(df: pd.DataFrame, cfg: dict) -> SplitResult:
    if "row_id" in df.columns or "fold" in df.columns:
        raise SplitError("data.source: columns 'row_id' and 'fold' are reserved")
    df = df.reset_index(drop=True).copy()
    tc = _time_col(cfg)
    if tc and tc in df.columns and needs_time_parse(df[tc]):
        try:
            df[tc] = pd.to_datetime(df[tc])
        except (ValueError, TypeError):
            pass
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    dev, holdout = carve_holdout(df, cfg)
    dev = dev.reset_index(drop=True)
    fold, plan = assign_folds(dev, cfg)
    dev.insert(1, "fold", fold)
    fc = cfg["split"].get("fold_col")
    if fc:
        dev = dev.drop(columns=[fc])
        holdout = holdout.drop(columns=[fc])
    res = SplitResult(dev=dev, holdout=holdout.reset_index(drop=True), fold_plan=plan)
    res.summary = summarize(res, cfg)
    return res


def summarize(res: SplitResult, cfg: dict) -> dict:
    dev, plan = res.dev, res.fold_plan
    task = cfg["task"]
    out = {"policy": plan["policy"], "n_dev": len(dev), "n_holdout": len(res.holdout),
           "n_no_validation_fold": int((dev["fold"] < 0).sum()), "folds": []}
    gc = _group_col(cfg)
    for k in range(plan["n_folds"]):
        val = dev[dev["fold"] == k]
        tr = dev[training_mask(dev, plan, k)]
        info = {"fold": k, "n_train": len(tr), "n_val": len(val)}
        if task["type"] == "classification":
            info["val_class_balance"] = {str(c): round(float(v), 4)
                                         for c, v in val[task["target"]].value_counts(normalize=True).sort_index().items()}
        if plan["policy"] == "time":
            info["val_range"] = [str(val[plan["time_col"]].min()), str(val[plan["time_col"]].max())]
            info["train_range"] = [str(tr[plan["time_col"]].min()), str(tr[plan["time_col"]].max())]
        out["folds"].append(info)
    if gc and gc in dev.columns:
        out["groups_dev_and_holdout"] = int(len(set(dev[gc]) & set(res.holdout[gc])))
        per_group = dev[dev["fold"] >= 0].groupby(gc)["fold"].nunique()
        out["groups_in_multiple_val_folds"] = int((per_group > 1).sum())
    return out


def check(res: SplitResult, cfg: dict) -> None:
    """Pre-freeze checks. Raises SplitError naming what failed."""
    dev, hold, plan = res.dev, res.holdout, res.fold_plan
    s, task = cfg["split"], cfg["task"]
    if len(hold) == 0:
        raise SplitError("holdout: the holdout is empty")
    gc = _group_col(cfg)
    if gc and (s["policy"] in ("group", "stratified_group") or cfg["holdout"]["method"] in ("group", "stratified_group")):
        overlap = set(dev[gc]) & set(hold[gc])
        if overlap:
            raise SplitError(f"holdout: {len(overlap)} groups of '{gc}' appear in both dev and holdout")
    if s["policy"] in ("group", "stratified_group"):
        per_group = dev[dev["fold"] >= 0].groupby(s["group_col"])["fold"].nunique()
        if (per_group > 1).any():
            raise SplitError(f"split: {(per_group > 1).sum()} groups appear in more than one validation fold")
    if s.get("horizon") is not None and s["policy"] != "time":
        raise SplitError("split.horizon: rolling-origin forecasts need split.policy 'time'")
    if s["policy"] == "time":
        t = dev[s["time_col"]]
        gap = to_delta(s["gap"], t)
        if s.get("horizon") is not None:
            h = to_delta(s["horizon"], t)
            if not to_delta(0, t) < h <= to_delta(s["val_window"], t):
                raise SplitError("split.horizon: must be positive and no longer than split.val_window")
        lag = s.get("max_feature_lag")
        if lag is not None and to_delta(lag, t) > gap:
            raise SplitError("split.gap: must be at least split.max_feature_lag (the longest feature lag/window)")
        if cfg["holdout"]["method"] != "last_window":
            raise SplitError("holdout.method: must be 'last_window' when split.policy is 'time'")
        hold_t = hold[s["time_col"]]
        if len(hold_t) and t.max() + gap >= hold_t.min():
            raise SplitError("split.gap: dev and holdout are closer than the gap")
        for k, f in enumerate(plan["folds"]):
            tr = dev[training_mask(dev, plan, k)][s["time_col"]]
            va = dev[dev["fold"] == k][s["time_col"]]
            if len(tr) and len(va) and tr.max() + gap >= va.min():
                raise SplitError(f"split.gap: fold {k} training rows are within the gap of its validation rows")
    for k in range(plan["n_folds"]):
        if not (dev["fold"] == k).any():
            raise SplitError(f"split: fold {k} has no validation rows")
        if not training_mask(dev, plan, k).any():
            raise SplitError(f"split: fold {k} has no training rows")
    if task["type"] == "classification":
        classes = set(dev[task["target"]].unique()) | set(hold[task["target"]].unique())
        for k in range(plan["n_folds"]):
            present = set(dev.loc[training_mask(dev, plan, k), task["target"]].unique())
            if present != classes:
                raise SplitError(
                    f"split: training rows of fold {k} are missing classes {sorted(classes - present, key=str)}; "
                    "use policy 'stratified' or 'stratified_group'")


def load_source(path) -> pd.DataFrame:
    p = str(path)
    if p.endswith(".parquet"):
        return pd.read_parquet(p)
    if p.endswith(".csv"):
        return pd.read_csv(p)
    raise SplitError(f"data.source: unsupported file type '{p}' (use .parquet or .csv)")
