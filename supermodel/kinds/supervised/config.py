"""Validation of the supervised kind's sections: task, split, holdout, metric."""
from __future__ import annotations

from supermodel.config import (
    GROUP_POLICIES, HOLDOUT_METHODS, METRIC_DIRECTIONS, SPLIT_POLICIES, SPLIT_REQUIRED, TASK_TYPES, TIME_FOLD_BY,
    _check, _duration_ok, _is_int, _is_num, _known_keys, _section, metric_base, metric_direction,
)

HOLDOUT_SIZE_KEYS = ("window", "frac", "n_rows", "periods")
BLOCKS = ("window", "rows", "period", "cutoffs", "group", "random", "column", "custom")
HOLDOUT_BY = ("window", "rows", "period", "cutoffs", "group", "random")
LEGACY_SPLIT_KEYS = {"policy", "group_col", "stratify_col", "time_col", "scheme", "val_window", "val_size",
                     "period_col", "fold_col"}
SPLIT_KEYS = {"folds", "size", "column", "cutoffs", "function", "n_folds", "order_by", "train_on", "gap",
              "train_window", "min_train", "keep_apart", "stratify", "n_bins", "repeats", "seed", "on_degenerate",
              "horizon", "max_feature_lag"}
LEGACY_HOLDOUT_KEYS = {"method", "frac", "window", "n_rows", "periods", "period_col", "group_col"}
HOLDOUT_KEYS = {"by", "size", "column", "cutoffs", "seed", "stratify", "keep_apart", "order_by"}


def _span_ok(v, units=("rows", "periods")) -> bool:
    """A duration ('7d', a number) or {rows: n} / {periods: n}."""
    if isinstance(v, dict):
        return len(v) == 1 and next(iter(v)) in units and _is_int(next(iter(v.values()))) and next(iter(v.values())) >= 0
    return _duration_ok(v)


def _size_ok(v) -> bool:
    return (_is_int(v) and v >= 1) or (isinstance(v, float) and 0 < v < 1) or _duration_ok(v)


def _validate_split(split: dict, complete: bool) -> None:
    by = split["folds"]
    _check(by in BLOCKS, "split.folds", f"must be one of {', '.join(BLOCKS)}")
    need = {"window": "size", "rows": "size", "period": "column", "column": "column", "group": "column",
            "cutoffs": "cutoffs", "custom": "function"}.get(by)
    if complete and need:
        _check(split.get(need) is not None, f"split.{need}", f"required for folds '{by}'")
    if split.get("size") is not None:
        _check(_size_ok(split["size"]), "split.size",
               "must be a duration ('364d'), a row count, a fraction of rows in (0, 1), or periods per block")
    for ck in ("column", "order_by", "keep_apart", "function"):
        if split.get(ck) is not None:
            _check(isinstance(split[ck], str), f"split.{ck}", "must be a column name" if ck != "function"
                   else "must be 'eval.<module>:<function>'")
    if split.get("cutoffs") is not None:
        _check(isinstance(split["cutoffs"], list) and split["cutoffs"], "split.cutoffs", "must be a list of boundaries")
    if split.get("stratify") is not None:
        _check(isinstance(split["stratify"], (str, bool)), "split.stratify", "must be a column name or true (the target)")
    if "train_on" in split:
        _check(split["train_on"] in ("past", "both"), "split.train_on", "must be 'past' or 'both'")
    if "on_degenerate" in split:
        _check(split["on_degenerate"] in ("error", "drop", "merge"), "split.on_degenerate",
               "must be 'error', 'drop' or 'merge'")
    if "repeats" in split:
        _check(_is_int(split["repeats"]) and split["repeats"] >= 1, "split.repeats", "must be an integer >= 1")
    for sk in ("gap", "train_window"):
        if split.get(sk) is not None:
            _check(_span_ok(split[sk]), f"split.{sk}", "must be a duration like '7d', {rows: n} or {periods: n}")
    if split.get("min_train") is not None:
        _check(_span_ok(split["min_train"], ("rows",)), "split.min_train", "must be a duration like '365d' or {rows: n}")


def _validate_holdout(hold: dict, split: dict | None, complete: bool) -> None:
    by = hold.get("by")
    if by is not None:
        _check(by in HOLDOUT_BY, "holdout.by", f"must be one of {', '.join(HOLDOUT_BY)}")
    if hold.get("size") is not None:
        _check(_size_ok(hold["size"]), "holdout.size",
               "must be a duration ('90d'), a row count, a fraction in (0, 1), or a number of periods")
    if complete and by == "period":
        _check(hold.get("column") or (split or {}).get("column"), "holdout.column",
               "required for a 'period' holdout (e.g. season)")
    if complete and by == "cutoffs":
        _check(hold.get("cutoffs") is not None, "holdout.cutoffs", "required: the date the holdout starts")
    if "seed" in hold:
        _check(_is_int(hold["seed"]), "holdout.seed", "must be an integer")
    ordered_split = bool((split or {}).get("order_by") or (split or {}).get("policy") == "time")
    if ordered_split and by is not None:
        _check(by in ("window", "rows", "period", "cutoffs"), "holdout.by",
               "an ordered split needs an ordered holdout (window, rows, period or cutoffs), so the holdout is "
               "the most recent data")


def _validate_legacy_split(split: dict, complete: bool) -> None:
    pol = split["policy"]
    _check(pol in SPLIT_POLICIES, "split.policy", f"must be one of {SPLIT_POLICIES}")
    if complete:
        for f in SPLIT_REQUIRED[pol]:
            _check(f in split and split[f] is not None, f"split.{f}", f"required for policy '{pol}'")
    if pol == "time":
        given = [k for k in TIME_FOLD_BY if split.get(k) is not None]
        if complete:
            _check(len(given) >= 1, "split.val_window",
                   "time folds need one of val_window (a duration like '364d'), val_size (rows, or a fraction "
                   "of dev rows) or period_col (one fold per value, e.g. season)")
        _check(len(given) <= 1, "split." + (given[-1] if given else "val_window"),
               "use only one of val_window, val_size and period_col")
        if split.get("scheme") == "sliding" and complete:
            _check(split.get("min_train") is not None, "split.min_train",
                   "required for scheme 'sliding' (the training window length)")
    if split.get("val_size") is not None:
        v = split["val_size"]
        _check((_is_int(v) and v >= 1) or (isinstance(v, float) and 0 < v < 1), "split.val_size",
               "must be a row count (integer >= 1) or a fraction of dev rows in (0, 1)")
    for ck in ("group_col", "stratify_col", "time_col", "fold_col", "period_col"):
        if ck in split:
            _check(isinstance(split[ck], str), f"split.{ck}", "must be a column name")
    if "scheme" in split:
        _check(split["scheme"] in ("expanding", "sliding"), "split.scheme", "must be 'expanding' or 'sliding'")
    if "n_folds" in split and pol != "time" and split["n_folds"] is not None:
        _check(_is_int(split["n_folds"]) and split["n_folds"] >= 2, "split.n_folds", "must be an integer >= 2")
    for dk in ("val_window", "gap", "min_train"):
        if dk in split:
            _check(_duration_ok(split[dk]), f"split.{dk}", "must be a non-negative number or a duration like '7d'")


def apply_defaults(cfg: dict) -> dict:
    """Fill the fields that have a sensible default, in place. Explicit values always win."""
    task = cfg.get("task") if isinstance(cfg.get("task"), dict) else {}
    split = cfg.get("split")
    if isinstance(split, dict) and split.get("policy") in SPLIT_POLICIES:
        pol = split["policy"]
        if pol in ("random", "stratified", "group", "stratified_group"):
            split.setdefault("n_folds", 5)
        if pol in ("random", "stratified", "stratified_group"):
            split.setdefault("seed", 42)
        if pol in ("stratified", "stratified_group") and task.get("target"):
            split.setdefault("stratify_col", task["target"])
        if pol == "time":
            if task.get("time_col"):
                split.setdefault("time_col", task["time_col"])
            split.setdefault("scheme", "expanding")
            split.setdefault("gap", 0)
            if "period_col" not in split:  # period folds default to every period but the first
                split.setdefault("n_folds", 3)
    hold = cfg.get("holdout")
    if isinstance(hold, dict) and hold.get("method") in HOLDOUT_METHODS:
        if hold["method"] != "last_window":
            hold.setdefault("frac", 0.15)
            hold.setdefault("seed", 42)
        elif not any(hold.get(k) is not None for k in HOLDOUT_SIZE_KEYS):
            hold["frac"] = 0.15
    metric = cfg.get("metric")
    if isinstance(metric, dict) and isinstance(metric.get("primary"), str):
        metric.setdefault("aggregation", "fold_mean")
        d = metric_direction(metric["primary"])
        if d in ("higher", "lower"):
            metric.setdefault("direction", d)
    return cfg


def validate_sections(cfg: dict, complete: bool) -> None:
    apply_defaults(cfg)
    task = _section(cfg, "task", True)
    _known_keys(task, "task", {"type", "target", "id_cols", "features", "exclude", "query_col",
                               "time_col", "series_col", "classes", "quantiles"})
    if "quantiles" in task:
        _check(isinstance(task["quantiles"], list) and all(_is_num(q) and 0 < q < 1 for q in task["quantiles"]),
               "task.quantiles", "must be a list of quantiles in (0, 1), e.g. [0.1, 0.5, 0.9]")
    _check("type" in task, "task.type", "required")
    _check(task["type"] in TASK_TYPES, "task.type", f"must be one of {TASK_TYPES}")
    _check(isinstance(task.get("target"), str), "task.target", "required string")
    for lk in ("id_cols", "exclude"):
        if lk in task:
            _check(isinstance(task[lk], list) and all(isinstance(c, str) for c in task[lk]),
                   f"task.{lk}", "must be a list of column names")
    feats = task.get("features", "all_except_meta")
    _check(feats == "all_except_meta" or (isinstance(feats, list) and all(isinstance(c, str) for c in feats)),
           "task.features", "must be 'all_except_meta' or a list of column names")
    for sk in ("query_col", "time_col", "series_col"):
        if sk in task:
            _check(isinstance(task[sk], str), f"task.{sk}", "must be a column name")
    if task["type"] == "ranking":
        _check("query_col" in task, "task.query_col", "required for task.type 'ranking'")

    split = _section(cfg, "split", complete)
    if split is not None:
        _known_keys(split, "split", LEGACY_SPLIT_KEYS | SPLIT_KEYS)
        _check("policy" in split or "folds" in split, "split.folds",
               f"required: how to make folds ({', '.join(BLOCKS)}), or a legacy split.policy")
        _check(not ("policy" in split and "folds" in split), "split.folds", "use split.folds or split.policy, not both")
        if "policy" in split:
            _validate_legacy_split(split, complete)
        else:
            _validate_split(split, complete)
        if "n_folds" in split and split["n_folds"] is not None:
            _check(_is_int(split["n_folds"]) and split["n_folds"] >= 1, "split.n_folds", "must be an integer >= 1")
        if "seed" in split:
            _check(_is_int(split["seed"]), "split.seed", "must be an integer")
        if "n_bins" in split:
            _check(_is_int(split["n_bins"]) and split["n_bins"] >= 2, "split.n_bins", "must be an integer >= 2")
        if split.get("horizon") is not None:
            _check(split.get("policy") == "time" or split.get("order_by") or task.get("time_col"), "split.horizon",
                   "rolling-origin forecasts need an order column (split.order_by or a time split)")
            _check(_duration_ok(split["horizon"]) and split["horizon"] not in (0, "0", "0d"), "split.horizon",
                   "must be a positive number or a duration like '1d'")
        if "max_feature_lag" in split:
            _check(_duration_ok(split["max_feature_lag"]), "split.max_feature_lag",
                   "must be a non-negative number or a duration like '7d'")
        if complete and "max_feature_lag" in split and _is_num(split.get("gap")) and _is_num(split["max_feature_lag"]):
            _check(split["gap"] >= split["max_feature_lag"], "split.gap", "must be at least split.max_feature_lag (embargo)")

    hold = _section(cfg, "holdout", complete)
    if hold is not None:
        _known_keys(hold, "holdout", LEGACY_HOLDOUT_KEYS | HOLDOUT_KEYS)
        _check(not ("method" in hold and "by" in hold), "holdout.by", "use holdout.by or holdout.method, not both")
        if "by" in hold or "method" not in hold:
            _validate_holdout(hold, split, complete)
            hold = None
    if hold is not None:
        m = hold["method"]
        _check(m in HOLDOUT_METHODS, "holdout.method", f"must be one of {HOLDOUT_METHODS}")
        if m == "last_window":
            given = [k for k in HOLDOUT_SIZE_KEYS if hold.get(k) is not None]
            _check(len(given) <= 1, "holdout." + (given[-1] if given else "window"),
                   "use only one of window (duration), frac (fraction of rows), n_rows or periods")
            if hold.get("periods") is not None:
                _check(_is_int(hold["periods"]) and hold["periods"] >= 1, "holdout.periods", "must be an integer >= 1")
                if complete:
                    _check(hold.get("period_col") or (split or {}).get("period_col"), "holdout.period_col",
                           "required for holdout.periods (or set split.period_col)")
        if hold.get("n_rows") is not None:
            _check(_is_int(hold["n_rows"]) and hold["n_rows"] >= 1, "holdout.n_rows", "must be an integer >= 1")
        if "frac" in hold:
            _check(_is_num(hold["frac"]) and 0 < hold["frac"] < 1, "holdout.frac", "must be a number in (0, 1)")
        if "window" in hold:
            _check(_duration_ok(hold["window"]), "holdout.window", "must be a number or a duration like '90d'")
        if "seed" in hold:
            _check(_is_int(hold["seed"]), "holdout.seed", "must be an integer")
        if split is not None and "policy" in split:
            pol = split["policy"]
            if pol == "time":
                _check(m == "last_window", "holdout.method", "must be 'last_window' when split.policy is 'time'")
            if pol in GROUP_POLICIES:
                _check(m in ("group", "stratified_group"), "holdout.method",
                       f"must be group-based when split.policy is '{pol}' (no group may span dev and holdout)")
        if m in ("group", "stratified_group") and complete:
            gc = hold.get("group_col") or (split or {}).get("group_col")
            _check(gc is not None, "holdout.group_col", f"required for method '{m}' (or set split.group_col)")
        if m == "last_window" and complete:
            _check((split or {}).get("time_col") or task.get("time_col"), "split.time_col",
                   "required for holdout method 'last_window'")

    metric = _section(cfg, "metric", complete)
    if metric is not None:
        _known_keys(metric, "metric", {"primary", "aggregation", "direction", "secondary", "segments", "filter"})
        if "filter" in metric:
            _check(isinstance(metric["filter"], str), "metric.filter", "must be a pandas query string")
        if complete:
            for f in ("primary", "aggregation", "direction"):
                _check(f in metric, f"metric.{f}", "required")
        if "primary" in metric:
            p = metric["primary"]
            _check(isinstance(p, str) and (p.startswith("custom:") or metric_base(p) in METRIC_DIRECTIONS),
                   "metric.primary", f"unknown metric '{p}'")
            _check(metric_direction(p) != "none", "metric.primary", f"'{p}' has no direction; use it as secondary")
        if "aggregation" in metric:
            _check(metric["aggregation"] in ("fold_mean", "pooled"), "metric.aggregation", "must be 'fold_mean' or 'pooled'")
        if "direction" in metric:
            _check(metric["direction"] in ("higher", "lower"), "metric.direction", "must be 'higher' or 'lower'")
            d = metric_direction(metric.get("primary", ""))
            if d in ("higher", "lower"):
                _check(metric["direction"] == d, "metric.direction", f"{metric['primary']} is {d}-is-better")
        for s in metric.get("secondary", []) or []:
            _check(isinstance(s, str) and (s.startswith("custom:") or metric_base(s) in METRIC_DIRECTIONS),
                   "metric.secondary", f"unknown metric '{s}'")
        if "segments" in metric:
            _check(isinstance(metric["segments"], list), "metric.segments", "must be a list of column names")
