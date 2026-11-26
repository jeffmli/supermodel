"""Validation of the supervised kind's sections: task, split, holdout, metric."""
from __future__ import annotations

from supermodel.config import (
    GROUP_POLICIES, HOLDOUT_METHODS, METRIC_DIRECTIONS, SPLIT_POLICIES, SPLIT_REQUIRED, TASK_TYPES,
    _check, _duration_ok, _is_int, _is_num, _known_keys, _section, metric_base, metric_direction,
)


def validate_sections(cfg: dict, complete: bool) -> None:
    task = _section(cfg, "task", True)
    _known_keys(task, "task", {"type", "target", "id_cols", "features", "exclude", "query_col",
                               "time_col", "series_col", "classes"})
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
        _known_keys(split, "split", {"policy", "n_folds", "seed", "group_col", "stratify_col", "n_bins",
                                     "time_col", "scheme", "val_window", "gap", "min_train", "fold_col",
                                     "max_feature_lag", "horizon"})
        _check("policy" in split, "split.policy", "required")
        pol = split["policy"]
        _check(pol in SPLIT_POLICIES, "split.policy", f"must be one of {SPLIT_POLICIES}")
        if complete:
            for f in SPLIT_REQUIRED[pol]:
                _check(f in split and split[f] is not None, f"split.{f}", f"required for policy '{pol}'")
        if "n_folds" in split:
            _check(_is_int(split["n_folds"]) and split["n_folds"] >= 2, "split.n_folds", "must be an integer >= 2")
        if "seed" in split:
            _check(_is_int(split["seed"]), "split.seed", "must be an integer")
        if "n_bins" in split:
            _check(_is_int(split["n_bins"]) and split["n_bins"] >= 2, "split.n_bins", "must be an integer >= 2")
        for ck in ("group_col", "stratify_col", "time_col", "fold_col"):
            if ck in split:
                _check(isinstance(split[ck], str), f"split.{ck}", "must be a column name")
        if "scheme" in split:
            _check(split["scheme"] in ("expanding", "sliding"), "split.scheme", "must be 'expanding' or 'sliding'")
        if split.get("horizon") is not None:
            _check(pol == "time", "split.horizon", "only applies to split.policy 'time' (rolling-origin forecasts)")
            _check(_duration_ok(split["horizon"]) and split["horizon"] not in (0, "0", "0d"), "split.horizon",
                   "must be a positive number or a duration like '1d'")
        for dk in ("val_window", "gap", "min_train", "max_feature_lag"):
            if dk in split:
                _check(_duration_ok(split[dk]), f"split.{dk}", "must be a non-negative number or a duration like '7d'")
        if pol == "time" and complete and "max_feature_lag" in split:
            if _is_num(split["gap"]) and _is_num(split["max_feature_lag"]):
                _check(split["gap"] >= split["max_feature_lag"], "split.gap",
                       "must be at least split.max_feature_lag (embargo)")

    hold = _section(cfg, "holdout", complete)
    if hold is not None:
        _known_keys(hold, "holdout", {"method", "frac", "window", "seed", "group_col"})
        _check("method" in hold, "holdout.method", "required")
        m = hold["method"]
        _check(m in HOLDOUT_METHODS, "holdout.method", f"must be one of {HOLDOUT_METHODS}")
        if complete:
            if m == "last_window":
                _check("window" in hold, "holdout.window", "required for method 'last_window'")
            else:
                _check("frac" in hold, "holdout.frac", f"required for method '{m}'")
            if m in ("random", "stratified", "stratified_group"):
                _check("seed" in hold, "holdout.seed", f"required for method '{m}'")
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
        _known_keys(metric, "metric", {"primary", "aggregation", "direction", "secondary", "segments"})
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
