"""Loading and validating supermodel.yaml.

The file is parsed with yaml.safe_load and checked against an explicit schema so a
typo or wrong type fails at load time. `validate_for_freeze` additionally requires
every modeler-owned field and refuses while any `# suggested:` marker remains.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

TASK_TYPES = ("classification", "regression", "ranking", "forecasting", "custom")
SPLIT_POLICIES = ("random", "stratified", "group", "stratified_group", "time", "predefined")
HOLDOUT_METHODS = ("group", "stratified", "stratified_group", "random", "last_window")
PINNED_SECTIONS = ("task", "split", "holdout", "metric", "keep_rule", "promote")
TOP_LEVEL = ("project", "task", "data", "split", "holdout", "metric", "keep_rule", "promote", "run")
SUGGESTED_MARKER = "# suggested:"

# Required split fields per policy (the spec's table). No defaults are ever filled in.
SPLIT_REQUIRED = {
    "random": ["n_folds", "seed"],
    "stratified": ["n_folds", "seed", "stratify_col"],
    "group": ["n_folds", "group_col"],
    "stratified_group": ["n_folds", "seed", "group_col", "stratify_col"],
    "time": ["time_col", "scheme", "n_folds", "val_window", "gap", "min_train"],
    "predefined": ["fold_col"],
}
GROUP_POLICIES = ("group", "stratified_group")

# Metric name -> direction. Ranking metrics take an @k suffix.
METRIC_DIRECTIONS = {
    "roc_auc": "higher", "pr_auc": "higher", "log_loss": "lower", "accuracy": "higher",
    "macro_f1": "higher", "calibration_error": "lower",
    "rmse": "lower", "mae": "lower", "r2": "higher",
    "ndcg": "higher", "map": "higher", "recall": "higher",
    "wape": "lower", "mase": "lower", "bias": "none",
}


class ConfigError(ValueError):
    """A problem with supermodel.yaml. The message always names the field."""


def metric_base(name: str) -> str:
    if name.startswith("custom:"):
        return "custom"
    return name.split("@", 1)[0]


def metric_direction(name: str) -> str | None:
    if name.startswith("custom:"):
        return None
    return METRIC_DIRECTIONS.get(metric_base(name))


def read_text(root: Path) -> str:
    path = Path(root) / "supermodel.yaml"
    if not path.is_file():
        raise ConfigError("supermodel.yaml: file not found")
    return path.read_text()


def parse(text: str) -> dict:
    try:
        cfg = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"supermodel.yaml: not valid YAML ({exc})") from exc
    if not isinstance(cfg, dict):
        raise ConfigError("supermodel.yaml: top level must be a mapping")
    return cfg


def suggested_markers(text: str) -> list[tuple[int, str]]:
    return [(i + 1, line.strip()) for i, line in enumerate(text.splitlines()) if SUGGESTED_MARKER in line]


# ---------------------------------------------------------------- type checks
def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return (isinstance(v, (int, float))) and not isinstance(v, bool)


def _check(cond: bool, field: str, msg: str):
    if not cond:
        raise ConfigError(f"{field}: {msg}")


def _duration_ok(v) -> bool:
    if _is_num(v):
        return v >= 0
    if isinstance(v, str):
        return bool(re.fullmatch(r"\s*\d+(\.\d+)?\s*[a-zA-Z]+\s*", v))
    return False


def _section(cfg: dict, name: str, required: bool) -> dict | None:
    sec = cfg.get(name)
    if sec is None:
        if required:
            raise ConfigError(f"{name}: section is required")
        return None
    _check(isinstance(sec, dict), name, "must be a mapping")
    return sec


def _known_keys(sec: dict, name: str, allowed: set[str]):
    for k in sec:
        _check(k in allowed, f"{name}.{k}", f"unknown field (allowed: {', '.join(sorted(allowed))})")


def validate(cfg: dict, *, complete: bool) -> dict:
    """Validate types of every present field. With complete=True, require every
    modeler-owned field for the chosen policy/method (used by freeze and the runner)."""
    for k in cfg:
        _check(k in TOP_LEVEL, k, f"unknown top-level section (allowed: {', '.join(TOP_LEVEL)})")

    proj = _section(cfg, "project", False)
    if proj is not None:
        _known_keys(proj, "project", {"id", "name"})
        if "id" in proj:
            _check(isinstance(proj["id"], str) and re.fullmatch(r"[A-Za-z0-9_.-]+", proj["id"]) is not None,
                   "project.id", "must be a simple identifier")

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

    data = _section(cfg, "data", True)
    _known_keys(data, "data", {"source", "format"})
    _check(isinstance(data.get("source"), str), "data.source", "required string")

    split = _section(cfg, "split", complete)
    if split is not None:
        _known_keys(split, "split", {"policy", "n_folds", "seed", "group_col", "stratify_col", "n_bins",
                                     "time_col", "scheme", "val_window", "gap", "min_train", "fold_col",
                                     "max_feature_lag"})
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

    keep = _section(cfg, "keep_rule", complete)
    if keep is not None:
        _known_keys(keep, "keep_rule", {"k", "min_sd"})
        if complete:
            _check("k" in keep, "keep_rule.k", "required")
        if "k" in keep:
            _check(_is_num(keep["k"]) and keep["k"] >= 0, "keep_rule.k", "must be a non-negative number")
        if "min_sd" in keep:
            _check(_is_num(keep["min_sd"]) and keep["min_sd"] >= 0, "keep_rule.min_sd", "must be a non-negative number")

    prom = _section(cfg, "promote", complete)
    if prom is not None:
        _known_keys(prom, "promote", {"tolerance", "max_holdout_reads"})
        if complete:
            _check("tolerance" in prom, "promote.tolerance", "required")
            _check("max_holdout_reads" in prom, "promote.max_holdout_reads", "required")
        if "tolerance" in prom:
            _check(_is_num(prom["tolerance"]) and prom["tolerance"] >= 0, "promote.tolerance", "must be a non-negative number")
        if "max_holdout_reads" in prom:
            _check(_is_int(prom["max_holdout_reads"]) and prom["max_holdout_reads"] >= 1,
                   "promote.max_holdout_reads", "must be an integer >= 1")

    run = _section(cfg, "run", False)
    if run is not None:
        _known_keys(run, "run", {"timeout_s"})
        if "timeout_s" in run:
            _check(_is_num(run["timeout_s"]) and run["timeout_s"] > 0, "run.timeout_s", "must be a positive number")
    return cfg


def load(root: Path, *, complete: bool = True) -> dict:
    return validate(parse(read_text(root)), complete=complete)


def validate_for_freeze(root: Path) -> dict:
    text = read_text(root)
    marks = suggested_markers(text)
    if marks:
        lines = "\n".join(f"  line {n}: {l}" for n, l in marks)
        raise ConfigError(
            "supermodel.yaml: suggested values have not been confirmed. Read each one, edit or accept it, "
            f"and delete its '# suggested:' marker before freezing:\n{lines}")
    return validate(parse(text), complete=True)


# ---------------------------------------------------------------- canonical hashing
def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def section_hashes(cfg: dict) -> dict[str, str]:
    """sha256 of each pinned section's parsed, canonicalized form (comments and the
    data/run sections never affect these)."""
    return {s: hashlib.sha256(canonical(cfg.get(s)).encode()).hexdigest() for s in PINNED_SECTIONS}


# ---------------------------------------------------------------- data contract
def meta_columns(cfg: dict) -> list[str]:
    task, split = cfg["task"], cfg.get("split") or {}
    cols = ["row_id"]
    for c in task.get("id_cols", []) or []:
        cols.append(c)
    for c in (split.get("group_col"), split.get("time_col"), task.get("query_col"), task.get("time_col"),
              task.get("series_col"), (cfg.get("holdout") or {}).get("group_col")):
        if c:
            cols.append(c)
    out = []
    for c in cols:
        if c not in out:
            out.append(c)
    return out


def feature_columns(columns, cfg: dict) -> list[str]:
    """X = feature columns only: never the target, fold, row_id, or meta columns
    unless explicitly listed as features."""
    task = cfg["task"]
    target = task["target"]
    feats = task.get("features", "all_except_meta")
    forbidden = {target, "fold", "row_id"}
    fold_col = (cfg.get("split") or {}).get("fold_col")
    if fold_col:
        forbidden.add(fold_col)
    if isinstance(feats, list):
        bad = [c for c in feats if c in forbidden]
        if bad:
            raise ConfigError(f"task.features: {bad} can never be features (target/fold/row_id)")
        missing = [c for c in feats if c not in columns]
        if missing:
            raise ConfigError(f"task.features: columns not in data: {missing}")
        return list(feats)
    meta = set(meta_columns(cfg))
    exclude = set(task.get("exclude", []) or [])
    return [c for c in columns if c not in forbidden and c not in meta and c not in exclude]
