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
# Pinned for every kind; each kind adds its own `pinned_sections`.
CORE_PINNED_SECTIONS = ("kind", "keep_rule", "promote")
TOP_LEVEL = ("project", "kind", "evaluation", "task", "data", "split", "holdout", "metric", "keep_rule", "promote", "run",
             "dependencies", "notes", "trust")
SUGGESTED_MARKER = "# suggested:"

# Required split fields per policy (the spec's table). No defaults are ever filled in.
# Fields with no sensible default; everything else is filled by the kind's apply_defaults
# (n_folds 5, seed 42, stratify on the target, expanding time folds with no gap, ...).
SPLIT_REQUIRED = {
    "random": [],
    "stratified": [],
    "group": ["group_col"],
    "stratified_group": ["group_col"],
    "time": ["time_col"],  # plus one of TIME_FOLD_BY's keys
    "predefined": ["fold_col"],
}
# How time folds are sized: a date window, a row count/fraction, or one fold per period (e.g. season).
TIME_FOLD_BY = {"val_window": "window", "val_size": "rows", "period_col": "period"}
GROUP_POLICIES = ("group", "stratified_group")

# Metric name -> direction. Ranking metrics take an @k suffix.
METRIC_DIRECTIONS = {
    "roc_auc": "higher", "pr_auc": "higher", "log_loss": "lower", "accuracy": "higher",
    "macro_f1": "higher", "calibration_error": "lower",
    "rmse": "lower", "mae": "lower", "r2": "higher", "pinball": "lower",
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

    if "dependencies" in cfg:
        from supermodel import deps
        bad = deps.problems_in(cfg["dependencies"])
        _check(bad is None, "dependencies", bad or "")

    if "trust" in cfg:
        _check(cfg["trust"] in ("standard", "strict"), "trust", "must be 'standard' or 'strict'")
    kname = cfg.get("kind", "supervised")
    if kname == "unset":
        for sec in ("task", "split", "holdout", "metric", "evaluation"):
            _check(sec not in cfg, sec, "not used by kind 'unset'")
        _check(not complete, "kind", "not set; describe what you want to build and Claude will run /setup")
    else:
        from supermodel import kinds
        _check(kname in kinds.NAMES, "kind", f"must be one of {kinds.NAMES} (or 'unset')")
        kinds.get(kname).validate(cfg, complete)

    data = _section(cfg, "data", False)
    if data is not None:
        _known_keys(data, "data", {"source", "format"})
        _check(isinstance(data.get("source"), str), "data.source", "required string")

    if complete and kname != "unset":  # defaults the modeler can override; they're shown at freeze
        if cfg.get("keep_rule") is None:
            cfg["keep_rule"] = {"k": 1.0}
        if kname != "custom" and cfg.get("promote") is None:
            cfg["promote"] = {"tolerance": 0.0, "max_holdout_reads": 5}
    keep = _section(cfg, "keep_rule", complete)
    if keep is not None:
        _known_keys(keep, "keep_rule", {"k", "min_sd"})
        if complete:
            _check("k" in keep, "keep_rule.k", "required")
        if "k" in keep:
            _check(_is_num(keep["k"]) and keep["k"] >= 0, "keep_rule.k", "must be a non-negative number")
        if "min_sd" in keep:
            _check(_is_num(keep["min_sd"]) and keep["min_sd"] >= 0, "keep_rule.min_sd", "must be a non-negative number")

    prom = _section(cfg, "promote", complete and kname != "custom")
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
            "supermodel.yaml: suggested values have not been confirmed. `supermodel freeze` shows each one "
            f"to accept or edit (or delete its '# suggested:' marker by hand):\n{lines}")
    return validate(parse(text), complete=True)


# ---------------------------------------------------------------- canonical hashing
def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def section_hashes(cfg: dict) -> dict[str, str]:
    """sha256 of each pinned section's parsed, canonicalized form (comments and the
    data/run sections never affect these)."""
    secs = list(PINNED_SECTIONS) + [s for s in ("kind", "evaluation", "trust") if s in cfg]
    return {s: hashlib.sha256(canonical(cfg.get(s)).encode()).hexdigest() for s in secs}


def kind_name(cfg: dict) -> str:
    return cfg.get("kind", "supervised")


def primary_name(cfg: dict) -> str:
    from supermodel import kinds
    return kinds.for_config(cfg).primary_name(cfg)


def direction(cfg: dict) -> str:
    from supermodel import kinds
    return kinds.for_config(cfg).direction(cfg)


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
