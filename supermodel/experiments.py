"""Creating experiment folders (/new-experiment) and baseline configs."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

BASELINES = {
    "classification": {"steps": [{"name": "ordinal_encode"}, {"name": "impute_median"}, {"name": "standard_scale"}],
                       "estimator": {"name": "logistic", "params": {"C": 1.0}}},
    "regression": {"steps": [{"name": "ordinal_encode"}, {"name": "impute_median"}, {"name": "standard_scale"}],
                   "estimator": {"name": "linear", "params": {"alpha": 1.0}}},
    "ranking": {"steps": [{"name": "ordinal_encode"}, {"name": "impute_median"}, {"name": "standard_scale"}],
                "estimator": {"name": "linear", "params": {"alpha": 1.0}}},
    "forecasting": {"steps": [],
                    "estimator": {"name": "naive_forecast", "params": {"series_col": None, "order_col": None, "window": 28}}},
    "custom": {"steps": [{"name": "ordinal_encode"}, {"name": "impute_median"}],
               "estimator": {"name": "mean"}},
}


def slugify(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (s[:max_len].rstrip("-")) or "experiment"


def existing_ids(root: Path) -> list[int]:
    d = Path(root) / "experiments"
    out = []
    for p in d.iterdir() if d.exists() else []:
        m = re.match(r"E(\d{3,})", p.name)
        if p.is_dir() and m:
            out.append(int(m.group(1)))
    return sorted(out)


def next_id(root: Path) -> str:
    ids = existing_ids(root)
    return f"E{(ids[-1] + 1 if ids else 1):03d}"


def find(root: Path, exp_id: str) -> Path:
    d = Path(root) / "experiments"
    hits = sorted(p for p in d.iterdir() if p.is_dir() and (p.name == exp_id or p.name.startswith(exp_id + "-")))
    if not hits:
        raise FileNotFoundError(f"experiment {exp_id} not found")
    return hits[0]


def baseline_config(task_type: str) -> dict:
    import copy
    return copy.deepcopy(BASELINES[task_type])


def create(root: Path, hypothesis: str, *, parent: str | None = None, config: dict | None = None,
           config_path: Path | None = None, changes: dict | None = None, expected_effect: str = "",
           slug: str | None = None) -> Path:
    """Create E###-<slug>/ with hypothesis.md and a config.yaml copied from the parent
    (or the task's baseline when there is no parent)."""
    root = Path(root)
    from supermodel import config as C
    cfg = C.parse(C.read_text(root))
    eid = next_id(root)
    if config is not None:
        exp_cfg = dict(config)
    elif config_path is not None:
        exp_cfg = yaml.safe_load(Path(config_path).read_text())
    elif parent:
        exp_cfg = yaml.safe_load((find(root, parent) / "config.yaml").read_text())
    else:
        exp_cfg = {"model_class": "tabular", **baseline_config(cfg["task"]["type"]), "seed": 42}
    exp_cfg = dict(exp_cfg)
    for k in ("simplification", "timeout_s"):
        if config is None:
            exp_cfg.pop(k, None)
    if changes:
        exp_cfg.update(changes)
    exp_cfg["parent"] = parent.split("-")[0] if parent else None
    exp_cfg["hypothesis"] = hypothesis.strip().splitlines()[0]
    ordered = {"parent": exp_cfg.pop("parent"), "hypothesis": exp_cfg.pop("hypothesis")}
    ordered.update(exp_cfg)
    d = root / "experiments" / f"{eid}-{slug or slugify(hypothesis)}"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(ordered, sort_keys=False))
    (d / "hypothesis.md").write_text(
        f"# {eid}: {ordered['hypothesis']}\n\n- Parent: {ordered['parent'] or 'none (baseline)'}\n"
        f"- Expected effect: {expected_effect or 'TODO: state the expected effect before running'}\n")
    (d / "notes.md").write_text("<!-- 2-5 lines after the run: what happened and your best guess why -->\n")
    return d
