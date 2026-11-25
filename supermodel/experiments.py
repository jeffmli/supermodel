"""Creating experiment folders (/new-experiment) and baseline configs."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

# The supervised baselines, importable from here for existing callers.
from supermodel.kinds.supervised.kind import baseline_config  # noqa: F401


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


def create(root: Path, hypothesis: str, *, parent: str | None = None, config: dict | None = None,
           config_path: Path | None = None, changes: dict | None = None, expected_effect: str = "",
           slug: str | None = None) -> Path:
    """Create E###-<slug>/ with hypothesis.md and a config.yaml copied from the parent
    (or the kind's baseline when there is no parent)."""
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
        from supermodel import kinds
        exp_cfg = kinds.for_config(cfg).baseline_experiment(cfg)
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
