"""The experiment ledger (experiments/ledger.tsv). The runner is its only writer. Pinned."""
from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["id", "parent", "commit", "eval_version", "model", "metric", "metric_sd", "delta_vs_best",
           "delta_vs_champion", "status", "runtime_s", "description", "tracking_url"]
STATUSES = ("keep", "discard", "inconclusive", "crash")


def path(root: Path = ROOT) -> Path:
    return root / "experiments" / "ledger.tsv"


def init(root: Path = ROOT):
    p = path(root)
    if not p.exists():
        p.write_text("\t".join(COLUMNS) + "\n")


def read(root: Path = ROOT) -> list[dict]:
    p = path(root)
    if not p.exists():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def fmt(x, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return f"{x:+.4f}" if signed else f"{x:.4f}"


def current_best(rows: list[dict], eval_version) -> dict | None:
    """The latest keep row on the current eval_version: the keep-rule reference."""
    for r in reversed(rows):
        if r["status"] == "keep" and str(r["eval_version"]) == str(eval_version):
            return r
    return None


def signed_delta(new: float, ref: float, direction: str) -> float:
    """Positive means better, whatever the metric's direction."""
    return (new - ref) if direction == "higher" else (ref - new)


def decide_status(new_metric: float, new_sd: float, best: dict | None, direction: str, k: float,
                  min_sd: float = 0.0, simplification: bool = False) -> tuple[str, float | None]:
    """keep: improvement beyond k x sd. inconclusive: within noise. discard: worse beyond noise.
    A simplification (removes code/features) that stays within noise is a keep."""
    if best is None or best.get("metric") in (None, ""):
        return "keep", None
    delta = signed_delta(new_metric, float(best["metric"]), direction)
    band = k * max(float(new_sd or 0.0), float(min_sd or 0.0))
    if delta > band:
        return "keep", delta
    if delta < -band:
        return "discard", delta
    return ("keep" if simplification else "inconclusive"), delta


def append(row: dict, root: Path = ROOT):
    init(root)
    clean = {c: str(row.get(c, "") if row.get(c) is not None else "").replace("\t", " ").replace("\n", " ")
             for c in COLUMNS}
    if clean["status"] not in STATUSES:
        raise ValueError(f"invalid status {clean['status']!r}")
    with path(root).open("a", newline="") as f:
        f.write("\t".join(clean[c] for c in COLUMNS) + "\n")
