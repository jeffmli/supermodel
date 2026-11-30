"""The experiment ledger (experiments/ledger.tsv). The runner is its only writer. Pinned."""
from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["id", "parent", "commit", "eval_version", "model", "metric", "metric_sd", "delta_vs_best",
           "delta_vs_champion", "status", "runtime_s", "description", "tracking_url"]
# first: the reference on its eval version. better / worse: beyond the noise band against the best run.
# within_noise: inside it, so not an improvement. Older ledgers used keep / discard / inconclusive.
STATUSES = ("first", "better", "worse", "within_noise", "crash")
LEGACY_STATUSES = ("keep", "discard", "inconclusive")

# Two-sided 95% Student t quantiles by degrees of freedom (n units - 1); normal beyond 30.
_T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
        2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
        2.045, 2.042)


def t95(df: int) -> float:
    return _T95[df - 1] if 1 <= df <= len(_T95) else 1.96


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


def _score(r: dict) -> float | None:
    try:
        v = float(r.get("metric"))
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def current_best(rows: list[dict], eval_version, direction: str = "higher") -> dict | None:
    """The best-scoring scored row on this eval_version (the earliest one on a tie): the
    reference every new run is compared with. Status plays no part, so old ledgers work too."""
    best, best_v = None, None
    for r in rows:
        v = _score(r)
        if r.get("status") == "crash" or v is None or str(r.get("eval_version")) != str(eval_version):
            continue
        if best is None or signed_delta(v, best_v, direction) > 0:
            best, best_v = r, v
    return best


def signed_delta(new: float, ref: float, direction: str) -> float:
    """Positive means better, whatever the metric's direction."""
    return (new - ref) if direction == "higher" else (ref - new)


def compare(new_metric: float, best: dict | None, direction: str, k: float = 1.0, min_sd: float = 0.0,
            paired: dict | None = None, new_sd: float | None = None) -> tuple[str, float | None, dict | None]:
    """Status of a new run against the best run, plus how the noise band was measured.

    The band is k x the 95% interval of the per-fold (or per-case) differences between the two runs,
    which share their folds: what both runs find hard cancels out, so only the real disagreement counts.
    When those differences aren't available (older results, no per-unit scores) it falls back to
    k x the new run's own spread. min_sd is a floor, so a deterministic method's tiny gain isn't 'better'.
    """
    if best is None or _score(best) is None:
        return "first", None, None
    delta = signed_delta(new_metric, _score(best), direction)
    per = (paired or {}).get("per_fold_delta") or []
    if len(per) >= 2:
        n = len(per)
        mean = sum(per) / n
        sd = math.sqrt(sum((d - mean) ** 2 for d in per) / (n - 1))
        se = sd / math.sqrt(n)
        band = max(k * t95(n - 1) * se, float(min_sd or 0.0))
        noise = {"method": "paired", "against": best.get("id"), "n_units": n, "se": se, "t": t95(n - 1),
                 "k": k, "band": band}
    elif new_sd is not None:
        band = k * max(float(new_sd), float(min_sd or 0.0))
        noise = {"method": "spread", "against": best.get("id"), "k": k, "band": band}
    else:
        band = float(min_sd or 0.0)
        noise = {"method": "none", "against": best.get("id"), "band": band,
                 "note": "no per-unit scores or std: only min_sd separates better from noise"}
    if delta > band:
        status = "better"
    elif delta < -band:
        status = "worse"
    else:
        status = "within_noise"
    return status, delta, noise


def append(row: dict, root: Path = ROOT):
    init(root)
    clean = {c: str(row.get(c, "") if row.get(c) is not None else "").replace("\t", " ").replace("\n", " ")
             for c in COLUMNS}
    if clean["status"] not in STATUSES:  # new rows never use the legacy labels
        raise ValueError(f"invalid status {clean['status']!r}")
    with path(root).open("a", newline="") as f:
        f.write("\t".join(clean[c] for c in COLUMNS) + "\n")
