"""Saved evaluation reviews. Build once from runner artifacts, render from JSON."""
import json
import tempfile
from pathlib import Path
from uuid import uuid4

from supermodel import config, experiments, integrity, memory
from supermodel.util import now_iso


def snapshot(root, ids, title, decision, interpretation, next_step, promotion=False):
    facts = memory.facts(root)
    version = facts["version"]
    rows = {r["id"]: r for r in facts["rows"] if str(r["eval_version"]) == str(version)}
    if version is None or not rows:
        raise ValueError("A review needs a completed run on the current frozen evaluation.")
    champ = facts["champion"]
    current = champ and not champ.get("stale") and str(champ["eval_version"]) == str(version)
    baseline = facts["baseline"]["id"]
    champion_id = champ["experiment"].split("-")[0] if current else None
    selected = [baseline, *([champion_id] if current else []), *(ids or [next(reversed(rows))])]
    runs = []
    for eid in dict.fromkeys(selected):
        if eid not in rows:
            raise ValueError(f"{eid} has no ledger row for evaluation v{version}.")
        folder = experiments.find(root, eid)
        path = folder / "results.json"
        result = json.loads(path.read_text())
        row = rows[eid]
        if any(str(result[k]) != row[k] for k in ("id", "commit", "status", "eval_version")):
            raise ValueError(f"{eid}: results.json and the selected ledger row disagree.")
        metric = result.get("metric") or {}
        scores = {name: {k: score[k] for k in ("value", "std", "per_fold", "per_unit") if k in score}
                  for name, score in (metric.get("secondary") or {}).items()}
        primary = metric.get("primary")
        if primary:
            scores[primary["name"]] = {k: primary[k] for k in ("value", "std", "per_fold", "per_unit") if k in primary}
        runs.append(dict(id=eid, model=row["model"], commit=row["commit"], status=row["status"],
                         folder=folder.relative_to(root).as_posix(), scores=scores,
                         results_sha256=integrity.sha256_file(path), best_at_run=result.get("best_at_run")))
    holdout = None
    if promotion:
        if not current or not champ.get("holdout_result"):
            raise ValueError("No recorded promotion result for the current champion and evaluation.")
        holdout = {k: champ["holdout_result"][k] for k in ("value", "passed", "read_at")}
    manifest = facts["manifest"]
    return dict(schema_version=1, title=title, created_at=now_iso(), eval_version=version,
                manifest_sha256=integrity.sha256_file(root / "eval/manifest.json"),
                frozen_files=manifest["files"], frozen_config=manifest["config"],
                primary=config.primary_name(facts["cfg"]), direction=config.direction(facts["cfg"]),
                baseline=baseline, champion=champion_id, runs=runs, promotion=holdout,
                decision=decision, interpretation=interpretation, next_step=next_step)


def markdown(review):
    if review.get("schema_version") != 1:
        raise ValueError("Unsupported review schema version.")
    lines = [f"# {review['title']}", "", "## Decision", "", review["decision"], "",
             f"Evaluation v{review['eval_version']} · {review['primary']} ({review['direction']} is better) · "
             f"{review['created_at']}", "", "| Experiment | Role | Dev score | SD | Runner verdict | Evidence |",
             "|---|---|---:|---:|---|---|"]
    for run in review["runs"]:
        roles = [role for role in ("baseline", "champion") if review[role] == run["id"]]
        score = run["scores"].get(review["primary"], {})
        base = "../../../" + run["folder"]
        value = "—" if score.get("value") is None else f"{score['value']:.5g}"
        sd = "—" if score.get("std") is None else f"{score['std']:.5g}"
        lines.append(f"| {run['id']} | {', '.join(roles) or 'challenger'} | {value} | "
                     f"{sd} | {run['status']} | "
                     f"[Config]({base}/config.yaml) · [Result]({base}/results.json) |")
    lines += ["", "Runner verdicts compare each run with the best available at run time.",
              "", "## Interpretation", "", review["interpretation"]]
    if review["promotion"]:
        p = review["promotion"]
        lines += ["", f"Recorded champion holdout score: {p['value']} ({'passed' if p['passed'] else 'failed'})."]
    return "\n".join([*lines, "", "## Next step", "", review["next_step"], "",
                      "[Versioned score snapshot](scores.json)", ""])


def save(root, **options):
    review = snapshot(root, **options)
    parent = root / "memory/reports"
    parent.mkdir(parents=True, exist_ok=True)
    name = f"{review['created_at'][:10]}-{experiments.slugify(review['title'])}-{uuid4().hex[:8]}"
    dest = parent / name
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        bundle = Path(tmp) / "review"
        bundle.mkdir()
        (bundle / "scores.json").write_text(json.dumps(review, indent=2, allow_nan=False) + "\n")
        (bundle / "report.md").write_text(markdown(review))
        bundle.rename(dest)
    return dest / "report.md"
