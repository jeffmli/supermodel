"""Versioned development backtests, independent of the promotion ledger."""
import hashlib
import importlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml

from supermodel import config, experiments, integrity, kinds
from supermodel.project_imports import project_on_path
from supermodel.util import git_head


def run(root, args):
    archive = root / "experiments/backtests"
    history = [json.loads(p.read_text()) for p in sorted(archive.glob("*/methodology.json"))]
    if args.history:
        for item in history:
            print(item["run"], item["strategy"], item.get("status", "completed"), item["reason"])
        return
    cfg = config.load(root, complete=False)
    if config.kind_name(cfg) == "unset":
        raise ValueError("Describe the project or data first so setup can infer a runnable evaluation.")
    kinds.for_config(cfg)
    from supermodel import deps
    missing_deps = deps.refusal(cfg)
    if missing_deps:
        raise ValueError(missing_deps)
    name = config.kind_name(cfg)
    engine = importlib.import_module(f"supermodel.kinds.{name}.backtest")
    previous = next((item for item in reversed(history) if item["kind"] == name
                     and item.get("status", "completed") == "completed"
                     and (not args.strategy or item["strategy"] == args.strategy)), None)
    if args.strategy and not previous:
        raise ValueError(f"Unknown {name} backtest strategy {args.strategy}; see --history.")
    method = previous["method"] if previous else engine.defaults(cfg)
    edits = yaml.safe_load(args.set) if args.set else {}
    if not isinstance(edits, dict) or set(edits) - set(method):
        raise ValueError(f"Methodology settings must be a mapping using: {', '.join(method)}")
    for key, value in edits.items():
        if isinstance(method[key], dict) and not isinstance(value, dict):
            raise ValueError(f"{key} must be a mapping of evaluation settings.")
        method[key] = {**method[key], **value} if isinstance(method[key], dict) and isinstance(value, dict) else value
    project_on_path(root)
    engine.prepare(method, cfg)
    # Fingerprint evaluator code only; case directories can contain private inputs.
    evaluator = {p.name: integrity.sha256_file(p) for p in sorted((root / "eval").glob("*.py"))}
    if args.strategy and previous.get("evaluator_files", evaluator) != evaluator:
        raise ValueError("Evaluator code changed since that strategy. Restore its recorded revision to replay it.")
    strategy = hashlib.sha256(config.canonical([name, method, evaluator]).encode()).hexdigest()[:16]
    ids = experiments.existing_ids(root)
    eid = args.experiment or (f"E{ids[-1]:03d}" if ids else None)
    experiment = experiments.find(root, eid) if eid else experiments.create(
        root, "Establish the configured baseline on development data",
        expected_effect="Measure the baseline score for subsequent comparisons.")
    eid = experiment.name.split("-")[0]
    model = yaml.safe_load((experiment / "config.yaml").read_text())
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:6]
    reason = "Request overrides" if edits else "Reused recorded strategy"
    if not previous and not edits:
        reason = "Inferred from project configuration"
    record = dict(schema_version=1, run=run_id, strategy=strategy, kind=name, method=method,
                  previous_strategy=previous["strategy"] if previous else None,
                  evaluator_files=evaluator, project_commit=git_head(root), reason=args.reason or reason,
                  experiment=eid, hypothesis=model.get("hypothesis"), dataset=cfg.get("data") or {},
                  modeling_files={p.relative_to(root).as_posix(): integrity.sha256_file(p)
                                  for p in sorted((root / "modeling").rglob("*.py"))})
    archive.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=archive) as tmp:
        scratch = Path(tmp)
        bundle = scratch / "record"
        bundle.mkdir()
        try:
            score, selection = engine.evaluate(root, scratch, cfg, method, model)
        except Exception as exc:
            record["status"] = "failed"
            record["error_type"] = type(exc).__name__
            (bundle / "methodology.json").write_text(json.dumps(record, indent=2) + "\n")
            bundle.rename(archive / run_id)
            raise
        record["status"] = "completed"
        result = dict(schema_version=1, run=run_id, strategy=strategy, experiment=eid,
                      commit=git_head(root), model_config=model, selection=selection, scores=score)
        for filename, data in (("methodology.json", record), ("results.json", result)):
            (bundle / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        primary = score["primary"]
        tv = ((score.get("train") or {}).get(primary["name"]) or {}).get("value")
        train_line = "" if tv is None else (f"train {primary['name']}: {tv:.6g} (train - validation gap "
                                            f"{score.get('overfit_gap', 0):+.6g}; larger means more overfitting)\n\n")
        (bundle / "report.md").write_text(
            f"# Development backtest {run_id}\n\n{primary['name']}: {primary['value']:.6g}\n\n{train_line}"
            f"Strategy `{strategy}`: {record['reason']}.\n\n"
            f"## Evaluation method\n\n```json\n{json.dumps(method, indent=2)}\n```\n\n"
            "[Methodology](methodology.json) · [Scores and selection](results.json)\n")
        bundle.rename(archive / run_id)
    print(f"{primary['name']}: {primary['value']:.6g}" + ("" if tv is None else f" (train {tv:.6g}, gap "
          f"{score.get('overfit_gap', 0):+.6g})") + f" · strategy {strategy}\n{archive / run_id / 'report.md'}")
    links = experiment / "backtests"
    links.mkdir(exist_ok=True)
    (links / f"{run_id}.md").write_text(
        f"[Backtest report](../../backtests/{run_id}/report.md) · "
        f"[Methodology and dataset](../../backtests/{run_id}/methodology.json)\n")
    from supermodel import review
    bundle_rel = (archive / run_id).relative_to(root).as_posix()
    print("\n" + review.for_experiment(root, experiment, extra=[
        (f"{bundle_rel}/report.md", None, "backtest report"),
        (f"{bundle_rel}/methodology.json", None, "evaluation method and dataset"),
        (f"{bundle_rel}/results.json", None, "scores and fold selection")]), end="")
