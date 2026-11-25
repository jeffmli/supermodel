"""The frozen evaluator. Written with the modeler before freeze, then root-owned.

    evaluate(out_dir, split="dev", cases=None) -> dict

out_dir holds the files the method wrote. cases is the split's folder, eval/cases/<split>/:
cases/inputs/ holds what the method saw, cases/answers/ what only the evaluator sees (one file
per case in each, same name). Check details are persisted to the ledger, champion.json and
memory/decisions.md: describe the failure, never the case data. A filled example:

    import json
    from pathlib import Path
    from statistics import stdev

    from eval import helpers

    def evaluate(out_dir, split="dev", cases=None):
        errs, off_goal = [], 0
        for f in sorted((Path(cases) / "inputs").glob("*.json")):
            goal = json.loads(f.read_text())["goal"]
            actual = json.loads((Path(cases) / "answers" / f.name).read_text())["actual"]
            pred = json.loads((Path(out_dir) / f.name).read_text())
            errs.append(sum(abs(pred[s] - actual[s]) / abs(actual[s]) for s in actual) / len(actual))
            off_goal += abs(sum(pred.values()) - goal) > 1e-6 * goal
        return helpers.result(
            "goal_error", sum(errs) / len(errs), std=stdev(errs), per_unit=errs,
            secondary={"max_error": max(errs)},
            checks=[helpers.check("sums_to_goal", off_goal == 0, f"{off_goal} case(s) off the goal")],
        )
"""
from __future__ import annotations

from pathlib import Path

from eval import helpers  # noqa: F401


def evaluate(out_dir: Path, split: str = "dev", cases: Path | None = None) -> dict:
    # SUPERMODEL_TODO: write the evaluator with the modeler before freeze
    raise NotImplementedError("eval/evaluate.py has not been written yet")
