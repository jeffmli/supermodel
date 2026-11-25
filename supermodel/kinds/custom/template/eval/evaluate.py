"""The frozen evaluator. Written with the modeler before freeze, then root-owned.

    evaluate(out_dir, split="dev", cases=None) -> dict

out_dir holds the files the method wrote; cases is the cases directory (dev or holdout).
A filled example:

    from eval import helpers

    def evaluate(out_dir, split="dev", cases=None):
        errs = [abs(predicted(out_dir, c) - target(c)) for c in load_cases(cases)]
        total = sum_of_segments(out_dir)
        return helpers.result(
            "goal_error", sum(errs) / len(errs), std=stdev(errs), per_unit=errs,
            secondary={"max_error": max(errs)},
            checks=[helpers.check("sums_to_goal", abs(total - goal) < 1e-6, f"total={total}")],
        )
"""
from __future__ import annotations

from pathlib import Path

from eval import helpers  # noqa: F401


def evaluate(out_dir: Path, split: str = "dev", cases: Path | None = None) -> dict:
    # SUPERMODEL_TODO: write the evaluator with the modeler before freeze
    raise NotImplementedError("eval/evaluate.py has not been written yet")
