"""A revenue-breakdown toy for the custom kind: split a quarterly goal across segments.

Cases are JSON files split into inputs/ (goal and history) and answers/ (the realised split);
methods see only inputs/ and write one JSON per case into outputs/; the evaluator scores the
mean absolute percentage error against the next-quarter linear-trend split. Everything is
deterministic and independent of the experiment seed.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SEGMENTS = {"a": (100.0, 8.0), "b": (80.0, 3.0), "c": (60.0, -2.0)}  # (start, slope per quarter)


def _trend_next(values: list[float]) -> float:
    n = len(values)
    xs = list(range(n))
    mx, my = sum(xs) / n, sum(values) / n
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, values)) / sum((x - mx) ** 2 for x in xs)
    return my + slope * (n - mx)


def make_cases(dest: Path, n: int, seed: int) -> None:
    """Write a split folder: inputs/case_###.json {"goal", "history": {segment: [8 values]}} (what
    methods see) and answers/case_###.json {"actual": {segment: float}} (what only the evaluator sees)."""
    dest = Path(dest)
    (dest / "inputs").mkdir(parents=True, exist_ok=True)
    (dest / "answers").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    for i in range(n):
        scale = rng.uniform(0.8, 1.5)
        history = {}
        for seg, (start, slope) in SEGMENTS.items():
            s = slope * rng.uniform(0.8, 1.2)
            history[seg] = [round(scale * (start + s * q + rng.gauss(0, 0.5)), 4) for q in range(8)]
        nxt = {seg: _trend_next(v) for seg, v in history.items()}
        goal = round(sum(nxt.values()) * rng.uniform(1.02, 1.08), 4)
        total = sum(nxt.values())
        actual = {seg: v / total * goal for seg, v in nxt.items()}
        (dest / "inputs" / f"case_{i:03d}.json").write_text(json.dumps({"goal": goal, "history": history}))
        (dest / "answers" / f"case_{i:03d}.json").write_text(json.dumps({"actual": actual}))


REVENUE_METHODS = '''"""Test methods for the revenue-breakdown toy. Deterministic, independent of the seed."""
import json
from pathlib import Path

from modeling.base import Method
from modeling.registry import register_method


def _cases(inputs):
    for f in sorted(Path(inputs).glob("case_*.json")):
        yield f.stem, json.loads(f.read_text())


def _proportional(case):
    last = {s: v[-1] for s, v in case["history"].items()}
    tot = sum(last.values())
    return {s: x / tot * case["goal"] for s, x in last.items()}


def _trend(case):
    raw = {}
    for s, v in case["history"].items():
        n = len(v)
        mx, my = (n - 1) / 2, sum(v) / n
        slope = sum((x - mx) * (y - my) for x, y in enumerate(v)) / sum((x - mx) ** 2 for x in range(n))
        raw[s] = my + slope * (n - mx)
    tot = sum(raw.values())
    return {s: x / tot * case["goal"] for s, x in raw.items()}


def _write(out_dir, name, values):
    (Path(out_dir) / (name + ".json")).write_text(json.dumps(values))


@register_method("proportional")
class Proportional(Method):
    def run(self, inputs, out_dir, params, seed):
        for name, case in _cases(inputs):
            _write(out_dir, name, _proportional(case))


@register_method("trend")
class Trend(Method):
    def run(self, inputs, out_dir, params, seed):
        for name, case in _cases(inputs):
            _write(out_dir, name, _trend(case))


@register_method("broken_sum")
class BrokenSum(Method):
    def run(self, inputs, out_dir, params, seed):
        for name, case in _cases(inputs):
            _write(out_dir, name, {s: v * 1.1 for s, v in _proportional(case).items()})


@register_method("crashing")
class Crashing(Method):
    def run(self, inputs, out_dir, params, seed):
        raise RuntimeError("boom")


@register_method("silent")
class Silent(Method):
    def run(self, inputs, out_dir, params, seed):
        return None


@register_method("sleeper")
class Sleeper(Method):
    def run(self, inputs, out_dir, params, seed):
        import time
        _write(out_dir, "partial", {})
        time.sleep(30)
'''

REVENUE_EVALUATOR = '''"""Frozen evaluator for the revenue-breakdown toy."""
from __future__ import annotations

import json
from pathlib import Path

from eval import helpers


def evaluate(out_dir, split="dev", cases=None):
    errs, sums_ok, non_neg = [], True, True
    for f in sorted((Path(cases) / "inputs").glob("case_*.json")):
        case = json.loads(f.read_text())
        actual = json.loads((Path(cases) / "answers" / f.name).read_text())["actual"]
        pred = json.loads((Path(out_dir) / f.name).read_text())
        errs.append(sum(abs(pred[s] - actual[s]) / abs(actual[s]) for s in actual) / len(actual))
        sums_ok = sums_ok and abs(sum(pred.values()) - case["goal"]) <= 1e-6 * case["goal"]
        non_neg = non_neg and all(v >= 0 for v in pred.values())
    return helpers.result(
        "goal_error", sum(errs) / len(errs), std=None, per_unit=errs,
        checks=[helpers.check("sums_to_goal", sums_ok), helpers.check("non_negative", non_neg)],
    )
'''
