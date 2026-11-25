"""Helpers for writing eval/evaluate.py."""
from __future__ import annotations


def check(name: str, passed: bool, detail: str = "") -> dict:
    """A named pass/fail check. A failed check turns the run into a crash row."""
    return {"name": name, "passed": bool(passed), "detail": detail}


def result(primary: str, value: float, std: float | None = None, per_unit: list[float] | None = None,
           secondary: dict[str, float] | None = None, checks: list[dict] = ()) -> dict:
    """The raw shape evaluate() returns. The runner adds eval_version, split and direction."""
    return {
        "primary": {"name": primary, "value": value, "std": std, "per_unit": per_unit},
        "secondary": {k: {"value": v, "std": None} for k, v in (secondary or {}).items()},
        "checks": list(checks),
    }
