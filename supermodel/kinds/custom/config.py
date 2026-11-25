"""Validation of the custom kind's `evaluation` section."""
from __future__ import annotations

from supermodel.config import _check, _known_keys, _section


def validate_sections(cfg: dict, complete: bool) -> None:
    ev = _section(cfg, "evaluation", complete)
    if ev is None:
        return
    _known_keys(ev, "evaluation", {"primary", "direction", "secondary"})
    if complete:
        for f in ("primary", "direction"):
            _check(f in ev, f"evaluation.{f}", "required")
    if "primary" in ev:
        _check(isinstance(ev["primary"], str) and ev["primary"].strip() != "", "evaluation.primary",
               "must be a non-empty string")
    if "direction" in ev:
        _check(ev["direction"] in ("higher", "lower"), "evaluation.direction", "must be 'higher' or 'lower'")
    if "secondary" in ev:
        _check(isinstance(ev["secondary"], list) and all(isinstance(s, str) for s in ev["secondary"]),
               "evaluation.secondary", "must be a list of strings")
