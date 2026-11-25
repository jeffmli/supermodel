from __future__ import annotations

from pathlib import Path

from supermodel.kinds.base import Kind


class SupervisedKind(Kind):
    name = "supervised"
    template_dir = Path(__file__).parent / "template"
    pinned_sections = ("task", "split", "holdout", "metric")
    foreign_sections = ("evaluation",)

    def validate(self, cfg: dict, complete: bool) -> None:
        from supermodel.config import _check
        from supermodel.kinds.supervised.config import validate_sections
        self.reject_foreign_sections(cfg)
        _check(cfg.get("data") is not None, "data", "section is required")
        validate_sections(cfg, complete)

    def primary_name(self, cfg: dict) -> str:
        return cfg["metric"]["primary"]

    def direction(self, cfg: dict) -> str:
        return cfg["metric"]["direction"]
