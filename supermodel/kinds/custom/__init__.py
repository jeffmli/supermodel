from __future__ import annotations

from pathlib import Path

from supermodel.kinds.base import Kind


class CustomKind(Kind):
    name = "custom"
    template_dir = Path(__file__).parent / "template"
    pinned_sections = ("evaluation",)
    foreign_sections = ("task", "split", "holdout", "metric")

    def validate(self, cfg: dict, complete: bool) -> None:
        from supermodel.kinds.custom.config import validate_sections
        self.reject_foreign_sections(cfg)
        validate_sections(cfg, complete)

    def primary_name(self, cfg: dict) -> str:
        return cfg["evaluation"]["primary"]

    def direction(self, cfg: dict) -> str:
        return cfg["evaluation"]["direction"]
