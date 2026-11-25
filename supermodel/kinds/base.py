"""Base class for project kinds. Later tasks add hook methods here; each raises
NotImplementedError until a kind overrides it."""
from __future__ import annotations

from pathlib import Path


class Kind:
    name: str = ""
    template_dir: Path
    pinned_sections: tuple[str, ...] = ()
    # Sections owned by other kinds; a config using one is rejected.
    foreign_sections: tuple[str, ...] = ()

    def validate(self, cfg: dict, complete: bool) -> None:
        raise NotImplementedError

    def primary_name(self, cfg: dict) -> str:
        raise NotImplementedError

    def direction(self, cfg: dict) -> str:
        raise NotImplementedError

    def reject_foreign_sections(self, cfg: dict) -> None:
        from supermodel.config import _check
        for sec in self.foreign_sections:
            _check(sec not in cfg, sec, f"not used by kind '{self.name}'")
