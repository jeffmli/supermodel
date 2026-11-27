"""Base class for project kinds. Every hook raises NotImplementedError until a kind
overrides it; the engine core (scaffold, modeler, experiments, memory) calls only these."""
from __future__ import annotations

import sys
from pathlib import Path


class CrownError(Exception):
    """A kind could not build the champion's artifacts; the message is shown to the modeler."""


class PromoteUnavailable(Exception):
    """Promote cannot score the holdout (no holdout, wrong passphrase, ...); the message says why."""


class Kind:
    name: str = ""
    template_dir: Path
    pinned_sections: tuple[str, ...] = ()
    # Sections owned by other kinds; a config using one is rejected.
    foreign_sections: tuple[str, ...] = ()

    # ------------------------------------------------------------ config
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

    # ------------------------------------------------------------ setup
    def check_options(self, root: Path, opts: dict) -> None:
        """Reject bad configure options (ValueError) before anything is written. Optional."""

    def scaffold(self, root: Path, opts: dict) -> dict:
        """Write supermodel.yaml, eval/spec.md, memory/brief.md, memory/state.md and any
        kind files. Returns {"suggestions": {section: (value, reason)}, ...}."""
        raise NotImplementedError

    # ------------------------------------------------------------ modeler commands
    def freeze(self, root: Path, cfg: dict) -> int:
        """Interactive: build and seal the evaluation, write eval/manifest.json. Exit code."""
        raise NotImplementedError

    def unfreeze(self, root: Path) -> None:
        """Delete this kind's sealed artifacts (the core removes the manifest)."""
        raise NotImplementedError

    def crown(self, root: Path, exp_dir: Path, results: dict, manifest: dict, staging: Path) -> dict:
        """Build the champion's artifacts into staging; return extra champion.json fields.
        A "_note" key, if present, is appended to the decision log and not stored.
        Raises CrownError."""
        raise NotImplementedError

    def model_card(self, champion: dict, exp_dir: Path, cfg: dict) -> str:
        raise NotImplementedError

    def has_holdout(self, manifest: dict) -> bool:
        raise NotImplementedError

    def check_promote(self, root: Path, champion: dict) -> None:
        """Refuse a promote before the passphrase is asked (raise PromoteUnavailable). Optional."""

    def freeze_check(self, root: Path, cfg: dict) -> int:
        """Non-interactive: everything freeze does before asking for 'freeze' and the passphrase
        (build and check the evaluation, print its summary), writing nothing. Exit code."""
        blockers = self.freeze_blockers(root)
        for b in blockers:
            print(f"freeze refused: {b}", file=sys.stderr)
        return 2 if blockers else 0

    def freeze_blockers(self, root: Path) -> list[str]:
        """Why the project is not ready to freeze beyond the config (unfinished files, missing
        cases). Shown by `supermodel check`. Optional."""
        return []

    def promote_score(self, root: Path, champion: dict, manifest: dict, passphrase: str) -> dict:
        """Score the champion on the holdout; return the normalized result
        ({"primary": {"name", "value"}, "secondary": {name: {"value"}}}). Raises PromoteUnavailable."""
        raise NotImplementedError

    # ------------------------------------------------------------ experiments and memory
    def baseline_experiment(self, cfg: dict) -> dict:
        raise NotImplementedError

    def experiment_desc(self, exp_cfg: dict) -> str:
        raise NotImplementedError

    def describe(self, cfg: dict, frozen: str) -> list[str]:
        """State-header lines after the title (frozen: "eval vN frozen DATE" or "eval not frozen yet")."""
        raise NotImplementedError
