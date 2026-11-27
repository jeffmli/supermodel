from __future__ import annotations

from pathlib import Path

from supermodel.kinds.base import Kind


def _k():
    # Hook bodies live in kind.py; import it only when a hook runs.
    from supermodel.kinds.custom import kind
    return kind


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

    def check_options(self, root: Path, opts: dict) -> None:
        _k().check_options(root, opts)

    def scaffold(self, root: Path, opts: dict) -> dict:
        return _k().scaffold(root, opts)

    def freeze(self, root: Path, cfg: dict) -> int:
        return _k().freeze(root, cfg)

    def freeze_check(self, root: Path, cfg: dict) -> int:
        return _k().freeze_check(root, cfg)

    def unfreeze(self, root: Path) -> None:
        _k().unfreeze(root)

    def crown(self, root: Path, exp_dir: Path, results: dict, manifest: dict, staging: Path) -> dict:
        return _k().crown(root, exp_dir, results, manifest, staging)

    def model_card(self, champion: dict, exp_dir: Path, cfg: dict) -> str:
        return _k().model_card(champion, exp_dir, cfg)

    def has_holdout(self, manifest: dict) -> bool:
        return _k().has_holdout(manifest)

    def check_promote(self, root: Path, champion: dict) -> None:
        _k().check_promote(root, champion)

    def freeze_blockers(self, root: Path) -> list[str]:
        return _k().freeze_blockers(root)

    def promote_score(self, root: Path, champion: dict, manifest: dict, passphrase: str) -> dict:
        return _k().promote_score(root, champion, manifest, passphrase)

    def baseline_experiment(self, cfg: dict) -> dict:
        return _k().baseline_experiment(cfg)

    def experiment_desc(self, exp_cfg: dict) -> str:
        return _k().experiment_desc(exp_cfg)

    def describe(self, cfg: dict, frozen: str) -> list[str]:
        return _k().describe(cfg, frozen)
