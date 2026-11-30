"""Locations of the trust anchor and project discovery.

Production defaults are root-owned system paths. The SUPERMODEL_* environment
overrides exist so the test suite can place the trust anchor in a temporary
directory; the Bash guard blocks agent commands that set them.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PACKAGE_DIR / "template"
KINDS_DIR = PACKAGE_DIR / "kinds"
HOOK_SOURCE_DIR = PACKAGE_DIR / "hooks"
USER_COMMANDS_DIR = PACKAGE_DIR / "user_commands"


TRUST_MODES = ("standard", "strict")


def trust(root: str | os.PathLike | None = None) -> str:
    """The project's trust mode (`trust:` in supermodel.yaml).

    standard: no sudo, no terminal, no passphrase. The agent runs freeze / crown / promote / unfreeze
      after the modeler approves each in Claude Code's permission prompt; the pin and the holdout key
      live in ~/.supermodel. Catches mistakes and leakage; not proof against an agent set on cheating.
    strict: the pin, the guard hooks and the project's .claude/settings.json are root-owned (sudo),
      modeler-only commands need a real terminal and the holdout takes a passphrase. Projects without
      a `trust:` key are strict. Nothing is installed machine-wide.
    """
    r = Path(root) if root is not None else find_project_root()
    if r is None or not (r / "supermodel.yaml").is_file():
        return "strict"
    import yaml
    try:
        cfg = yaml.safe_load((r / "supermodel.yaml").read_text()) or {}
    except yaml.YAMLError:
        return "strict"
    mode = cfg.get("trust") if isinstance(cfg, dict) else None
    return mode if mode in TRUST_MODES else "strict"


def standard(root: str | os.PathLike | None = None) -> bool:
    return trust(root) == "standard"


def user_root() -> Path:
    """Where standard-trust projects keep their pins and holdout keys (outside every repo)."""
    return Path(os.environ.get("SUPERMODEL_USER_ROOT", str(Path.home() / ".supermodel")))


def keys_dir() -> Path:
    return user_root() / "keys"


def pin_root(root: str | os.PathLike | None = None) -> Path:
    if os.environ.get("SUPERMODEL_PIN_ROOT"):
        return Path(os.environ["SUPERMODEL_PIN_ROOT"])
    return user_root() / "pins" if standard(root) else STRICT_ROOT


STRICT_ROOT = Path("/usr/local/share/supermodel")
# Where installs before 2026-11-29 put one shared copy of the hooks (with a machine-wide policy).
LEGACY_HOOKS_DIR = STRICT_ROOT / "hooks"


def _project_id(root: Path) -> str | None:
    import yaml
    try:
        cfg = yaml.safe_load((Path(root) / "supermodel.yaml").read_text()) or {}
    except (OSError, yaml.YAMLError):
        return None
    pid = (cfg.get("project") or {}).get("id") if isinstance(cfg, dict) else None
    return pid if isinstance(pid, str) and pid and "/" not in pid and pid not in (".", "..") else None


def hooks_dir(root: str | os.PathLike | None = None) -> Path:
    """The root-owned hook scripts of one strict project: next to its pin, used by that project only
    (registered in its own .claude/settings.json). Standard projects run the package's own hooks.
    Nothing a strict install writes reaches another project or Claude Code session."""
    if os.environ.get("SUPERMODEL_HOOKS_DIR"):
        return Path(os.environ["SUPERMODEL_HOOKS_DIR"])
    r = Path(root) if root is not None else find_project_root()
    pid = _project_id(r) if r is not None else None
    return (STRICT_ROOT / pid / "hooks") if pid else LEGACY_HOOKS_DIR


def managed_settings_path() -> Path:
    """Claude Code's machine-wide policy file. Supermodel never writes it any more; older versions did,
    and `supermodel remove-machine-policy` takes their entries out."""
    env = os.environ.get("SUPERMODEL_MANAGED_SETTINGS")
    if env:
        return Path(env)
    if sys.platform == "darwin":
        return Path("/Library/Application Support/ClaudeCode/managed-settings.json")
    return Path("/etc/claude-code/managed-settings.json")


def test_mode() -> bool:
    """Test mode skips sudo/chown (CI substitutes a temporary pin root)."""
    return os.environ.get("SUPERMODEL_TEST_MODE") == "1"


def is_root() -> bool:
    return hasattr(os, "geteuid") and os.geteuid() == 0


def find_project_root(start: str | os.PathLike | None = None) -> Path | None:
    """The nearest folder with a supermodel.yaml, never looking past a git repo's top level.

    A project is always its own repo (init runs `git init`), so a supermodel.yaml above another
    repo's root belongs to a different project: an unrelated repo under it (say ~/Desktop/app with
    a stray ~/Desktop/supermodel.yaml) is not part of that project and gets none of its guards."""
    p = Path(start or os.getcwd()).resolve()
    for candidate in [p, *p.parents]:
        if (candidate / "supermodel.yaml").is_file():
            return candidate
        if (candidate / ".git").exists():
            return None
    return None


def require_project_root(start=None) -> Path:
    root = find_project_root(start)
    if root is None:
        raise SystemExit("No Supermodel project found (no supermodel.yaml here or in any parent).")
    return root
