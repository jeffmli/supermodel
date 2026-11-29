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
    strict: the pin, guards and managed settings are root-owned (sudo), modeler-only commands need a
      real terminal and the holdout takes a passphrase. Projects without a `trust:` key are strict.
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
    return user_root() / "pins" if standard(root) else Path("/usr/local/share/supermodel")


def hooks_dir() -> Path:
    """The root-owned hook scripts of a strict install (standard projects run the package's own hooks)."""
    return Path(os.environ.get("SUPERMODEL_HOOKS_DIR", "/usr/local/share/supermodel/hooks"))


def managed_settings_path() -> Path:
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
    p = Path(start or os.getcwd()).resolve()
    for candidate in [p, *p.parents]:
        if (candidate / "supermodel.yaml").is_file():
            return candidate
    return None


def require_project_root(start=None) -> Path:
    root = find_project_root(start)
    if root is None:
        raise SystemExit("No Supermodel project found (no supermodel.yaml here or in any parent).")
    return root
