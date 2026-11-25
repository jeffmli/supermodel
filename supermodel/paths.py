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


def pin_root() -> Path:
    return Path(os.environ.get("SUPERMODEL_PIN_ROOT", "/usr/local/share/supermodel"))


def hooks_dir() -> Path:
    return Path(os.environ.get("SUPERMODEL_HOOKS_DIR", str(pin_root() / "hooks")))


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
