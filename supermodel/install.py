"""`sudo supermodel install`: write the managed settings and the root-owned hook scripts.

Managed settings take precedence over project and user settings. `allowManagedHooksOnly`
stops project-level hooks from replacing the guards. Deny rules are path-specific, so
each --project adds absolute (//path) patterns for that project.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from pathlib import Path

from supermodel import paths

HOOKS = ("session_start.py", "guard_bash.py", "guard_write.py", "session_end.py")


def claude_commands_dir() -> Path:
    """Claude Code's user-level slash-command folder (honours CLAUDE_CONFIG_DIR)."""
    base = os.environ.get("CLAUDE_CONFIG_DIR")
    return (Path(base) if base else Path.home() / ".claude") / "commands"


def install_user_commands() -> list[Path]:
    """Copy the packaged user-level commands (/init-project) into Claude Code when missing.
    Never overwrites a command the user already has. Returns the files written."""
    dest_dir = claude_commands_dir()
    written = []
    for src in sorted(paths.USER_COMMANDS_DIR.glob("*.md")):
        dest = dest_dir / src.name
        if dest.exists():
            continue
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        except OSError:
            continue
        written.append(dest)
    return written


def deny_rules(project: Path | None) -> list[str]:
    rules = ["Bash(sudo:*)"]
    bases = [""]
    if project is not None:
        bases.append("/" + str(Path(project).resolve()) + "/")  # Claude Code: //abs/path
    for b in bases:
        rules += [f"Edit({b}.claude/**)", f"Write({b}.claude/**)",
                  f"Edit({b}eval/**)", f"Write({b}eval/**)",
                  f"Edit({b}champion/**)", f"Write({b}champion/**)",
                  f"Edit({b}experiments/ledger.tsv)", f"Write({b}experiments/ledger.tsv)",
                  f"Read({b}eval/splits/holdout.*)", f"Read({b}eval/cases/holdout/**)",
                  f"Read({b}eval/cases/holdout.tar.age)", f"Read({b}champion/holdout_*)",
                  f"Read({b}champion/holdout_*/**)"]
    return list(dict.fromkeys(rules))


def managed_settings(hooks_dir: Path, project: Path | None, existing: dict | None = None) -> dict:
    s = dict(existing or {})
    s["allowManagedHooksOnly"] = True
    perms = dict(s.get("permissions") or {})
    perms["deny"] = list(dict.fromkeys((perms.get("deny") or []) + deny_rules(project)))
    s["permissions"] = perms

    def cmd(name):
        return {"type": "command", "command": str(hooks_dir / name)}
    s["hooks"] = {
        "SessionStart": [{"hooks": [cmd("session_start.py")]}],
        "PreToolUse": [
            {"matcher": "Bash", "hooks": [cmd("guard_bash.py")]},
            {"matcher": "Write|Edit|MultiEdit|NotebookEdit|Read", "hooks": [cmd("guard_write.py")]},
        ],
        "Stop": [{"hooks": [cmd("session_end.py")]}],
    }
    return s


def is_installed(project: Path | None = None) -> bool:
    """Hooks, managed settings and (for a project) its deny rules are all in place."""
    hd = paths.hooks_dir()
    msp = paths.managed_settings_path()
    if not all((hd / name).is_file() for name in HOOKS) or not msp.is_file():
        return False
    try:
        deny = set((json.loads(msp.read_text()).get("permissions") or {}).get("deny") or [])
    except (OSError, ValueError):
        return False
    return set(deny_rules(project)) <= deny


def project_hook_settings(root: Path) -> dict:
    """Claude Code hooks for a standard-trust project, in its own .claude/settings.json: the same guards
    as a strict install, run with the project's Python (no root-owned copies, no managed settings)."""
    from supermodel import venv
    py = venv.python(root) if venv.python(root).exists() else Path(sys.executable)

    def cmd(name):
        return {"type": "command", "command": f'"{py}" "{paths.HOOK_SOURCE_DIR / name}"'}
    return {
        "SessionStart": [{"hooks": [cmd("session_start.py")]}],
        "PreToolUse": [
            {"matcher": "Bash", "hooks": [cmd("guard_bash.py")]},
            {"matcher": "Write|Edit|MultiEdit|NotebookEdit|Read", "hooks": [cmd("guard_write.py")]},
        ],
        "Stop": [{"hooks": [cmd("session_end.py")]}],
    }


def install_project_hooks(root: Path) -> Path:
    """Write the guard hooks into the project's .claude/settings.json (keeps everything else in it)."""
    p = Path(root) / ".claude" / "settings.json"
    p.parent.mkdir(exist_ok=True)
    try:
        s = json.loads(p.read_text()) if p.exists() else {}
    except ValueError:
        s = {}
    s["hooks"] = project_hook_settings(Path(root))
    perms = dict(s.get("permissions") or {})
    perms["deny"] = list(dict.fromkeys((perms.get("deny") or []) + deny_rules(None)))
    s["permissions"] = perms
    p.write_text(json.dumps(s, indent=2) + "\n")
    return p


def install(project: Path | None = None) -> int:
    if not (paths.test_mode() or paths.is_root()):
        print("`supermodel install` writes root-owned files; run it with sudo.", file=sys.stderr)
        return 2
    hd = paths.hooks_dir()
    hd.mkdir(parents=True, exist_ok=True)
    lib = hd / "lib" / "supermodel"
    if lib.exists():
        for p in [lib, *lib.rglob("*")]:
            p.chmod(p.stat().st_mode | stat.S_IWUSR)
        shutil.rmtree(lib)
    shutil.copytree(paths.PACKAGE_DIR, lib, ignore=shutil.ignore_patterns("__pycache__", "tests", "template", "*.pyc"))
    for name in HOOKS:
        src = (paths.HOOK_SOURCE_DIR / name).read_text()
        body = src.split("\n", 1)[1]
        dest = hd / name
        if dest.exists():
            dest.chmod(0o755)
        dest.write_text(f"#!{sys.executable}\n{body}")
        dest.chmod(0o555)
    for p in [hd / "lib", *(hd / "lib").rglob("*")]:
        p.chmod((p.stat().st_mode | stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH) & ~(stat.S_IWGRP | stat.S_IWOTH))
    msp = paths.managed_settings_path()
    msp.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(msp.read_text()) if msp.exists() else None
    if msp.exists():
        msp.chmod(0o644)
    msp.write_text(json.dumps(managed_settings(hd, project, existing), indent=2))
    msp.chmod(0o444)
    if paths.is_root():
        os.system(f"chown -R root '{hd}' '{msp}'")
    print(f"Installed hooks in {hd} and managed settings at {msp}")
    if project:
        print(f"Added deny rules for {Path(project).resolve()}")
    return 0
