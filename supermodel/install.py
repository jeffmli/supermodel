"""`sudo supermodel install --project PATH`: the root-owned guards of one strict project.

Nothing here is machine-wide. A strict install writes the hook scripts into a root-owned folder next to
that project's pin (/usr/local/share/supermodel/<project-id>/hooks) and registers them in the project's
own .claude/settings.json, which it makes root-owned and read-only. Other projects and other Claude Code
sessions never see them.

Versions before 2026-11-29 wrote a machine-wide Claude Code policy (managed-settings.json) with
`allowManagedHooksOnly`, which switched off every other project's hooks on the machine.
`remove_machine_policy` (`sudo supermodel remove-machine-policy`, also run by every install) takes
Supermodel's entries out of it and deletes the file when nothing else is left.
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
HOOK_EVENTS = ("SessionStart", "PreToolUse", "Stop")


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


def deny_rules() -> list[str]:
    """Permission deny rules for a project's own .claude/settings.json. Relative patterns there are
    scoped to that project."""
    return ["Bash(sudo:*)",
            "Edit(.claude/**)", "Write(.claude/**)",
            "Edit(eval/**)", "Write(eval/**)",
            "Edit(champion/**)", "Write(champion/**)",
            "Edit(experiments/ledger.tsv)", "Write(experiments/ledger.tsv)",
            "Read(eval/splits/holdout.*)", "Read(eval/cases/holdout/**)",
            "Read(eval/cases/holdout.tar.age)", "Read(champion/holdout_*)",
            "Read(champion/holdout_*/**)"]


def _hook_block(cmd) -> dict:
    return {
        "SessionStart": [{"hooks": [cmd("session_start.py")]}],
        "PreToolUse": [
            {"matcher": "Bash", "hooks": [cmd("guard_bash.py")]},
            {"matcher": "Write|Edit|MultiEdit|NotebookEdit|Read", "hooks": [cmd("guard_write.py")]},
        ],
        "Stop": [{"hooks": [cmd("session_end.py")]}],
    }


def project_hook_settings(root: Path) -> dict:
    """Claude Code hooks for a standard-trust project, in its own .claude/settings.json: the package's
    own guard scripts, run with the project's Python (no root-owned copies)."""
    from supermodel import venv
    py = venv.python(root) if venv.python(root).exists() else Path(sys.executable)
    return _hook_block(lambda name: {"type": "command", "command": f'"{py}" "{paths.HOOK_SOURCE_DIR / name}"'})


def strict_hook_settings(hooks_dir: Path) -> dict:
    """Claude Code hooks for a strict project: its root-owned copies, which run their own Python."""
    return _hook_block(lambda name: {"type": "command", "command": f'"{hooks_dir / name}"'})


def _settings_path(root: Path) -> Path:
    return Path(root) / ".claude" / "settings.json"


def _write_project_settings(root: Path, hooks: dict) -> Path:
    """Put the guard hooks and deny rules into the project's .claude/settings.json, keeping everything
    else in it."""
    p = _settings_path(root)
    p.parent.mkdir(exist_ok=True)
    try:
        s = json.loads(p.read_text()) if p.exists() else {}
    except ValueError:
        s = {}
    s["hooks"] = hooks
    perms = dict(s.get("permissions") or {})
    perms["deny"] = list(dict.fromkeys((perms.get("deny") or []) + deny_rules()))
    s["permissions"] = perms
    if p.exists():
        p.chmod(p.stat().st_mode | stat.S_IWUSR)
    p.write_text(json.dumps(s, indent=2) + "\n")
    return p


def install_project_hooks(root: Path) -> Path:
    """Standard trust: the guard hooks in the project's .claude/settings.json, agent-protected by the
    guards themselves (no root ownership)."""
    return _write_project_settings(Path(root), project_hook_settings(Path(root)))


def is_installed(project: Path) -> bool:
    """The project's root-owned hooks exist and its .claude/settings.json runs them."""
    hd = paths.hooks_dir(project)
    if not all((hd / name).is_file() for name in HOOKS):
        return False
    try:
        s = json.loads(_settings_path(project).read_text())
    except (OSError, ValueError):
        return False
    return s.get("hooks") == strict_hook_settings(hd) and set(deny_rules()) <= set(
        (s.get("permissions") or {}).get("deny") or [])


def stale_strict_hooks(project: Path | None) -> Path | None:
    """A strict project's root-owned hook copy when it differs from the package installed now (the guards
    would enforce an older version's rules). None for standard projects, which run the package's own hooks."""
    if project is None or paths.standard(project):
        return None
    lib = paths.hooks_dir(project) / "lib" / "supermodel"
    if not lib.is_dir():
        return None
    for rel in ("guards.py", "integrity.py", "paths.py", "install.py"):
        a, b = lib / rel, paths.PACKAGE_DIR / rel
        try:
            if a.read_bytes() != b.read_bytes():
                return paths.hooks_dir(project)
        except OSError:
            return paths.hooks_dir(project)
    return None


# ---------------------------------------------------------------- the machine-wide policy of older versions
def _is_supermodel_hook(h: dict) -> bool:
    cmd = str((h or {}).get("command", ""))
    return "supermodel/hooks/" in cmd and any(name in cmd for name in HOOKS)


def _is_supermodel_deny(rule: str) -> bool:
    if rule in deny_rules():
        return True
    for r in deny_rules()[1:]:  # older installs' per-project absolute copies: Edit(//abs/project/eval/**)
        verb, pattern = r.split("(", 1)
        if rule.startswith(verb + "(//") and rule.endswith("/" + pattern):
            return True
    return False


def machine_policy_entries(settings: dict) -> bool:
    """Does this managed-settings content hold anything an older Supermodel install wrote?"""
    hooks = settings.get("hooks") or {}
    return any(_is_supermodel_hook(h) for ev in hooks.values() if isinstance(ev, list)
               for m in ev if isinstance(m, dict) for h in (m.get("hooks") or []))


def legacy_machine_policy() -> Path | None:
    """The machine-wide policy file when an older Supermodel install left entries in it."""
    p = paths.managed_settings_path()
    try:
        return p if p.is_file() and machine_policy_entries(json.loads(p.read_text())) else None
    except (OSError, ValueError):
        return None


def strip_machine_policy(settings: dict) -> dict:
    """The managed settings without Supermodel's hooks, deny rules and allowManagedHooksOnly (the latter
    only when no other managed hooks are left, since it would switch off every project's hooks)."""
    s = json.loads(json.dumps(settings))
    hooks = s.get("hooks") or {}
    for ev in list(hooks):
        kept = []
        for m in hooks[ev] if isinstance(hooks[ev], list) else []:
            if not isinstance(m, dict):
                kept.append(m)
                continue
            hs = [h for h in (m.get("hooks") or []) if not _is_supermodel_hook(h)]
            if hs:
                kept.append({**m, "hooks": hs})
        if kept:
            hooks[ev] = kept
        else:
            hooks.pop(ev)
    if "hooks" in s:
        if hooks:
            s["hooks"] = hooks
        else:
            s.pop("hooks")
    perms = s.get("permissions")
    if isinstance(perms, dict) and isinstance(perms.get("deny"), list):
        perms["deny"] = [r for r in perms["deny"] if not _is_supermodel_deny(r)]
        if not perms["deny"]:
            perms.pop("deny")
        if not perms:
            s.pop("permissions")
    if not s.get("hooks"):
        s.pop("allowManagedHooksOnly", None)
    return s


def remove_machine_policy(verbose: bool = True) -> int:
    """Take an older install's entries out of the machine-wide policy; delete the file if nothing else is
    in it, and the old shared hooks folder with it."""
    p = legacy_machine_policy()
    if p is None:
        if verbose:
            print("No machine-wide Supermodel policy found; nothing to remove.")
        return 0
    if not (paths.test_mode() or paths.is_root()):
        print(f"{p} is root-owned; run `sudo supermodel remove-machine-policy`.", file=sys.stderr)
        return 2
    rest = strip_machine_policy(json.loads(p.read_text()))
    p.chmod(0o644)
    if rest:
        p.write_text(json.dumps(rest, indent=2) + "\n")
        print(f"Removed Supermodel's entries from {p}; kept the rest of the policy.")
    else:
        p.unlink()
        print(f"Removed the machine-wide policy {p} (it held only Supermodel's entries).")
    legacy = paths.LEGACY_HOOKS_DIR
    if not os.environ.get("SUPERMODEL_HOOKS_DIR") and legacy.is_dir() and paths.is_root():
        shutil.rmtree(legacy, ignore_errors=True)
        print(f"Removed the old shared hooks folder {legacy}.")
    print("Strict projects keep their guards in their own .claude/settings.json: run "
          "`sudo supermodel install --project PATH` once in each one installed before this change.")
    return 0


# ---------------------------------------------------------------- strict install
def install(project: Path | None) -> int:
    if project is None:
        print("`supermodel install` sets up one strict project: pass --project PATH. "
              "Supermodel installs nothing machine-wide.", file=sys.stderr)
        return 2
    if not (paths.test_mode() or paths.is_root()):
        print("`supermodel install` writes root-owned files; run it with sudo.", file=sys.stderr)
        return 2
    project = Path(project).resolve()
    if not (project / "supermodel.yaml").is_file():
        print(f"{project} is not a Supermodel project (no supermodel.yaml).", file=sys.stderr)
        return 2
    if legacy_machine_policy() is not None:
        remove_machine_policy(verbose=False)
    hd = paths.hooks_dir(project)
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
    sp = _write_project_settings(project, strict_hook_settings(hd))
    sp.chmod(0o444)
    if paths.is_root():
        os.system(f"chown -R root '{hd}' '{sp}'")
    print(f"Installed {project.name}'s guard hooks in {hd} and registered them in {sp} (root-owned). "
          "Nothing outside this project was changed.")
    return 0
