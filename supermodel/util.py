"""Small shared helpers: git, decision log, terminal checks."""
from __future__ import annotations

import datetime as dt
import subprocess
import sys
from pathlib import Path


def now_iso() -> str:
    return dt.datetime.now().replace(microsecond=0).isoformat()


def today() -> str:
    return dt.date.today().isoformat()


def git(root: Path, *args, check: bool = True) -> str:
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def git_head(root: Path) -> str | None:
    try:
        return git(root, "rev-parse", "--short=7", "HEAD").strip()
    except RuntimeError:
        return None


def worktree_changes(root: Path) -> set[str]:
    """`git status --porcelain -uall` lines (status and path): snapshot before agent code runs,
    compare after, and anything new is a file that code wrote into the project."""
    if not (Path(root) / ".git").exists():
        return set()
    return set(git(root, "status", "--porcelain=v1", "-uall").splitlines())


def stray_changes(root: Path, before: set[str]) -> list[str]:
    """Paths created or changed in the project since `before` (from worktree_changes)."""
    return sorted(line[3:] for line in worktree_changes(root) - before)


def git_commit_paths(root: Path, message: str, paths: list[str]) -> None:
    existing = [p for p in paths if (Path(root) / p).exists()]
    if not existing or not (Path(root) / ".git").exists():
        return
    git(root, "add", "-A", "--", *existing)
    if git(root, "diff", "--cached", "--name-only", "--", *existing).strip():
        git(root, "commit", "-q", "-m", message, "--", *existing)


def log_decision(root: Path, title: str, body: str = "") -> None:
    p = Path(root) / "memory" / "decisions.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text("# Decisions\n")
    entry = f"\n## {today()} — {title}\n"
    if body:
        entry += body.rstrip() + "\n"
    with p.open("a") as f:
        f.write(entry)


def require_terminal(command: str) -> None:
    """Strict projects: modeler-run commands need a real terminal (Claude's Bash tool is not one).
    Standard projects skip this call: the modeler approves the agent's call in Claude Code instead."""
    if not sys.stdin.isatty():
        print(f"supermodel {command} must be run by the modeler in their own terminal "
              "(stdin is not a terminal).", file=sys.stderr)
        raise SystemExit(2)
