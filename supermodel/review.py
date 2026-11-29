"""Where the code lives: a Markdown file tree with clickable links, printed after a run,
a backtest or an EDA render so the modeler can open the exact files behind a result.

Paths are absolute so the links work from the terminal, the IDE and Claude's replies.
Nothing here imports project code; registered components are found by reading source."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

_DECORATOR = re.compile(r"^\s*@register_(\w+)\s*(?:\(\s*(?:name\s*=\s*)?([\"'])([^\"']+)\2)?")
_DEF = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+(\w+)")
_UTILS_IMPORT = re.compile(r"^\s*(?:from\s+utils(?:\.([\w.]+))?\s+import\s+([\w, ]+)|import\s+utils\.([\w.]+))", re.M)

EXPERIMENT_FILES = (("hypothesis.md", "hypothesis and expected effect"),
                    ("config.yaml", "model configuration: which components and parameters"),
                    ("protocol.yaml", "dataset and evaluation design at creation"),
                    ("notes.md", "what happened and why"),
                    ("results.json", "runner scores"),
                    ("run.log", "runner and training output"))


def _link(root: Path, rel: str, line: int | None = None) -> str:
    path = (root / rel).resolve()
    label = Path(rel).name + (f":{line}" if line else "")
    return f"[{label}]({path}{f'#L{line}' if line else ''})"


def _git(root: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def registered_components(root: Path) -> dict[tuple[str, str], tuple[str, int]]:
    """(kind, name) -> (path relative to root, line of the decorator) for modeling/."""
    out: dict = {}
    for path in sorted((Path(root) / "modeling").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if "/tests/" in f"/{rel}" or path.name == "registry.py":
            continue
        try:
            lines = path.read_text().splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for i, text in enumerate(lines):
            m = _DECORATOR.match(text)
            if not m:
                continue
            name = m.group(3)
            if name is None:  # bare @register_step: the function or class name is the name
                name = next((d.group(1) for d in map(_DEF.match, lines[i + 1:i + 6]) if d), None)
            if name:
                out.setdefault((m.group(1), name), (rel, i + 1))
    return out


def _named(value, kind: str) -> list[tuple[str, str]]:
    if isinstance(value, str):
        return [(kind, value)]
    if isinstance(value, dict) and isinstance(value.get("name"), str):
        return [(kind, value["name"])]
    return []


def components_used(exp_cfg: dict) -> list[tuple[str, str]]:
    """(kind, name) pairs an experiment config selects, in pipeline order."""
    used: list = []
    for step in exp_cfg.get("steps") or []:
        used += _named(step, "step")
    used += _named(exp_cfg.get("estimator"), "estimator")
    if "estimator" in exp_cfg:
        used += _named(exp_cfg.get("model_class") or "tabular", "model_class")
    used += _named(exp_cfg.get("method"), "method")
    return list(dict.fromkeys(used))


def _changed(root: Path, commit: str | None, exp_name: str) -> tuple[set[str], set[str]]:
    """Code files changed in this run's commit, and code files with uncommitted edits."""
    committed: set[str] = set()
    if commit and _git(root, "log", "-1", "--format=%s", commit).startswith(exp_name):
        committed = set(_git(root, "show", "--name-only", "--format=", commit).split())
    dirty = {line[3:].strip('"') for line in _git(root, "status", "--porcelain", "-uall", "--", "modeling", "utils")
             .splitlines()}
    return committed, dirty


def _tree(root: Path, entries: list[tuple[str, int | None, str]]) -> list[str]:
    """Markdown nested list grouped by folder; each file is a link."""
    folders: dict[str, list] = {}
    for rel, line, note in entries:
        folders.setdefault(str(Path(rel).parent.as_posix()) + "/", []).append((rel, line, note))
    out = []
    for folder, files in folders.items():
        out.append(f"- `{folder}`")
        for rel, line, note in files:
            out.append(f"  - {_link(root, rel, line)}" + (f" — {note}" if note else ""))
    return out


def code_entries(root: Path, exp_cfg: dict, committed: set[str] = frozenset(),
                 dirty: set[str] = frozenset()) -> list[tuple[str, int | None, str]]:
    registry = registered_components(root)
    entries, seen = [], set()
    for kind, name in components_used(exp_cfg):
        hit = registry.get((kind, name))
        if not hit:
            continue
        rel, line = hit
        tags = [f"{kind.replace('_', ' ')} `{name}`"]
        tags += ["changed in this run"] if rel in committed else []
        tags += ["uncommitted edits"] if rel in dirty else []
        entries.append((rel, line, ", ".join(tags)))
        seen.add(rel)
    for rel in sorted((committed | dirty) - seen):
        if rel.startswith(("modeling/", "utils/")) and rel.endswith(".py") and (root / rel).exists():
            entries.append((rel, None, "changed in this run" if rel in committed else "uncommitted edits"))
    return entries


def for_experiment(root: Path, exp_dir: Path, *, commit: str | None = None,
                   extra: list[tuple[str, int | None, str]] = ()) -> str:
    root = Path(root).resolve()
    exp_dir = Path(exp_dir).resolve()
    exp_cfg = yaml.safe_load((exp_dir / "config.yaml").read_text()) or {}
    rel_dir = exp_dir.relative_to(root).as_posix()
    entries = [(f"{rel_dir}/{f}", None, note) for f, note in EXPERIMENT_FILES if (exp_dir / f).exists()]
    entries += list(extra)
    committed, dirty = _changed(root, commit, exp_dir.name)
    code = code_entries(root, exp_cfg, committed, dirty)
    lines = [f"## Review {exp_dir.name.split('-')[0]}: where the code lives", "",
             f"Project: `{root}`", "", "Record and results:", *_tree(root, entries)]
    lines += ["", "Code the run executed (line numbers point at each component):", *_tree(root, code)] if code else \
        ["", "No registered component in modeling/ matched this config; check config.yaml."]
    return "\n".join(lines) + "\n"


def for_notebook(root: Path, notebook: Path, html: Path | None = None) -> str:
    root = Path(root).resolve()
    nb = Path(notebook).resolve()
    entries = [(nb.relative_to(root).as_posix(), None, "notebook source: every cell's code")]
    if html and Path(html).exists():
        entries.append((Path(html).resolve().relative_to(root).as_posix(), None, "rendered output (open in a browser)"))
    helpers = []
    for m in _UTILS_IMPORT.finditer(nb.read_text()):
        mod = m.group(1) or m.group(3)
        names = [mod] if mod else [n.strip() for n in (m.group(2) or "").split(",")]
        for name in names:
            for cand in (f"utils/{name.replace('.', '/')}.py", f"utils/{name.replace('.', '/')}/__init__.py"):
                if (root / cand).exists() and cand not in helpers:
                    helpers.append(cand)
    lines = [f"## Review {nb.stem}: where the code lives", "", f"Project: `{root}`", "", *_tree(root, entries)]
    if helpers:
        lines += ["", "Helpers the notebook imports:", *_tree(root, [(h, None, "") for h in helpers])]
    return "\n".join(lines) + "\n"
