"""Project setup in two steps: `init_blank` (core template, `kind: unset`) and
`configure` (the kind's overlay and config, repeatable until freeze). `init_project`
runs both for the one-step shortcut."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import uuid
from pathlib import Path

import yaml

from supermodel import paths
from supermodel.util import log_decision, today

LEDGER_HEADER = ("id\tparent\tcommit\teval_version\tmodel\tmetric\tmetric_sd\tdelta_vs_best\t"
                 "delta_vs_champion\tstatus\truntime_s\tdescription\ttracking_url\n")


_SKIP_NAMES = {"__pycache__", ".DS_Store"}


def _copy_tree(src: Path, root: Path) -> dict[str, str]:
    written: dict[str, str] = {}
    for item in sorted(src.rglob("*")):
        if _SKIP_NAMES & set(item.parts):
            continue
        rel = item.relative_to(src)
        dest = root / rel
        if rel == Path("AGENTS.md") and (dest.exists() or dest.is_symlink()):
            continue  # Preserve instructions already owned by this project.
        if item.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dest)
            written[rel.as_posix()] = hashlib.sha256(dest.read_bytes()).hexdigest()
    return written


def copy_core(root: Path) -> None:
    """Copy the kind-neutral core template into root."""
    Path(root).mkdir(parents=True, exist_ok=True)
    _copy_tree(paths.TEMPLATE_DIR, Path(root))


def apply_overlay(root: Path, kind: str) -> dict[str, str]:
    """Copy the kind's overlay over root; returns {relpath: sha256} of every file written."""
    from supermodel import kinds
    return _copy_tree(kinds.get(kind).template_dir, Path(root))


def copy_template(root: Path, kind: str) -> None:
    copy_core(root)
    apply_overlay(root, kind)


class AlreadyInitialized(RuntimeError):
    pass


class ConfigureRefused(RuntimeError):
    pass


class InitRefused(ValueError):
    pass


CONTAINER_DIRS = ("Desktop", "Documents", "Downloads", "Developer", "Projects", "projects", "code", "src", "repos",
                  "git", "dev", "work")


def check_init_location(root: Path) -> None:
    """Refuse to turn a folder that holds other work (home, Desktop, a folder of repos) into a project.
    The project's guards cover every folder under it, so a stray project there would govern unrelated repos."""
    root = Path(root).resolve()
    home = Path.home().resolve()
    hint = "Create the project in its own folder instead: `supermodel init my-project`."
    if root == Path(root.anchor) or root == home or home.is_relative_to(root):
        raise InitRefused(f"{root} is your home folder or above it, not a project folder. {hint}")
    if root.parent == home and root.name in CONTAINER_DIRS:
        raise InitRefused(f"{root} is a folder for many things, not a project folder. {hint}")
    try:
        repos = sorted(c.name for c in root.iterdir() if c.is_dir() and (c / ".git").exists())
    except OSError:
        repos = []
    if repos:
        shown = ", ".join(repos[:5]) + (", ..." if len(repos) > 5 else "")
        raise InitRefused(f"{root} contains other git repositories ({shown}), so it looks like a folder of projects. "
                          + hint)


def _dump_section(name: str, value: dict, reason: str | None) -> str:
    body = yaml.safe_dump({name: value}, sort_keys=False, default_flow_style=None).rstrip().splitlines()
    if reason:
        body[0] += f"  # suggested: confirm before freeze — {reason}"
    return "\n".join(body) + "\n"


OVERLAY_RECORD = ".supermodel/overlay.json"
BLANK_BRIEF = """# Project brief

Not written yet. Describe what you want to build (a sentence, a doc, a data path) and Claude will run /setup.

## Open questions
- (none yet)
"""


def _blank_state() -> str:
    return f"""# State (updated {today()})
Kind: not set — describe what you want to build and Claude will run /setup
Best: none yet
Champion: none

## Active hypotheses
- (none)

## Open questions
- What should this project build? Describe it and Claude will run /setup.

## Next
- Describe what you want to build; Claude runs /setup to configure the project's kind
"""


def _git_commit_all(root: Path, message: str) -> None:
    if (root / ".git").exists():
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        subprocess.run(["git", "commit", "-q", "-m", message], cwd=root, check=False)


def init_blank(root: Path, *, project_id: str | None = None, git_init: bool = True,
               brief: str | None = None, trust: str = "strict") -> dict:
    """Step 1 of setup: a blank project with the core template and `kind: unset`."""
    root = Path(root).resolve()
    if (root / "supermodel.yaml").exists():
        raise AlreadyInitialized("This folder already has a Supermodel project. Use /brief to update the brief.")
    check_init_location(root)
    pid = project_id or f"{root.name.lower().replace(' ', '-')[:30]}-{uuid.uuid4().hex[:8]}"
    copy_core(root)
    (root / "data").mkdir(exist_ok=True)  # gitignored: raw data or a pointer to it
    (root / "supermodel.yaml").write_text(
        "# Supermodel project config. The kind is set by /setup (`supermodel configure`).\n"
        + _dump_section("project", {"id": pid}, None) + "kind: unset\n"
        + "# standard: freeze/crown/promote run by the agent after your approval, no sudo or passphrase.\n"
        + "# strict: root-owned pin and guards, those commands only in your terminal, holdout passphrase.\n"
        + f"trust: {trust}\n"
        + _dump_section("keep_rule", {"k": 1.0, "min_sd": 0.0001}, None)
        + _dump_section("run", {"timeout_s": 3600}, None))
    mem = root / "memory"
    (mem / "sessions").mkdir(parents=True, exist_ok=True)
    (mem / "brief.md").write_text(brief if brief is not None else BLANK_BRIEF)
    (mem / "state.md").write_text(_blank_state())
    (mem / "decisions.md").write_text("# Decisions\n")
    log_decision(root, "Project initialized", "Blank project; kind not set until /setup.")
    for sub in ("plans", "notes"):  # kept in git while empty
        (root / "docs" / sub).mkdir(parents=True, exist_ok=True)
        (root / "docs" / sub / ".gitkeep").touch()
    (root / "experiments").mkdir(exist_ok=True)
    (root / "experiments" / "ledger.tsv").write_text(LEDGER_HEADER)
    if git_init and not (root / ".git").exists():
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    _git_commit_all(root, "init: supermodel scaffold")
    return {"project_id": pid}


def _set_kind(root: Path, name: str) -> None:
    p = root / "supermodel.yaml"
    text = p.read_text()
    if re.search(r"^kind:.*$", text, flags=re.M):
        text = re.sub(r"^kind:.*$", f"kind: {name}", text, count=1, flags=re.M)
    else:
        text = text.rstrip("\n") + f"\nkind: {name}\n"
    p.write_text(text)


def _read_overlay_record(root: Path) -> dict | None:
    p = root / OVERLAY_RECORD
    return json.loads(p.read_text()) if p.exists() else None


def _edited_overlay_files(root: Path, record: dict) -> list[str]:
    out = []
    for rel, digest in sorted(record.get("files", {}).items()):
        p = root / rel
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            out.append(rel)
    return out


def _remove_overlay(root: Path, record: dict) -> None:
    """Delete the previous overlay's files, restoring any core file it had replaced."""
    for rel in sorted(record.get("files", {})):
        p = root / rel
        if p.is_symlink() or p.is_file():
            p.unlink()
        core = paths.TEMPLATE_DIR / rel
        if core.is_file():
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(core, p)
            continue
        d = p.parent
        while d != root and d.is_dir() and not any(x for x in d.iterdir() if x.name not in _SKIP_NAMES):
            shutil.rmtree(d)
            d = d.parent


def configure(root: Path, kind: str, *, brief: str | None = None, answers: dict | None = None,
              force: bool = False, **opts) -> dict:
    """Step 2 of setup: apply the kind's overlay and write its config (repeatable until freeze)."""
    from supermodel import config as C
    from supermodel import kinds
    root = Path(root).resolve()
    if (root / "eval" / "manifest.json").exists():
        cmd = "supermodel unfreeze" if paths.standard(root) else "sudo supermodel unfreeze"
        raise ConfigureRefused("eval/ is frozen; `configure` runs only before freeze. "
                               f"Run `{cmd} --reason ...` first.")
    k = kinds.get(kind)
    k.check_options(root, opts)
    current = C.kind_name(C.parse(C.read_text(root)))
    record = _read_overlay_record(root)
    applied_kind = record["kind"] if record else (None if current == "unset" else current)
    if applied_kind != kind:
        if applied_kind is not None and not force:
            problems = []
            if record is None:
                problems.append(f"there is no {OVERLAY_RECORD} to check the {applied_kind} files against")
            else:
                edited = _edited_overlay_files(root, record)
                if edited:
                    problems.append("these files were edited since setup copied them: " + ", ".join(edited))
            from supermodel.memory import ledger_rows
            if ledger_rows(root):
                problems.append("the ledger already has rows")
            if problems:
                raise ConfigureRefused(f"switching kind from {applied_kind} to {kind} would delete the "
                                       f"{applied_kind} files: " + "; ".join(problems) + ". Pass --force to switch anyway.")
        if record is not None:
            _remove_overlay(root, record)
        written = apply_overlay(root, kind)
        rec = root / OVERLAY_RECORD
        rec.parent.mkdir(parents=True, exist_ok=True)
        rec.write_text(json.dumps({"kind": kind, "files": written}, indent=2, sort_keys=True) + "\n")
    _set_kind(root, kind)
    before = C.parse(C.read_text(root))
    result = k.scaffold(root, {**opts, "brief": brief, "answers": answers or {},
                               "reconfigure": applied_kind == kind})
    _keep_project_keys(root, before)
    summary = result.get("summary", "")
    if applied_kind is not None and applied_kind != kind:
        summary = f"Switched from {applied_kind}. " + summary
    log_decision(root, f"Configured kind {kind}", summary)
    _git_commit_all(root, f"configure: {kind}")
    return result


_CUSTOM_OPTS = ("primary", "direction")
_SUPERVISED_OPTS = ("source", "task_type", "target", "id_cols", "entity_col", "time_col", "query_col", "series_col")


KEPT_KEYS = ("trust", "dependencies", "notes")


def _keep_project_keys(root: Path, before: dict) -> None:
    """A kind's scaffold rewrites supermodel.yaml; keep the project-level keys it doesn't own."""
    path = Path(root) / "supermodel.yaml"
    after = yaml.safe_load(path.read_text()) or {}
    extra = {k: before[k] for k in KEPT_KEYS if k in before and k not in after}
    if extra:
        path.write_text(path.read_text().rstrip("\n") + "\n" + yaml.safe_dump(extra, sort_keys=False))


def init_project(root: Path, *, kind: str | None = None, project_id: str | None = None, brief: str | None = None,
                 answers: dict | None = None, git_init: bool = True, trust: str = "strict", **opts) -> dict:
    """One-step shortcut: init_blank, then configure when a kind or kind options are given."""
    from supermodel import kinds
    root = Path(root).resolve()
    if (root / "supermodel.yaml").exists():
        raise AlreadyInitialized("This folder already has a Supermodel project. Use /brief to update the brief.")
    check_init_location(root)
    opts = {k: v for k, v in opts.items() if v is not None}
    if kind is None:  # infer from the flags; --data alone means supervised, as before kinds existed
        if any(k in opts for k in _CUSTOM_OPTS) and not any(k in opts for k in _SUPERVISED_OPTS[1:]):
            kind = "custom"
        elif any(k in opts for k in _SUPERVISED_OPTS):
            kind = "supervised"
    if kind is not None:
        kinds.get(kind).check_options(root, opts)  # fail before writing anything
    out = init_blank(root, project_id=project_id, git_init=git_init, brief=None if kind else brief, trust=trust)
    if kind is None:
        return out
    return {**out, **configure(root, kind, brief=brief, answers=answers, **opts)}


INSTALL_STEPS = """Next steps for the modeler (in your own terminal):
  1. Finish anything marked SUPERMODEL_TODO under eval/ (if any); `supermodel check` lists what is left.
  2. Run `supermodel freeze`. It shows each value marked '# suggested:' for you to accept or edit,
     freezes, then asks for sudo once to install the guards (if needed) and pin.
"""

INSTALL_STEPS_STANDARD = """Next steps for the modeler:
  1. Finish anything marked SUPERMODEL_TODO under eval/ (if any); `supermodel check` lists what is left.
  2. Confirm or change each value marked '# suggested:', then say "freeze" (or run `supermodel freeze`).
     It freezes and pins; no sudo or passphrase.
"""


ENGINE_DIRS = ("eval/", "runner/")


def package_dirty() -> list[str]:
    """Uncommitted changes to the template files in the installed supermodel's own checkout (if it is one).
    Projects are never refreshed from those: half-finished engine work must not reach a live project."""
    src = paths.PACKAGE_DIR.parent
    if paths.test_mode() or not (src / ".git").exists():  # the test suite runs from a working checkout
        return []
    r = subprocess.run(["git", "status", "--porcelain", "-uall", "--", "supermodel/template", "supermodel/kinds"],
                       cwd=src, capture_output=True, text=True)
    return [line[3:] for line in r.stdout.splitlines()] if r.returncode == 0 else []


def _engine_files(root: Path):
    """(rel, project file, package template file, recorded digest) for every engine file in the record."""
    from supermodel import kinds
    record = _read_overlay_record(root)
    if not record:
        return None, []
    src_dir = kinds.get(record["kind"]).template_dir
    out = []
    for rel, digest in sorted(record.get("files", {}).items()):
        if rel.startswith(ENGINE_DIRS):
            out.append((rel, root / rel, src_dir / rel, digest))
    return record, out


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stale_edited_engine_files(root: Path) -> list[str]:
    """Engine files this project edited whose template changed since: the project's copy may no longer
    match the rest of the engine (a reader and writer of the fold format out of sync). Blocks freeze."""
    root = Path(root)
    _, files = _engine_files(root)
    return [rel for rel, dest, src, digest in files
            if dest.is_file() and src.is_file() and _sha(dest) != digest and _sha(src) != digest
            and _sha(dest) != _sha(src)]


def engine_diff(root: Path, rel: str) -> str:
    """Unified diff from the project's copy to the installed template."""
    import difflib
    _, files = _engine_files(Path(root))
    for r, dest, src, _ in files:
        if r == rel:
            return "".join(difflib.unified_diff(dest.read_text().splitlines(True), src.read_text().splitlines(True),
                                                f"project/{rel}", f"supermodel/{rel}"))
    raise ValueError(f"{rel} is not an engine file of this project")


def mark_merged(root: Path, rel: str) -> None:
    """Record that the project's edited copy now includes the installed template's changes."""
    record, files = _engine_files(Path(root))
    for r, dest, src, _ in files:
        if r == rel:
            record["files"][rel] = _sha(src)
            (Path(root) / OVERLAY_RECORD).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            return
    raise ValueError(f"{rel} is not an engine file of this project")


def refresh_engine_files(root: Path) -> list[str]:
    """Before freeze, bring eval/ and runner/ files the project never edited up to the installed
    supermodel version (new split modes, fixes). Edited files are left alone (and block freeze while
    their template has changed: see stale_edited_engine_files). Returns what changed."""
    root = Path(root)
    if (root / "eval" / "manifest.json").exists() or package_dirty() or stale_edited_engine_files(root):
        return []  # frozen, a half-finished package checkout, or edited files out of date: change nothing
    record, files = _engine_files(root)
    changed = []
    for rel, dest, src, digest in files:
        if not (dest.is_file() and src.is_file()) or _sha(dest) != digest:
            continue  # missing, or edited in this project: theirs wins
        new_digest = _sha(src)
        if new_digest == digest:
            continue
        dest.write_bytes(src.read_bytes())
        record["files"][rel] = new_digest
        changed.append(rel)
    if changed:
        (root / OVERLAY_RECORD).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return changed
