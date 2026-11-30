"""Logic behind the managed hooks (PreToolUse Bash / Write|Edit|Read, SessionStart, Stop).

Hooks receive Claude Code's hook JSON on stdin. A PreToolUse hook blocks a tool call
by exiting with code 2 and a reason on stderr. The Bash guard is pattern matching and
can be bypassed by an interpreter; the pin file and root ownership are the real
protection. Every function here is a no-op outside a Supermodel project.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import shlex
import sys
from pathlib import Path

from supermodel import paths

WRITE_VERBS = {"cp", "mv", "rm", "chmod", "chown", "chgrp", "touch", "truncate", "ln", "dd", "install", "rsync",
               "tee", "unlink", "mkdir", "rmdir", "shred", "patch"}
INPLACE = re.compile(r"\b(sed|perl|ruby)\s+(-\w*\s+)*-\w*i")
MODELER_ONLY = re.compile(r"\bsupermodel\s+(pin|crown|promote|unfreeze|install)\b")
AGENT_FREEZE = re.compile(r"\bsupermodel\s+freeze\b")
# Setting a SUPERMODEL_* variable is blocked (several relocate the trust anchor: PIN_ROOT, USER_ROOT, HOOKS_DIR,
# MANAGED_SETTINGS, TEST_MODE), except these, which only change what the test suite does. An allowlist, so a
# new anchor variable is blocked by default.
SAFE_ENV = ("UPDATE_SNAPSHOTS",)
ENV_OVERRIDE = re.compile(r"\bSUPERMODEL_(?!(?:" + "|".join(SAFE_ENV) + r")\s*=)[A-Z_]+\s*=")
HOLDOUT = re.compile(r"holdout\.(X|y)\.age|holdout\.tar\.age|cases/holdout|holdout\.\*|holdout\.[\[{?]"
                     r"|champion/+holdout_")
SEGMENT_SPLIT = re.compile(r"\s*(?:;|&&|\|\||\||\n)\s*")
RUNNER_REF = re.compile(r"(^|[\s/])runner/run\.py\b|-m\s+runner\.run\b")
# Commands that only read files: naming runner/run.py in one of these (`cat`, `sed -n`, `git diff`) is
# not a run, so the pin check doesn't apply. An in-place sed is caught by the write checks instead.
READ_ONLY_VERBS = {"cat", "head", "tail", "less", "more", "bat", "grep", "egrep", "rg", "ag", "awk", "sed", "wc",
                   "diff", "ls", "file", "stat", "git", "nl", "sha256sum", "shasum", "md5", "md5sum", "open",
                   "code", "view", "find", "echo", "printf"}


def runs_runner(command: str) -> bool:
    """True when some segment of the command executes the runner, not just names it."""
    for seg in SEGMENT_SPLIT.split(command):
        if not RUNNER_REF.search(seg):
            continue
        words = [w for w in _tokens(seg) if not re.match(r"^\w+=", w)]  # skip FOO=bar prefixes
        verb = os.path.basename(words[0]) if words else ""
        if verb in READ_ONLY_VERBS and not (verb == "sed" and INPLACE.search(seg)):
            continue
        return True
    return False


HOLDOUT_REASON = "the holdout is read only by `supermodel promote`"
KEYS = re.compile(r"\.supermodel[/\\]+keys|supermodel/keys")
KEYS_REASON = "holdout keys are read only by `supermodel promote`; never open or copy them"
GLOB_CHARS = set("*?[{")
SEALED_NAMES = ("holdout", "holdout.tar.age")
# What promote writes into champion/ from the holdout (custom outputs, supervised predictions).
CHAMPION_HOLDOUT_NAMES = ("holdout_outputs", "holdout_predictions.parquet")


class Block(Exception):
    pass


class Ask(Exception):
    """Let the tool call through only if the human approves it in Claude Code's permission prompt."""


def _check_cases_probe(command: str, cwd: Path, root: Path) -> None:
    """Projects with eval/cases (custom kind): until freeze encrypts the holdout cases and deletes the
    plaintext, block any mention of 'holdout', however the path is spelled. Always block any glob
    that could expand to eval/cases/holdout*, following `cd` within the command."""
    if "holdout" in command.lower() and not _is_frozen(root):
        raise Block(HOLDOUT_REASON)
    here = cwd
    for seg in SEGMENT_SPLIT.split(command):
        toks = _tokens(seg)
        if not toks:
            continue
        if toks[0] == "cd":
            if len(toks) > 1:
                here = _resolve(toks[1], here)
            continue
        for t in toks[1:]:
            if not GLOB_CHARS & set(t):
                continue
            try:
                rel = _resolve(t, here).relative_to(root.resolve(strict=False)).parts
            except ValueError:
                continue
            if len(rel) >= 3 and fnmatch.fnmatchcase("eval", rel[0]) and fnmatch.fnmatchcase("cases", rel[1]) and \
                    ("{" in rel[2] or any(fnmatch.fnmatchcase(n, rel[2]) for n in SEALED_NAMES)):
                raise Block(HOLDOUT_REASON)


def _check_champion_probe(command: str, cwd: Path, root: Path) -> None:
    """Block globs that could expand to champion/holdout_* (promote's holdout outputs)."""
    here = cwd
    for seg in SEGMENT_SPLIT.split(command):
        toks = _tokens(seg)
        if not toks:
            continue
        if toks[0] == "cd":
            if len(toks) > 1:
                here = _resolve(toks[1], here)
            continue
        for t in toks[1:]:
            if not GLOB_CHARS & set(t):
                continue
            try:
                rel = _resolve(t, here).relative_to(root.resolve(strict=False)).parts
            except ValueError:
                continue
            if len(rel) >= 2 and fnmatch.fnmatchcase("champion", rel[0]) and \
                    ("{" in rel[1] or any(fnmatch.fnmatchcase(n, rel[1]) for n in CHAMPION_HOLDOUT_NAMES)):
                raise Block(HOLDOUT_REASON)


def is_champion_holdout(p: Path, root: Path) -> bool:
    try:
        rel = p.relative_to(root.resolve(strict=False)).parts
    except ValueError:
        return False
    return len(rel) >= 2 and rel[0] == "champion" and rel[1].startswith("holdout_")


# ------------------------------------------------------------------ path classification
def _resolve(token: str, cwd: Path) -> Path:
    p = Path(os.path.expanduser(token))
    return (p if p.is_absolute() else cwd / p).resolve(strict=False)


def _under(p: Path, base: Path) -> bool:
    try:
        p.relative_to(base.resolve(strict=False))
        return True
    except ValueError:
        return False


def protected_reason(p: Path, root: Path, frozen: bool) -> str | None:
    """Why the agent may not write to path p (None if it may)."""
    if frozen and _under(p, root / "eval"):
        return "eval/ is frozen: do not edit, regenerate or 'fix' it; explain the problem to the modeler instead"
    if _under(p, root / "champion"):
        return "champion/ is written only by `supermodel crown` / `supermodel promote`"
    if _under(p, root / ".claude"):
        return ".claude/ holds settings; guards are not editable by the agent"
    if p == (root / ".supermodel" / "overlay.json").resolve(strict=False):
        return ".supermodel/overlay.json records the kind's template files; only `supermodel configure` writes it"
    if p == (root / "experiments" / "ledger.tsv").resolve(strict=False):
        return "ledger.tsv is written only by runner/ledger.py"
    if _under(p, root / "experiments"):
        if p.suffix == ".py":
            return "experiments/ holds config only; put code in modeling/"
        if p.name in ("results.json", "run.log"):
            return f"{p.name} is written only by runner/run.py"
        if "artifacts" in p.parts:
            return "artifacts are written only by runner/run.py"
    for base in (paths.hooks_dir(root), paths.pin_root(root), paths.user_root()):
        if _under(p, base):
            return "the trust anchor (hooks, pin files, holdout keys) is not editable by the agent"
    if p == paths.managed_settings_path().resolve(strict=False):
        return "managed settings are not editable"
    from supermodel import install
    user_settings = install.claude_commands_dir().parent
    if p.parent == user_settings.resolve(strict=False) and p.name.startswith("settings"):
        # the project's hooks are registered in its own settings; user settings could switch them off
        return "Claude Code's user settings can turn off this project's guards; the modeler edits them"
    return None


def _is_frozen(root: Path) -> bool:
    return (root / "eval" / "manifest.json").exists()


CONFIG_SHELL_REASON = ("the evaluation is frozen and this shell command writes supermodel.yaml, so it may change "
                       "pinned sections (runs stay blocked until unfreeze and freeze). Approve only if you asked for it; "
                       "an Edit shows the exact change instead")


def _is_config(p: Path, root: Path) -> bool:
    return p == (root / "supermodel.yaml").resolve(strict=False)


def _proposed_config(tool: str, tool_input: dict, current: str) -> str | None:
    """The text supermodel.yaml would have after this Write/Edit/MultiEdit (None if unknown)."""
    if tool == "Write":
        content = tool_input.get("content")
        return content if isinstance(content, str) else None
    edits = tool_input.get("edits") if tool == "MultiEdit" else [tool_input]
    text = current
    for e in edits or []:
        old, new = e.get("old_string"), e.get("new_string")
        if not isinstance(old, str) or not isinstance(new, str) or old not in text:
            return None  # the edit tool itself will refuse
        text = text.replace(old, new) if e.get("replace_all") else text.replace(old, new, 1)
    return text


def changed_pinned_sections(before: str, after: str) -> list[str]:
    """Pinned sections (as the pin hashes them) whose parsed value differs between two texts."""
    from supermodel import config as C
    try:
        a = C.section_hashes(C.parse(before))
    except C.ConfigError:
        a = {}
    try:
        b = C.section_hashes(C.parse(after))
    except C.ConfigError:
        return ["(the whole file: the new text is not valid YAML)"]
    return [s for s in dict.fromkeys([*a, *b]) if a.get(s) != b.get(s)]


def check_config_edit(tool: str, tool_input: dict, p: Path, root: Path) -> None:
    """The agent may edit supermodel.yaml (it confirms each change with the modeler in chat).
    Once eval/ is frozen, a change to a pinned section is an override: it breaks the pin and
    blocks runs, so the human must approve it in Claude Code's permission prompt."""
    if not _is_frozen(root):
        return
    if tool == "NotebookEdit":
        raise Ask(CONFIG_SHELL_REASON)
    current = p.read_text() if p.is_file() else ""
    proposed = _proposed_config(tool, tool_input, current)
    if proposed is None:
        return
    changed = changed_pinned_sections(current, proposed)
    if changed:
        raise Ask(f"OVERRIDE of the frozen evaluation: this edit changes pinned section(s) {', '.join(changed)} "
                  "of supermodel.yaml. Runs stay blocked until it is unfrozen ("
                  + ("`supermodel unfreeze --reason \"...\"`, with your approval" if paths.standard(root)
                     else "the modeler runs `sudo supermodel unfreeze --reason \"...\"`")
                  + ") and frozen again with `supermodel freeze`. "
                  "Approve only if you asked for this change.")


# ------------------------------------------------------------------ bash
def check_bash(command: str, cwd: Path) -> None:
    root = paths.find_project_root(cwd)
    # These two hold anywhere, so a shell started outside the project (or in a nested repo,
    # where the project root isn't found) can't relocate the trust anchor or reach the keys.
    if ENV_OVERRIDE.search(command):
        raise Block("setting SUPERMODEL_* variables is not allowed: they relocate the trust anchor")
    if KEYS.search(command) or str(paths.keys_dir()) in os.path.expanduser(command):
        raise Block(KEYS_REASON)
    if root is None:
        return
    frozen = _is_frozen(root)
    standard = paths.standard(root)
    asks = []  # approval prompts wait until every hard block has been checked
    m = MODELER_ONLY.search(command)
    if m and not standard:
        raise Block("pin, crown, promote, unfreeze and install are run by the modeler in their own terminal. "
                    "Tell them the exact command instead.")
    if m:
        asks.append(f"the agent wants to run `supermodel {m.group(1)}`, which changes the frozen evaluation or the "
                    "champion. Approve only if you asked for it.")
    if HOLDOUT.search(command):
        raise Block(HOLDOUT_REASON)
    _check_champion_probe(command, cwd, root)
    if (root / "eval" / "cases").exists():
        _check_cases_probe(command, cwd, root)
    for seg in SEGMENT_SPLIT.split(command):
        if not seg.strip():
            continue
        try:
            _check_segment(seg, cwd, root, frozen)
        except Ask as a:
            asks.append(str(a))
    if AGENT_FREEZE.search(command) and standard and "--check" not in command:
        asks.append("the agent wants to freeze the evaluation design (split, holdout, metric) and pin it"
                    + (", accepting every `# suggested:` value" if "--accept-suggestions" in command else "")
                    + ". Approve only if you confirmed them.")
    elif AGENT_FREEZE.search(command) and "--accept-suggestions" in command:
        asks.append("the agent wants to accept every `# suggested:` value in supermodel.yaml and run the freeze checks. "
                    "Approve only if you confirmed those values.")
    if runs_runner(command):
        from supermodel import integrity
        problems = integrity.verify(root)
        if problems:
            raise Block(f"runs are blocked until the pin matches again ({repin_hint(root)}):\n  "
                        + "\n  ".join(problems[:10]))
    if asks:
        raise Ask(" | ".join(dict.fromkeys(asks)))


def _tokens(seg: str) -> list[str]:
    try:
        return shlex.split(seg, posix=True)
    except ValueError:
        return seg.split()


def _check_segment(seg: str, cwd: Path, root: Path, frozen: bool) -> None:
    """Raise Block for a forbidden write; raise Ask (after every block check) for a frozen config write."""
    ask = []
    _check_segment_writes(seg, cwd, root, frozen, ask)
    if ask:
        raise Ask(CONFIG_SHELL_REASON)


def _check_segment_writes(seg: str, cwd: Path, root: Path, frozen: bool, ask: list) -> None:
    # redirections:  > path, >> path, &> path, 1> path
    for m in re.finditer(r"(?:\d|&)?>>?\|?\s*([^\s;&|<>]+)", seg):
        target = m.group(1).strip("'\"")
        if target.startswith("&") or target == "/dev/null":
            continue
        reason = protected_reason(_resolve(target, cwd), root, frozen)
        if not reason and frozen and _is_config(_resolve(target, cwd), root):
            ask.append(target)
        if reason:
            raise Block(f"blocked write via redirection to {target}: {reason}")
    toks = _tokens(seg)
    while toks and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", toks[0]):
        toks = toks[1:]
    if not toks:
        return
    verb = os.path.basename(toks[0])
    if verb in ("sudo", "doas", "env", "command", "nohup", "xargs", "time"):
        toks = toks[1:]
        verb = os.path.basename(toks[0]) if toks else ""
    args = [t for t in toks[1:] if not t.startswith("-")]
    inplace = bool(INPLACE.search(seg))
    if verb in WRITE_VERBS or inplace or verb == "git" and args[:1] and args[0] in ("checkout", "restore", "rm", "mv", "clean"):
        for a in args:
            reason = protected_reason(_resolve(a, cwd), root, frozen)
            if not reason and frozen and _is_config(_resolve(a, cwd), root):
                ask.append(a)
            if reason:
                raise Block(f"blocked `{verb}` on {a}: {reason}")
    if verb in ("python", "python3") and "-c" in toks:
        code = toks[toks.index("-c") + 1] if toks.index("-c") + 1 < len(toks) else ""
        for m in re.finditer(r"['\"]([^'\"]+)['\"]", code):
            reason = protected_reason(_resolve(m.group(1), cwd), root, frozen)
            if reason and re.search(r"open\(|write|unlink|rmtree|chmod|to_csv|to_parquet|rename", code):
                raise Block(f"blocked inline Python touching {m.group(1)}: {reason}")


# ------------------------------------------------------------------ write / read tools
def check_file_tool(tool: str, tool_input: dict, cwd: Path) -> None:
    fp = tool_input.get("file_path") or tool_input.get("notebook_path") or tool_input.get("path")
    if not fp:
        return
    p = _resolve(fp, cwd)
    root = paths.find_project_root(p.parent if p.parent.exists() else cwd) or paths.find_project_root(cwd)
    if root is None:
        return
    if _under(p, paths.keys_dir()):
        raise Block(KEYS_REASON)
    if tool == "Read" or tool == "Grep" or tool == "Glob":
        if HOLDOUT.search(str(p)) or (p.name.startswith("holdout.") and _under(p, root / "eval")) \
                or is_champion_holdout(p, root):
            raise Block(HOLDOUT_REASON)
        return
    reason = protected_reason(p, root, _is_frozen(root))
    if reason:
        raise Block(reason)
    if _is_config(p, root):
        check_config_edit(tool, tool_input, p, root)


# ------------------------------------------------------------------ session hooks
def repin_hint(root: Path) -> str:
    """Who re-pins, and how: the agent (with the modeler's approval) in standard trust, the modeler with sudo
    in strict."""
    if paths.standard(root):
        return "if the change was intended, `supermodel pin --reason ...` after the modeler approves it"
    return "the modeler runs `sudo supermodel pin --reason ...` in their terminal"


def _champion_line(cj: Path) -> str:
    try:
        c = json.loads(cj.read_text())
    except (OSError, ValueError):
        return "## Champion\n(champion/champion.json is unreadable)"
    cv = c.get("cv_metric") or {}
    sd = cv.get("sd", cv.get("std"))
    bits = [f"{c.get('experiment', '?')}", f"CV {cv.get('name', '')} {cv.get('mean')}".replace("  ", " ")
            + (f" ± {sd}" if sd is not None else ""),
            f"eval v{c.get('eval_version')}", f"crowned {str(c.get('crowned_at') or '?')[:10]}"]
    if c.get("stale"):
        bits.append("STALE (scored on an older eval version)")
    hr = c.get("holdout_result") or {}
    if hr.get("value") is not None:
        bits.append(f"holdout {hr['value']} ({c.get('holdout_reads', 0)} read(s))")
    else:
        bits.append("not promoted")
    return "## Champion\n" + " · ".join(bits) + " (full record: champion/champion.json)"


def session_context(cwd: Path) -> str | None:
    root = paths.find_project_root(cwd)
    if root is None:
        return None
    from supermodel import integrity, memory
    parts = ["# Supermodel session context (injected by the SessionStart hook)"]
    if _is_frozen(root):
        problems = integrity.verify(root)
        if problems:
            parts.append(f"WARNING: pin/manifest mismatch. Runs are blocked until it matches again ({repin_hint(root)}):"
                         "\n- " + "\n- ".join(problems[:15]))
    else:
        how = ("when they say so, run `supermodel freeze` (they approve it in Claude Code)" if paths.standard(root)
               else "then they run `supermodel freeze` in their own terminal")
        parts.append("eval/ is not frozen yet: split, holdout and metric need the modeler's confirmation; " + how + ".")
    if memory.state_is_stale(root):
        parts.append("NOTE: the ledger has rows newer than memory/state.md: last session skipped /wrap-up. "
                     "Refresh state.md from the ledger before planning.")
    for rel in ("memory/brief.md", "memory/state.md"):
        p = root / rel
        if p.exists():
            parts.append(f"## {rel}\n{p.read_text().strip()}")
    rows = memory.ledger_rows(root)
    if rows:
        cols = ["id", "parent", "eval_version", "model", "metric", "metric_sd", "delta_vs_best", "status", "description"]
        lines = ["\t".join(cols)] + ["\t".join(r.get(c, "") for c in cols) for r in rows[-10:]]
        parts.append("## Last 10 ledger rows\n" + "\n".join(lines))
    cj = root / "champion" / "champion.json"
    if cj.exists():
        parts.append(_champion_line(cj))
    memory.ensure_session_log(root)
    return "\n\n".join(parts)


def stop_message(cwd: Path) -> str | None:
    root = paths.find_project_root(cwd)
    if root is None:
        return None
    from supermodel import memory
    if memory.state_is_stale(root):
        return "Supermodel: experiments ran since memory/state.md was updated. Run /wrap-up before ending the session."
    return None


# ------------------------------------------------------------------ entry points
def _read_input() -> dict:
    try:
        return json.loads(sys.stdin.read() or "{}")
    except json.JSONDecodeError:
        return {}


def main_pretooluse() -> int:
    data = _read_input()
    tool = data.get("tool_name", "")
    tin = data.get("tool_input") or {}
    cwd = Path(data.get("cwd") or os.getcwd())
    try:
        if tool == "Bash":
            check_bash(tin.get("command", ""), cwd)
        elif tool in ("Write", "Edit", "MultiEdit", "NotebookEdit", "Read"):
            check_file_tool(tool, tin, cwd)
    except Block as b:
        print(f"Supermodel guard: {b}", file=sys.stderr)
        return 2
    except Ask as a:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "ask",
                                                 "permissionDecisionReason": f"Supermodel guard: {a}"}}))
    return 0


def main_session_start() -> int:
    data = _read_input()
    ctx = session_context(Path(data.get("cwd") or os.getcwd()))
    if ctx:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": ctx}}))
    return 0


def main_stop() -> int:
    data = _read_input()
    msg = stop_message(Path(data.get("cwd") or os.getcwd()))
    if msg:
        print(json.dumps({"systemMessage": msg}))
    return 0
