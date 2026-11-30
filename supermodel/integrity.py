"""Manifest and pin hashing/verification: the trust anchor's checks.

The pin file (root-owned, 0444, outside the repo) holds sha256 hashes of:
  * every file in eval/ (including manifest.json)
  * the canonicalized task/split/holdout/metric/keep_rule/promote sections of supermodel.yaml
  * every file under runner/ except the agent-editable ones (train.py, predict.py,
    CLAUDE.md): run.py and ledger.py always, the kind's kind.py and data.py, and any
    other file, so a runner/kind/ package or a runner/ledger.*.so that would shadow a
    pinned module on import is a mismatch
  * champion/champion.json
  * a strict project's root-owned guard hook scripts (standard projects: none)
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

from supermodel import config as C
from supermodel import paths

PINNED_RUNNER = ("runner/run.py", "runner/ledger.py")
# Hashed when the file exists, or when the pin already lists it (so deleting a pinned
# file is a mismatch, while a pin from before the file existed still verifies).
OPTIONAL_PINNED = ("runner/kind.py", "runner/data.py")
# The only runner/ files the agent may change without a re-pin. Every other file under
# runner/ is hashed: a same-named package or compiled extension would otherwise shadow
# a pinned module on import while the pinned file itself stays untouched.
RUNNER_AGENT_EDITABLE = ("runner/train.py", "runner/predict.py", "runner/CLAUDE.md")
# Pins made before the whole of runner/ was hashed never listed runner/__init__.py. An
# empty one runs no code, so it is skipped while empty and unpinned (legacy pins verify);
# any content in it is a mismatch.
RUNNER_INIT = "runner/__init__.py"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
IGNORED_PARTS = {"__pycache__", ".DS_Store"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def project_id(root: Path) -> str:
    cfg = C.parse(C.read_text(root))
    pid = (cfg.get("project") or {}).get("id")
    if not pid:
        raise C.ConfigError("project.id: missing (written by `supermodel init`)")
    return pid


def pin_path(root: Path) -> Path:
    return paths.pin_root(root) / project_id(root) / "pin.json"


def eval_files(root: Path) -> list[Path]:
    ev = root / "eval"
    if not ev.exists():
        return []
    return sorted(p for p in ev.rglob("*") if p.is_file() and not (set(p.relative_to(root).parts) & IGNORED_PARTS))


def hook_files(root: Path) -> list[Path]:
    """A strict project's root-owned guard hooks. Standard projects run the package's own hooks,
    which aren't part of their pin. A strict project installed before hooks moved next to its pin
    still verifies against the old shared copy until `sudo supermodel install` moves them."""
    if paths.standard(root):
        return []
    d = paths.hooks_dir(root)
    if not d.exists() and not os.environ.get("SUPERMODEL_HOOKS_DIR") and paths.LEGACY_HOOKS_DIR.exists():
        d = paths.LEGACY_HOOKS_DIR
    return sorted(d.glob("*.py")) if d.exists() else []


def runner_entries(root: Path) -> dict[str, str]:
    """Hash every entry under runner/ that the pin covers (all but the agent-editable files).

    Symlinks (to files or directories, at any depth) are never followed: each is recorded
    as "symlink:<target>", so a runner/kind -> elsewhere/ package is a mismatch like any
    new file. Any other non-regular entry (fifo, socket, device) is recorded as "special".
    """
    root = Path(root)
    rd = root / "runner"
    out: dict[str, str] = {}
    if rd.is_symlink():
        return {"runner": "symlink:" + os.readlink(rd)}
    if not rd.is_dir():
        return out
    for dirpath, dirnames, filenames in os.walk(rd, followlinks=False):
        here = Path(dirpath)
        keep = []
        for d in dirnames:
            p = here / d
            if d in IGNORED_PARTS:
                continue
            if p.is_symlink():
                out[p.relative_to(root).as_posix()] = "symlink:" + os.readlink(p)
            else:
                keep.append(d)
        dirnames[:] = keep
        for name in filenames:
            p = here / name
            rel = p.relative_to(root).as_posix()
            if name in IGNORED_PARTS or rel in RUNNER_AGENT_EDITABLE:
                continue
            if p.is_symlink():
                out[rel] = "symlink:" + os.readlink(p)
            elif stat.S_ISREG(p.lstat().st_mode):
                out[rel] = sha256_file(p)
            else:
                out[rel] = "special"
    return out


def compute_hashes(root: Path, pinned: dict | None = None) -> dict:
    """Current hashes. `pinned` (the pin's hashes, from verify) decides which optional
    runner files are included even when absent; without it, only those that exist."""
    root = Path(root)
    pinned_files = (pinned or {}).get("files", {})
    h: dict = {"files": {}, "config_sections": {}, "hooks": {}}
    for p in eval_files(root):
        h["files"][str(p.relative_to(root))] = sha256_file(p)
    for rel, digest in sorted(runner_entries(root).items()):
        if rel == RUNNER_INIT and rel not in pinned_files and digest == EMPTY_SHA256:
            continue
        h["files"][rel] = digest
    for rel in PINNED_RUNNER:
        if rel not in h["files"]:
            h["files"][rel] = "absent"
    for rel in OPTIONAL_PINNED:
        if rel not in h["files"] and rel in pinned_files:
            h["files"][rel] = "absent"
    champ = root / "champion" / "champion.json"
    h["files"]["champion/champion.json"] = sha256_file(champ) if champ.exists() else "absent"
    h["config_sections"] = C.section_hashes(C.parse(C.read_text(root)))
    for p in hook_files(root):
        h["hooks"][p.name] = sha256_file(p)
    return h


def diff_hashes(pinned: dict, current: dict) -> list[str]:
    problems = []
    for group in ("files", "config_sections", "hooks"):
        a, b = pinned.get(group, {}), current.get(group, {})
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                if k not in a:
                    problems.append(f"{group}: {k} is new since the pin")
                elif k not in b:
                    problems.append(f"{group}: {k} was removed since the pin")
                else:
                    label = f"supermodel.yaml section '{k}'" if group == "config_sections" else k
                    problems.append(f"{group}: {label} changed since the pin")
    return problems


def verify_manifest(root: Path) -> list[str]:
    mp = Path(root) / "eval" / "manifest.json"
    if not mp.exists():
        return ["eval/manifest.json is missing (not frozen)"]
    m = json.loads(mp.read_text())
    problems = []
    for rel, digest in m.get("files", {}).items():
        p = Path(root) / rel
        if not p.exists():
            problems.append(f"manifest: {rel} is missing")
        elif sha256_file(p) != digest:
            problems.append(f"manifest: {rel} does not match its frozen hash")
    return problems


def verify(root: Path) -> list[str]:
    """Return a list of problems; empty means the pin and manifest both match."""
    root = Path(root)
    problems = verify_manifest(root)
    try:
        pp = pin_path(root)
    except C.ConfigError as exc:
        return problems + [str(exc)]
    if not pp.exists():
        cmd = "supermodel pin --reason ..." if paths.standard(root) else "sudo supermodel pin --reason ..."
        return problems + [f"not pinned: {pp} does not exist (run `{cmd}`)"]
    pinned = json.loads(pp.read_text()).get("hashes", {})
    try:
        current = compute_hashes(root, pinned)
    except C.ConfigError as exc:
        return problems + [str(exc)]
    if paths.standard(root):  # older standard pins could list a strict install's shared hooks: not theirs
        pinned = {g: v for g, v in pinned.items() if g != "hooks"}
        current = {g: v for g, v in current.items() if g != "hooks"}
    return problems + diff_hashes(pinned, current)
