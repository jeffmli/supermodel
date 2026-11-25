"""Manifest and pin hashing/verification: the trust anchor's checks.

The pin file (root-owned, 0444, outside the repo) holds sha256 hashes of:
  * every file in eval/ (including manifest.json)
  * the canonicalized task/split/holdout/metric/keep_rule/promote sections of supermodel.yaml
  * every file under runner/ except the agent-editable ones (train.py, predict.py,
    CLAUDE.md): run.py and ledger.py always, the kind's kind.py and data.py, and any
    other file, so a runner/kind/ package or a runner/ledger.*.so that would shadow a
    pinned module on import is a mismatch
  * champion/champion.json
  * the installed guard hook scripts
"""
from __future__ import annotations

import hashlib
import json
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
    return paths.pin_root() / project_id(root) / "pin.json"


def eval_files(root: Path) -> list[Path]:
    ev = root / "eval"
    if not ev.exists():
        return []
    return sorted(p for p in ev.rglob("*") if p.is_file() and not (set(p.relative_to(root).parts) & IGNORED_PARTS))


def hook_files() -> list[Path]:
    d = paths.hooks_dir()
    return sorted(d.glob("*.py")) if d.exists() else []


def runner_files(root: Path) -> list[Path]:
    """Every file under runner/ that the pin covers (all but the agent-editable ones)."""
    rd = Path(root) / "runner"
    if not rd.exists():
        return []
    return sorted(p for p in rd.rglob("*")
                  if p.is_file() and not (set(p.relative_to(root).parts) & IGNORED_PARTS)
                  and p.relative_to(root).as_posix() not in RUNNER_AGENT_EDITABLE)


def compute_hashes(root: Path, pinned: dict | None = None) -> dict:
    """Current hashes. `pinned` (the pin's hashes, from verify) decides which optional
    runner files are included even when absent; without it, only those that exist."""
    root = Path(root)
    pinned_files = (pinned or {}).get("files", {})
    h: dict = {"files": {}, "config_sections": {}, "hooks": {}}
    for p in eval_files(root):
        h["files"][str(p.relative_to(root))] = sha256_file(p)
    for p in runner_files(root):
        rel = p.relative_to(root).as_posix()
        if rel == RUNNER_INIT and rel not in pinned_files and p.stat().st_size == 0:
            continue
        h["files"][rel] = sha256_file(p)
    for rel in PINNED_RUNNER:
        if rel not in h["files"]:
            h["files"][rel] = "absent"
    for rel in OPTIONAL_PINNED:
        if rel not in h["files"] and rel in pinned_files:
            h["files"][rel] = "absent"
    champ = root / "champion" / "champion.json"
    h["files"]["champion/champion.json"] = sha256_file(champ) if champ.exists() else "absent"
    h["config_sections"] = C.section_hashes(C.parse(C.read_text(root)))
    for p in hook_files():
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
        return problems + [f"not pinned: {pp} does not exist (run `sudo supermodel pin --reason ...`)"]
    pinned = json.loads(pp.read_text()).get("hashes", {})
    try:
        current = compute_hashes(root, pinned)
    except C.ConfigError as exc:
        return problems + [str(exc)]
    return problems + diff_hashes(pinned, current)
