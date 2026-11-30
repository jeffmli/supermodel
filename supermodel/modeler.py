"""Modeler-run commands: freeze, pin, crown, promote, unfreeze.

Each needs a real terminal (Claude's Bash tool is not one); pin, crown's re-pin and
unfreeze need sudo outside test mode; promote needs the holdout passphrase.

`supermodel freeze` is the one command a modeler runs to lock the evaluation: it shows
the suggested split/holdout/metric for confirmation (accept, edit or abort), freezes,
then makes one sudo call that installs the guards if needed and pins. Only that last
root step runs as root; splitting (which imports the project's eval/ code) never does.
"""
from __future__ import annotations

import csv
import getpass
import importlib
import io
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pandas as pd

from supermodel import config as C
from supermodel import integrity, kinds, paths
from supermodel.kinds.base import CrownError, PromoteUnavailable
from supermodel.util import git_commit_paths, log_decision, now_iso, require_terminal

# Supervised helpers that existing callers import from here.
from supermodel.kinds.supervised.kind import champion_iterations, load_holdout, write_frozen  # noqa: E402,F401


from supermodel.project_imports import project_on_path


def _import_project(root: Path, module: str):
    project_on_path(root)
    return importlib.import_module(module)


def _ask_passphrase(confirm: bool) -> str:
    pw = getpass.getpass("Holdout passphrase: ")
    if not pw:
        raise SystemExit("empty passphrase")
    if confirm and getpass.getpass("Repeat passphrase: ") != pw:
        raise SystemExit("passphrases do not match")
    return pw


def key_path(root: Path) -> Path:
    from supermodel import integrity
    return paths.keys_dir() / f"{integrity.project_id(root)}.key"


def holdout_secret(root: Path, *, create: bool) -> str:
    """Standard projects: a random key kept in ~/.supermodel/keys (the guards keep the agent out of it),
    created at freeze. Strict projects: the modeler's passphrase, typed in their terminal."""
    if not paths.standard(root):
        return _ask_passphrase(confirm=create)
    import secrets
    kp = key_path(root)
    if create:
        kp.parent.mkdir(parents=True, exist_ok=True)
        try:
            kp.parent.chmod(0o700)
        except OSError:
            pass
        if kp.exists():
            kp.chmod(0o600)
        kp.write_text(secrets.token_urlsafe(32))
        try:
            kp.chmod(0o400)
        except OSError:
            pass
    if not kp.exists():
        raise SystemExit(f"the holdout key {kp} is missing; without it the holdout can't be read")
    return kp.read_text().strip()


def confirm_freeze(root: Path) -> bool:
    """The last confirmation before freezing: typed in a terminal, or (standard projects, agent's call)
    the modeler's approval in Claude Code's permission prompt, which already happened."""
    if sys.stdin.isatty():
        ans = input("Review the summary above. Type 'freeze' to freeze the evaluation design: ").strip()
        if ans != "freeze":
            print("Not frozen.")
            return False
        return True
    return paths.standard(root)


def _encrypt(data: bytes, passphrase: str) -> bytes:
    from pyrage import passphrase as pp
    return pp.encrypt(data, passphrase)


def decrypt(blob: bytes, passphrase: str) -> bytes:
    from pyrage import passphrase as pp
    return pp.decrypt(blob, passphrase)


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


# ====================================================================== freeze
def _suggestions(text: str) -> list[tuple[str, str]]:
    """(top-level section, reason) for each `# suggested:` marker, in file order."""
    lines, out = text.splitlines(), []
    for n, _ in C.suggested_markers(text):
        section = next((m.group(1) for line in reversed(lines[:n])
                        if (m := re.match(r"^([A-Za-z_][\w-]*)\s*:", line))), "?")
        reason = lines[n - 1].split(C.SUGGESTED_MARKER, 1)[1].strip()
        reason = re.sub(r"^confirm before freeze\s*[—-]\s*", "", reason)
        out.append((section, reason))
    return out


def _strip_markers(text: str) -> str:
    return "\n".join(re.sub(r"\s*" + re.escape(C.SUGGESTED_MARKER) + r".*$", "", line) if C.SUGGESTED_MARKER in line
                     else line for line in text.splitlines()) + ("\n" if text.endswith("\n") else "")


def _edit(path: Path) -> None:
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
    subprocess.call([*shlex.split(editor), str(path)])


def confirm_suggestions(root: Path) -> bool:
    """Show each suggested value with its reason; the modeler accepts (markers removed here),
    edits supermodel.yaml in $EDITOR, or aborts. Runs only in a real terminal."""
    import yaml
    path = root / "supermodel.yaml"
    while True:
        text = path.read_text()
        found = _suggestions(text)
        if not found:
            return True
        try:
            cfg = C.parse(text)
        except C.ConfigError as exc:
            print(f"\n{exc}")
            cfg = None
        print("\nThese evaluation settings were suggested and need your decision:\n")
        for section, reason in found:
            value = cfg.get(section) if isinstance(cfg, dict) else None
            print(yaml.safe_dump({section: value}, sort_keys=False, default_flow_style=False).rstrip())
            print(f"  why: {reason}\n")
        ans = input("Accept these values [a], edit supermodel.yaml [e], or abort [q]: ").strip().lower()
        if ans in ("a", "accept"):
            new = _strip_markers(text)
            try:
                C.validate(C.parse(new), complete=True)
            except C.ConfigError as exc:
                print(f"Can't accept as is: {exc}\nChoose [e] to fix it.")
                continue
            path.write_text(new)
            log_decision(root, "Confirmed suggested evaluation settings",
                         "Accepted at freeze: " + ", ".join(dict.fromkeys(s for s, _ in found)) + ".")
            print("Accepted.")
            return True
        if ans in ("e", "edit"):
            _edit(path)
            continue
        print("Not frozen.")
        return False


def _refresh(root: Path) -> bool:
    """Update unedited engine files; False (and why) when edited engine files are stale."""
    from supermodel import scaffold
    dirty = scaffold.package_dirty()
    if dirty:
        print(f"Not updating engine files: the installed supermodel checkout has uncommitted template changes "
              f"({', '.join(dirty[:5])}). Commit or stash them there first.", file=sys.stderr)
    stale = [] if dirty else scaffold.stale_edited_engine_files(root)
    if not stale:  # never a half-updated engine: refresh only when nothing edited is out of date
        changed = scaffold.refresh_engine_files(root)
        if changed:
            print("Updated to the installed supermodel version (unedited files only): " + ", ".join(changed))
    if stale:
        print("freeze refused: these engine files were edited in this project and supermodel has changed them "
              "since, so they may no longer fit the rest of the engine:\n  " + "\n  ".join(stale)
              + "\nSee the diff with `supermodel engine --diff <file>`, merge it, then `supermodel engine --merged "
              "<file>`.", file=sys.stderr)
        return False
    return True


def accept_all_suggestions(root: Path, how: str) -> list[str]:
    """Remove every `# suggested:` marker (the modeler confirmed the values) and log it."""
    path = root / "supermodel.yaml"
    text = path.read_text()
    sections = list(dict.fromkeys(s for s, _ in _suggestions(text)))
    if sections:
        new = _strip_markers(text)
        C.validate(C.parse(new), complete=True)
        path.write_text(new)
        log_decision(root, "Confirmed suggested evaluation settings", f"{how}: " + ", ".join(sections) + ".")
    return sections


def freeze_check(root: Path, accept_suggestions: bool) -> int:
    """The agent's freeze: everything that can fail, nothing that needs the modeler's secrets."""
    if (root / "eval" / "manifest.json").exists():
        how = ("`supermodel unfreeze --reason ...` (with the modeler's approval)" if paths.standard(root)
               else "the modeler runs `sudo supermodel unfreeze --reason ...`")
        print(f"eval/ is already frozen. To change it: {how}.", file=sys.stderr)
        return 2
    try:
        if accept_suggestions:
            accepted = accept_all_suggestions(root, "Confirmed by the modeler in chat; the agent ran "
                                                    "`supermodel freeze --accept-suggestions`")
            if accepted:
                print(f"Accepted the suggested {', '.join(accepted)} (markers removed, logged to memory/decisions.md).")
        cfg = C.validate_for_freeze(root)
    except C.ConfigError as exc:
        print(f"freeze refused: {exc}\nConfirm these values with the modeler, then re-run "
              "`supermodel freeze --accept-suggestions`.", file=sys.stderr)
        return 2
    if not _refresh(root):
        return 2
    rc = kinds.for_config(cfg).freeze_check(root, cfg)
    if rc:
        return rc
    print("\nReady to freeze: every check passed and nothing was frozen. The holdout passphrase and sudo must "
          "come from the modeler, so the last step is theirs, in their own terminal:\n  supermodel freeze\n"
          "It asks them to type 'freeze', set the holdout passphrase, then sudo once to install the guards and pin.")
    return 0


def freeze(root: Path, accept_suggestions: bool = False, check: bool = False) -> int:
    """Freeze the evaluation design and pin it.

    standard trust: one command, anywhere (the agent runs it after the modeler approves the permission
      prompt): accept suggestions (--accept-suggestions), freeze, pin. No sudo, no passphrase.
    strict trust: in a terminal it confirms suggestions, freezes and pins with one sudo prompt; without
      one (the agent's Bash tool) it only runs the checks.
    --check: run every check and stop, in either mode."""
    root = Path(root)
    try:  # a broken or incomplete config is reported first, terminal or not
        C.validate(C.parse(_strip_markers(C.read_text(root))), complete=True)
    except C.ConfigError as exc:
        print(f"freeze refused: {exc}", file=sys.stderr)
        return 2
    interactive = sys.stdin.isatty()
    if check or not (interactive or paths.standard(root)):
        return freeze_check(root, accept_suggestions)
    if (root / "eval" / "manifest.json").exists():
        print("eval/ is already frozen. To change it, unfreeze first (`supermodel unfreeze --reason ...`).",
              file=sys.stderr)
        return 2
    try:
        if accept_suggestions:
            accept_all_suggestions(root, "Accepted at freeze (--accept-suggestions)" if interactive else
                                   "Confirmed by the modeler in chat; the agent ran `supermodel freeze "
                                   "--accept-suggestions`")
        if interactive and not confirm_suggestions(root):
            return 1
        cfg = C.validate_for_freeze(root)
    except C.ConfigError as exc:
        hint = "" if interactive else ("\nConfirm these values with the modeler in chat, then run "
                                       "`supermodel freeze --accept-suggestions`.")
        print(f"freeze refused: {exc}{hint}", file=sys.stderr)
        return 2
    if not _refresh(root):
        return 2
    rc = kinds.for_config(cfg).freeze(root, cfg)
    if rc != 0:
        return rc
    version = json.loads((root / "eval" / "manifest.json").read_text()).get("eval_version", 1)
    reason = "initial freeze" if str(version) == "1" else f"freeze eval v{version}"
    rc = install_and_pin(root, reason)
    if rc != 0:
        cmd = "supermodel pin" if paths.standard(root) else "sudo supermodel pin --install"
        print(f"Frozen, but not pinned: runs stay blocked until you pin:\n  {cmd} --reason \"{reason}\"",
              file=sys.stderr)
    elif paths.standard(root):
        print(f"Frozen and pinned (eval v{version}). The holdout key is in {key_path(root)}; keep it, "
              "promote needs it.")
    return rc


# ====================================================================== pin
def _require_root(command: str, root: Path | None = None):
    if root is not None and paths.standard(root):
        return
    if not (paths.test_mode() or paths.is_root()):
        print(f"`supermodel {command}` writes root-owned files; run it with sudo.", file=sys.stderr)
        raise SystemExit(2)


def _make_readonly(path: Path):
    for p in [path, *path.rglob("*")]:
        if p.is_symlink():
            continue
        mode = p.stat().st_mode
        p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _make_writable(path: Path):
    for p in [path, *path.rglob("*")]:
        if p.is_symlink():
            continue
        p.chmod(p.stat().st_mode | stat.S_IWUSR)


def pin(root: Path, reason: str, *, log: bool = True) -> int:
    root = Path(root)
    _require_root("pin", root)
    if not (root / "eval" / "manifest.json").exists():
        print("Nothing to pin: run `supermodel freeze` first.", file=sys.stderr)
        return 2
    problems = integrity.verify_manifest(root)
    if problems:
        print("Refusing to pin: the manifest does not match the split files:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    pp = integrity.pin_path(root)
    pp.parent.mkdir(parents=True, exist_ok=True)
    if log:
        log_decision(root, "Pinned", f"Reason: {reason}")
    hashes = integrity.compute_hashes(root)
    if pp.exists():
        pp.chmod(0o644)
    pp.write_text(json.dumps({"project_id": integrity.project_id(root), "root": str(root.resolve()),
                              "pinned_at": now_iso(), "reason": reason, "hashes": hashes}, indent=2))
    pp.chmod(0o444)
    ev = root / "eval"
    if paths.is_root():
        subprocess.run(["chown", "-R", "root", str(ev)], check=True)
        subprocess.run(["chown", "root", str(pp), str(pp.parent)], check=True)
    _make_readonly(ev)
    print(f"Pinned {len(hashes['files'])} files, {len(hashes['config_sections'])} config sections and "
          f"{len(hashes['hooks'])} hooks -> {pp}")
    return 0


def repin_command(root: Path, reason: str) -> list[str]:
    """The root-run pin command. `-I` keeps the cwd, PYTHON* variables and user site-packages off
    sys.path, so an agent-written `supermodel/` package in the project never runs as root."""
    from supermodel import venv
    return ["sudo", venv.trusted_python(root), "-I", "-m", "supermodel.cli", "--root", str(Path(root).resolve()),
            "pin", "--reason", reason]


def install_and_pin(root: Path, reason: str) -> int:
    """The single root step after freeze: install the guards if they aren't installed for this
    project, then pin. One sudo prompt outside test mode (none in standard projects)."""
    if paths.standard(root):
        from supermodel import install
        install.install_project_hooks(root)
        return pin(root, reason)
    if paths.test_mode() or paths.is_root():
        from supermodel import install
        if not install.is_installed(root):
            rc = install.install(root)
            if rc != 0:
                return rc
        return pin(root, reason)
    print("Installing the guards (if needed) and pinning requires sudo:")
    return subprocess.call([*repin_command(root, reason), "--install"], cwd="/")


def repin(root: Path, reason: str) -> int:
    """Re-pin after crown/promote. Escalates with sudo outside test mode (never in standard projects)."""
    if paths.standard(root) or paths.test_mode() or paths.is_root():
        return pin(root, reason)
    print("Re-pinning requires sudo:")
    return subprocess.call(repin_command(root, reason), cwd="/")


# ====================================================================== crown
def _ledger_rows(root: Path) -> list[dict]:
    p = root / "experiments" / "ledger.tsv"
    if not p.exists():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _find_exp(root: Path, exp_id: str) -> Path:
    hits = sorted(p for p in (root / "experiments").iterdir()
                  if p.is_dir() and (p.name == exp_id or p.name.startswith(exp_id + "-")))
    if not hits:
        raise SystemExit(f"experiment {exp_id} not found")
    return hits[0]


def _replace(src: Path, dest: Path) -> None:
    if dest.is_symlink() or dest.is_file():
        dest.unlink()
    elif dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(src), str(dest))


CHAMPION_CORE_KEYS = ("experiment", "commit", "eval_version", "cv_metric", "crowned_at", "reason",
                      "holdout_reads", "holdout_result", "promoted", "stale")


def _champion_record(exp_dir: Path, results: dict, version, reason: str, extras: dict) -> dict:
    """champion.json: core fields with the kind's extras after cv_metric. An extra may not
    replace a core field."""
    clash = sorted(set(extras) & set(CHAMPION_CORE_KEYS))
    if clash:
        raise CrownError(f"crown refused: the kind's champion fields collide with core fields: {', '.join(clash)}")
    prim = (results.get("metric") or {})["primary"]
    return {
        "experiment": exp_dir.name, "commit": results["commit"], "eval_version": version,
        "cv_metric": {"name": prim["name"], "mean": prim["value"], "sd": prim.get("std")},
        **extras,
        "crowned_at": now_iso(), "reason": reason,
        "holdout_reads": 0, "holdout_result": None, "promoted": False, "stale": False,
    }


def _missing_deps(cfg: dict, command: str) -> bool:
    from supermodel import deps
    msg = deps.refusal(cfg)
    if msg:
        print(f"{command} refused: {msg}", file=sys.stderr)
    return bool(msg)


def crown(root: Path, exp_id: str, reason: str) -> int:
    root = Path(root)
    if not paths.standard(root):  # standard: the modeler approved the agent's call in Claude Code
        require_terminal("crown")
    problems = integrity.verify(root)
    if problems:
        print("crown refused: pin/manifest mismatch:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    manifest = json.loads((root / "eval" / "manifest.json").read_text())
    version = manifest["eval_version"]
    eid = exp_id.split("-")[0]
    row = next((r for r in _ledger_rows(root) if r["id"] == eid), None)
    if row is None:
        print(f"crown refused: {eid} is not in the ledger", file=sys.stderr)
        return 2
    if row["status"] == "crash" or str(row["eval_version"]) != str(version):
        print(f"crown refused: {eid} is not a candidate (needs a scored run on eval v{version}; "
              f"it is {row['status']} on v{row['eval_version']})", file=sys.stderr)
        return 2
    cfg = C.load(root)
    if _missing_deps(cfg, "crown"):
        return 2
    kind = kinds.for_config(cfg)
    exp_dir = _find_exp(root, eid)
    results = json.loads((exp_dir / "results.json").read_text())
    champ_dir = root / "champion"
    staging = root / ".champion_staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    try:
        extras = kind.crown(root, exp_dir, results, manifest, staging)
        note = extras.pop("_note", None)
        champion = _champion_record(exp_dir, results, version, reason, extras)
    except CrownError as exc:
        print(str(exc), file=sys.stderr)
        shutil.rmtree(staging, ignore_errors=True)
        return 1
    # The kind hook may have run agent code (a refit, say): nothing it touched may be baked into the re-pin.
    problems = integrity.verify(root)
    if problems:
        print("crown refused: pinned files changed while the champion was built; nothing was crowned:\n  "
              + "\n  ".join(problems), file=sys.stderr)
        shutil.rmtree(staging, ignore_errors=True)
        return 2
    prev = json.loads((champ_dir / "champion.json").read_text()) if (champ_dir / "champion.json").exists() else None
    champ_dir.mkdir(exist_ok=True)
    hist = champ_dir / "history.tsv"
    if not hist.exists():
        hist.write_text("experiment\tcrowned_at\treplaced_at\treplaced_by\treason\tcv_metric\teval_version\tpromoted\n")
    if prev:
        with hist.open("a") as f:
            f.write("\t".join(str(x) for x in [prev["experiment"], prev["crowned_at"], now_iso(), exp_dir.name,
                                               reason.replace("\t", " "), prev["cv_metric"]["mean"],
                                               prev["eval_version"], prev.get("promoted", False)]) + "\n")
    for child in sorted(staging.iterdir()):
        _replace(child, champ_dir / child.name)
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copy(exp_dir / "config.yaml", champ_dir / "config.yaml")
    prim = (results.get("metric") or {})["primary"]
    (champ_dir / "champion.json").write_text(json.dumps(champion, indent=2))
    (champ_dir / "model_card.md").write_text(kind.model_card(champion, exp_dir, cfg))
    for stale in champ_dir.glob("holdout_*"):
        if stale.is_dir() and not stale.is_symlink():
            shutil.rmtree(stale)
        else:
            stale.unlink()
    sd = _fmt_sd(prim.get("std"))
    log_decision(root, f"Crowned {exp_dir.name} as champion",
                 f"Reason: {reason}\nCV {prim['name']} {prim['value']:.4f} ± {sd}"
                 + (f"; final refit {note}." if note else ".")
                 + (f" Replaces {prev['experiment']}." if prev else ""))
    git_commit_paths(root, f"crown: {exp_dir.name}", ["champion", "memory/decisions.md"])
    print(f"Crowned {exp_dir.name}" + (f" ({note})" if note else "") + ". Review champion/model_card.md.")
    return repin(root, f"crown {exp_dir.name}")


def _fmt_sd(sd) -> str:
    return "n/a" if sd is None else f"{sd:.4f}"


# ====================================================================== promote
def _drop_holdout_outputs(champ_dir: Path) -> None:
    """Remove whatever a refused promote's scorer left in champion/ (the holdout_* convention)."""
    for p in champ_dir.glob("holdout_*"):
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink()


def promote(root: Path, args: list[str]) -> int:
    root = Path(root)
    project_on_path(root)
    if args:
        print("promote takes no experiment ID: it only ever scores the current champion. "
              "To promote a different model, the modeler crowns it first.", file=sys.stderr)
        return 2
    if not paths.standard(root):  # standard: the modeler approved the agent's call in Claude Code
        require_terminal("promote")
    champ_path = root / "champion" / "champion.json"
    if not champ_path.exists():
        print("promote refused: there is no champion. Crown one with `supermodel crown E### --reason ...`.", file=sys.stderr)
        return 2
    problems = integrity.verify(root)
    if problems:
        print("promote refused: pin/manifest mismatch:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    champ = json.loads(champ_path.read_text())
    manifest = json.loads((root / "eval" / "manifest.json").read_text())
    if champ.get("stale") or str(champ["eval_version"]) != str(manifest["eval_version"]):
        print("promote refused: the champion is stale (scored on an older eval version); re-score and re-crown it.",
              file=sys.stderr)
        return 2
    cfg = C.load(root)
    if _missing_deps(cfg, "promote"):
        return 2
    kind = kinds.for_config(cfg)
    if not kind.has_holdout(manifest):
        print("promote refused: this project has no holdout to score the champion on.", file=sys.stderr)
        return 2
    try:
        kind.check_promote(root, champ)
    except PromoteUnavailable as exc:
        print(str(exc), file=sys.stderr)
        return 2
    passphrase = holdout_secret(root, create=False)
    try:
        result = kind.promote_score(root, champ, manifest, passphrase)
    except PromoteUnavailable as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - a failed scorer is never a holdout read
        print(f"promote failed, no holdout read counted: {exc}" if not isinstance(exc, RuntimeError) else str(exc),
              file=sys.stderr)
        return 1
    # The scorer ran agent code (the champion's model or method): refuse if any pinned file changed,
    # before anything is counted, written or re-pinned.
    problems = integrity.verify(root)
    if problems:
        _drop_holdout_outputs(root / "champion")
        print("promote refused: pinned files changed while the champion was scored; no holdout read counted:\n  "
              + "\n  ".join(problems), file=sys.stderr)
        return 2
    score = result["primary"]["value"]
    cv = float(champ["cv_metric"]["mean"])
    tol = float(cfg["promote"]["tolerance"])
    direction = C.direction(cfg)
    shortfall = (cv - score) if direction == "higher" else (score - cv)
    failed_checks = [{"name": c.get("name"), "detail": c.get("detail", "")}
                     for c in result.get("checks") or [] if c.get("passed") is False]
    passed = shortfall <= tol and not failed_checks  # a violated check fails the read whatever the score
    champ["holdout_reads"] = int(champ.get("holdout_reads", 0)) + 1
    champ["holdout_result"] = {"value": score, "cv_mean": cv, "tolerance": tol, "passed": passed,
                               "read_at": now_iso(), "secondary": {k: v["value"] for k, v in result["secondary"].items()}}
    if failed_checks:
        champ["holdout_result"]["failed_checks"] = failed_checks
    champ["promoted"] = bool(passed)
    champ_path.write_text(json.dumps(champ, indent=2))
    n = champ["holdout_reads"]
    checks_txt = ("Failed checks: " + "; ".join(f"{c['name']}" + (f" ({c['detail']})" if c["detail"] else "")
                                                for c in failed_checks) + ". ") if failed_checks else ""
    log_decision(root, f"Holdout read #{n}: promote {champ['experiment']}",
                 f"Holdout {result['primary']['name']} {score:.4f} vs CV {cv:.4f} (tolerance {tol}): "
                 f"{'PASSED' if passed else 'FAILED'}. {checks_txt}The holdout confirms; it never chooses.")
    git_commit_paths(root, f"promote: {champ['experiment']} ({'passed' if passed else 'failed'})",
                     ["champion", "memory/decisions.md"])
    print(f"Holdout {result['primary']['name']} = {score:.4f} (CV {cv:.4f}, tolerance {tol}): "
          f"{'PASSED — promoted' if passed else 'FAILED — champion stays unpromoted'}")
    for c in failed_checks:
        print(f"  failed check on the holdout: {c['name']}" + (f": {c['detail']}" if c["detail"] else ""))
    max_reads = int(cfg["promote"]["max_holdout_reads"])
    if n > max_reads:
        print(f"WARNING: the holdout has been read {n} times (max_holdout_reads={max_reads}); it is wearing out.")
    rc = repin(root, f"promote {champ['experiment']} (holdout read #{n})")
    return rc if rc else (0 if passed else 4)


# ====================================================================== unfreeze
def unfreeze(root: Path, reason: str) -> int:
    root = Path(root)
    if not paths.standard(root):  # standard: the modeler approved the agent's call in Claude Code
        require_terminal("unfreeze")
    _require_root("unfreeze", root)
    mp = root / "eval" / "manifest.json"
    if not mp.exists():
        print("eval/ is not frozen.", file=sys.stderr)
        return 2
    version = int(json.loads(mp.read_text())["eval_version"])
    # Resolve the kind first: a broken supermodel.yaml must not leave eval/ writable and still frozen.
    try:
        kind = kinds.for_config(C.parse(C.read_text(root)))
    except (kinds.KindNotSet, ValueError, OSError) as exc:  # ConfigError is a ValueError
        print(f"unfreeze refused, nothing changed: {exc}", file=sys.stderr)
        return 2
    ev = root / "eval"
    if paths.is_root():
        owner = os.environ.get("SUDO_UID")
        if owner:
            subprocess.run(["chown", "-R", owner, str(ev)], check=True)
    _make_writable(ev)
    kind.unfreeze(root)
    mp.unlink()
    (ev / ".next_version").write_text(str(version + 1))
    cp = root / "champion" / "champion.json"
    if cp.exists():
        ch = json.loads(cp.read_text())
        ch["stale"] = True
        cp.write_text(json.dumps(ch, indent=2))
    log_decision(root, f"Unfroze eval v{version}",
                 f"Reason: {reason}\nNext freeze is eval v{version + 1}. Ledger rows on v{version} are scored on the old "
                 "version; the champion is stale until re-scored.")
    git_commit_paths(root, f"unfreeze: eval v{version}", ["eval", "champion", "memory/decisions.md"])
    print(f"Unfroze eval v{version}. Edit supermodel.yaml if needed, then `supermodel freeze`"
          + ("." if paths.standard(root) else " (it re-pins with one sudo prompt)."))
    return 0
