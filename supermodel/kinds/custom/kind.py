"""The custom kind's engine-side hooks: scaffold, freeze (frozen evaluator plus optional
sealed holdout cases), crown (copy the outputs), promote (run the champion's method on the
decrypted holdout cases outside the project and score them), and the memory/experiment text.

The engine core calls these through `kinds.get("custom")`."""
from __future__ import annotations

import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path

from supermodel import config as C
from supermodel.kinds.base import CrownError, PromoteUnavailable
from supermodel.util import git_commit_paths, git_head, log_decision, now_iso, today

TODO_MARKER = "SUPERMODEL_TODO"
SEALED = "eval/cases/holdout.tar.age"
HOLDOUT_DIR = "eval/cases/holdout"
DEV_DIR = "eval/cases/dev"
# Manifest-hashed: every file under eval/ except these (spec.md is appended after the
# manifest is written; both are still covered by the pin).
UNHASHED = ("eval/manifest.json", "eval/spec.md")
# Supervised-only options; passing one with --kind custom is a mistake, not a no-op.
SUPERVISED_FLAGS = (("task_type", "--task"), ("target", "--target"), ("id_cols", "--id-cols"),
                    ("entity_col", "--entity-col"), ("time_col", "--time-col"), ("query_col", "--query-col"),
                    ("series_col", "--series-col"))


# ====================================================================== scaffold
def check_options(root: Path, opts: dict) -> None:
    if not opts.get("primary"):
        raise ValueError("custom setup needs --primary (the score name the evaluator reports) and --direction")
    if opts.get("direction") not in ("higher", "lower"):
        raise ValueError("custom setup needs --direction higher or --direction lower")
    extra = [flag for key, flag in SUPERVISED_FLAGS if opts.get(key)]
    if extra:
        raise ValueError(f"{', '.join(extra)} not used by kind 'custom'")


def render_config(*, project_id: str, evaluation: dict, reason: str | None, source: str | None,
                  keep_rule: dict | None = None, promote: dict | None = None, timeout_s=3600) -> str:
    from supermodel.scaffold import _dump_section
    parts = [
        "# Supermodel project config. The modeler owns the evaluation: Claude suggests, you decide.\n"
        "# Values marked 'suggested' need your review: `supermodel freeze` shows each one to accept or edit (or edit it here and delete its marker).\n"
        "# Write numbers with a decimal point (0.15, 1.0e-3).\n",
        _dump_section("project", {"id": project_id}, None),
        "kind: custom\n",
    ]
    if source:
        parts.append(_dump_section("data", {"source": source}, None))
    parts.append(_dump_section("evaluation", evaluation, reason))
    parts.append(_dump_section("keep_rule", keep_rule or {"k": 1.0, "min_sd": 0.0001}, None))
    parts.append(_dump_section("promote", promote or {"tolerance": 0.01, "max_holdout_reads": 5}, None))
    parts.append(_dump_section("run", {"timeout_s": timeout_s}, None))
    return "\n".join(parts)


def spec_draft(answers: dict) -> str:
    judged = answers.get("how_judged") or "TODO: what makes one attempt better than another?"
    constraints = answers.get("constraints") or "none named yet"
    return f"""# Evaluation spec

How attempts are judged. eval/evaluate.py implements this and is frozen with it.

## How attempts are judged
{judged}

## Constraints (checks: a failed check makes the run a crash, never a score)
{constraints}

## Cases
- Each case has an inputs file and an answers file with the same name: eval/cases/<split>/inputs/ and
  eval/cases/<split>/answers/. Methods see only inputs/; the evaluator gets the split folder (both).
- Dev cases live in eval/cases/dev/.
- Optional holdout cases go in eval/cases/holdout/inputs/ and answers/ before freeze; freeze encrypts the
  whole folder and deletes the plaintext.
"""


def brief_placeholder(answers: dict) -> str:
    def a(key, default="open question"):
        return answers.get(key) or default
    return f"""# Project brief (confirmed {today()})

- Purpose: {a('purpose')}
- Inputs: {a('inputs')}
- Outputs: {a('outputs')}
- How attempts are judged: {a('how_judged')}
- Constraints: {a('constraints')}
- Current approach / bar to beat: {a('current_approach')}
- Context: {a('context', 'none')}

## Open questions
- (anything answered "not sure" goes here)
"""


def initial_state(evaluation: dict) -> str:
    return f"""# State (updated {today()})
Kind: custom; eval not frozen yet
Primary metric: {evaluation['primary']} ({evaluation['direction']} better)
Best: none yet
Champion: none

## Active hypotheses
- (none)

## Open questions
- Confirm the evaluation section in supermodel.yaml and finish eval/evaluate.py (no SUPERMODEL_TODO left), then freeze and pin.

## Next
- Modeler: review eval/evaluate.py, then `supermodel freeze` (confirms the suggested settings, freezes and pins)
- Then: register a first method in modeling/methods/ and run it (E001)
"""


def scaffold(root: Path, opts: dict) -> dict:
    import yaml

    from supermodel.eda import write_generic_notebook
    root = Path(root)
    check_options(root, opts)
    answers = opts.get("answers") or {}
    brief = opts.get("brief")
    source = opts.get("source")
    primary, direction = opts["primary"], opts["direction"]
    evaluation = {"primary": primary, "direction": direction, "secondary": []}
    reason = (f"{primary}, {direction} is better, inferred from the context; "
              "eval/evaluate.py must report it as its primary score")

    old = yaml.safe_load((root / "supermodel.yaml").read_text()) or {}
    pid = (old.get("project") or {}).get("id") or f"{root.name.lower().replace(' ', '-')[:30]}-{uuid.uuid4().hex[:8]}"
    timeout_s = (old.get("run") or {}).get("timeout_s", 3600)
    # Only this kind's sections come from the options; project/keep_rule/promote/run are kept.
    (root / "supermodel.yaml").write_text(render_config(
        project_id=pid, evaluation=evaluation, reason=reason, source=source, keep_rule=old.get("keep_rule"),
        promote=old.get("promote"), timeout_s=timeout_s))
    # A same-kind reconfigure keeps the modeler's spec, brief and notebooks.
    reconfigure = bool(opts.get("reconfigure"))
    spec = root / "eval" / "spec.md"
    spec.parent.mkdir(exist_ok=True)
    if not (reconfigure and spec.exists()):
        spec.write_text(spec_draft(answers))
    for sub in ("inputs", "answers"):
        d = root / DEV_DIR / sub
        d.mkdir(parents=True, exist_ok=True)
        if not any(d.iterdir()):
            (d / ".gitkeep").write_text("")
    if source:
        src = Path(source)
        if not src.is_absolute() and not src.suffix:
            (root / src).mkdir(parents=True, exist_ok=True)
    mem = root / "memory"
    (mem / "sessions").mkdir(parents=True, exist_ok=True)
    if brief is not None:
        (mem / "brief.md").write_text(brief)
    elif not (reconfigure and (mem / "brief.md").exists()):
        (mem / "brief.md").write_text(brief_placeholder(answers))
    (mem / "state.md").write_text(initial_state(evaluation))
    # On a kind switch the previous kind's notebooks are replaced: they call helpers this kind lacks.
    for name, question, title in (("_template.py", "{question}", "EDA"),
                                  ("00-overview.py", "What do the cases and the data look like?", "00 Overview")):
        if not (reconfigure and (root / "eda" / name).exists()):
            write_generic_notebook(root / "eda" / name, question, title)
    return {"suggestions": {"evaluation": (evaluation, reason)},
            "summary": f"Kind custom, primary {primary} ({direction} better)"
                       + (f", data {source}" if source else "")
                       + ". Evaluation drafted as a suggestion; eval/evaluate.py still has SUPERMODEL_TODO."}


# ====================================================================== freeze
def _visible_files(d: Path) -> list[Path]:
    return [p for p in d.rglob("*") if p.is_file() and not any(x.startswith(".") for x in p.relative_to(d).parts)] \
        if d.is_dir() else []


def _count_cases(split_dir: Path) -> int:
    """Cases are the files in <split>/inputs/ (their answers sit in <split>/answers/)."""
    d = split_dir / "inputs"
    return sum(1 for p in d.iterdir() if not p.name.startswith(".")) if d.is_dir() else 0


def _todo_files(root: Path) -> list[str]:
    out = []
    for p in sorted((root / "eval").rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        if TODO_MARKER in p.read_text(errors="replace"):
            out.append(p.relative_to(root).as_posix())
    return out


def _case_problems(root: Path) -> list[str]:
    """Holdout (and non-empty dev) case folders need their cases in inputs/."""
    out = []
    hold = root / HOLDOUT_DIR
    if hold.is_dir() and _count_cases(hold) == 0:
        out.append(f"{HOLDOUT_DIR}/inputs/ has no case files. Put each case's inputs in {HOLDOUT_DIR}/inputs/ and "
                   f"its answers in {HOLDOUT_DIR}/answers/, or delete {HOLDOUT_DIR}/ to freeze without a holdout.")
    dev = root / DEV_DIR
    if _visible_files(dev) and _count_cases(dev) == 0:
        out.append(f"{DEV_DIR}/inputs/ has no case files, but {DEV_DIR}/ has files. Methods see only "
                   f"{DEV_DIR}/inputs/; answers go in {DEV_DIR}/answers/.")
    return out


def freeze_blockers(root: Path) -> list[str]:
    """Everything freeze would refuse beyond the config: unfinished evaluator, unusable case folders."""
    root = Path(root)
    todo = _todo_files(root)
    if todo:
        return [f"{TODO_MARKER} is still in {', '.join(todo)}. Finish the evaluator with the modeler and "
                "remove every marker first."]
    out = []
    why = _check_evaluator(root)
    if why:
        out.append(f"eval/evaluate.py must define a callable evaluate(out_dir, split, cases): {why}")
    return out + _case_problems(root)


def _check_evaluator(root: Path) -> str | None:
    """Import eval/evaluate.py in a fresh process; return why it is unusable (None if fine)."""
    code = ("import sys; sys.path.append('.')\n"
            "from eval.evaluate import evaluate\n"
            "if not callable(evaluate):\n"
            "    print('eval.evaluate.evaluate is not callable', file=sys.stderr); sys.exit(3)\n")
    with tempfile.TemporaryDirectory(prefix="supermodel-pycache-") as pyc:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPYCACHEPREFIX=pyc)
        r = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True)
    if r.returncode == 0:
        return None
    lines = [ln for ln in r.stderr.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else f"exit {r.returncode}"


def _tar_gz(d: Path) -> bytes:
    """The holdout cases as an in-memory tar.gz, rooted at `cases/`, with no owner names."""
    def scrub(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if "__pycache__" in Path(ti.name).parts or Path(ti.name).name == ".DS_Store":
            return None
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ""
        return ti
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(d, arcname="cases", filter=scrub)
    return buf.getvalue()


def _extract(blob: bytes, dest: Path, only: str | None = None) -> None:
    """Unpack the sealed tar.gz into dest: regular files and directories only, never outside it.
    With `only` (e.g. "cases/inputs"), unpack just that subtree."""
    def wanted(name: str) -> bool:
        name = name.rstrip("/")
        return only is None or name == only or name.startswith(only + "/") or only.startswith(name + "/")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        members = [m for m in tf.getmembers() if wanted(m.name)]
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest, members=members, filter="data")
            return
        for m in members:  # Pythons without extraction filters: check each member by hand
            target = (dest / m.name).resolve()
            if not (m.isfile() or m.isdir()) or Path(m.name).is_absolute() or dest.resolve() not in target.parents:
                raise PromoteUnavailable(f"promote refused: the sealed holdout has an unsafe entry {m.name!r}.")
        tf.extractall(dest, members=members)


def freeze_check(root: Path, cfg: dict) -> int:
    """Everything before the confirmation prompt; prints the summary, writes nothing."""
    root = Path(root)
    blockers = freeze_blockers(root)
    if blockers:
        for b in blockers:
            print(f"freeze refused: {b}", file=sys.stderr)
        return 2
    holdout_dir, sealed = root / HOLDOUT_DIR, root / SEALED
    has_holdout = holdout_dir.is_dir() or sealed.exists()
    if has_holdout and not cfg.get("promote"):
        print("freeze refused: there are holdout cases but supermodel.yaml has no promote section "
              "(tolerance, max_holdout_reads). Add one, or remove the holdout cases.", file=sys.stderr)
        return 2
    n_dev = _count_cases(root / DEV_DIR)
    # None: sealed at an earlier freeze, so the count is not readable without the passphrase.
    n_hold = _count_cases(holdout_dir) if holdout_dir.is_dir() else (None if sealed.exists() else 0)
    hold_txt = (f"{n_hold} (encrypted at freeze, then the plaintext is deleted)" if holdout_dir.is_dir()
                else "sealed at an earlier freeze (kept as is)" if sealed.exists() else "0 (promote unavailable)")
    print(f"dev cases: {n_dev}\nholdout cases: {hold_txt}")
    if holdout_dir.is_dir() and sealed.exists():
        print(f"The sealed holdout ({SEALED}) will be replaced by the cases in {HOLDOUT_DIR}/.")
    print("evaluation: " + json.dumps(cfg["evaluation"], indent=2))
    return 0


def freeze(root: Path, cfg: dict) -> int:
    root = Path(root)
    rc = freeze_check(root, cfg)
    if rc:
        return rc
    holdout_dir, sealed = root / HOLDOUT_DIR, root / SEALED
    has_holdout = holdout_dir.is_dir() or sealed.exists()
    n_dev = _count_cases(root / DEV_DIR)
    n_hold = _count_cases(holdout_dir) if holdout_dir.is_dir() else (None if sealed.exists() else 0)
    ans = input("Review the summary above. Type 'freeze' to freeze the evaluation design: ").strip()
    if ans != "freeze":
        print("Not frozen.")
        return 1
    if holdout_dir.is_dir():
        from supermodel.modeler import _ask_passphrase, _encrypt
        passphrase = _ask_passphrase(confirm=True)
        # Encrypted straight from memory; only then is the plaintext removed.
        sealed.write_bytes(_encrypt(_tar_gz(holdout_dir), passphrase))
        shutil.rmtree(holdout_dir)
    write_frozen(root, cfg, has_holdout, {"dev": n_dev, "holdout": n_hold})
    return 0


def write_frozen(root: Path, cfg: dict, has_holdout: bool, case_counts: dict) -> dict:
    from supermodel import integrity
    from supermodel import kinds
    version_file = root / "eval" / ".next_version"
    version = int(version_file.read_text().strip()) if version_file.exists() else 1
    if version_file.exists():
        version_file.unlink()
    files = {}
    for p in integrity.eval_files(root):
        rel = p.relative_to(root).as_posix()
        if rel not in UNHASHED:
            files[rel] = integrity.sha256_file(p)
    sections = C.CORE_PINNED_SECTIONS + kinds.get("custom").pinned_sections
    manifest = {
        "eval_version": version,
        "frozen_at": now_iso(),
        "git_commit": git_head(root),
        "kind": "custom",
        "has_holdout": bool(has_holdout),
        "files": files,
        "config": {s: cfg.get(s) for s in sections},
        "config_section_hashes": C.section_hashes(cfg),
        "case_counts": case_counts,
    }
    (root / "eval" / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    hold = case_counts.get("holdout")
    hold_txt = "none" if not has_holdout else ("sealed earlier" if hold is None else f"{hold} (encrypted with age)")
    with (root / "eval" / "spec.md").open("a") as f:
        f.write(f"\n## Frozen evaluation (eval v{version}, {manifest['frozen_at']})\n"
                f"- evaluation: `{C.canonical(cfg['evaluation'])}`\n"
                f"- dev cases {case_counts['dev']}, holdout cases {hold_txt}\n")
    log_decision(root, f"Froze eval v{version}",
                 f"Primary {cfg['evaluation']['primary']} ({cfg['evaluation']['direction']} better). "
                 f"Dev cases {case_counts['dev']}, holdout cases {hold_txt}.")
    git_commit_paths(root, f"freeze: eval v{version}", ["eval", "supermodel.yaml", "memory/decisions.md"])
    print(f"Frozen eval v{version}.")
    return manifest


def unfreeze(root: Path) -> None:
    """Nothing to delete: the sealed holdout cases survive for the next freeze."""


# ====================================================================== crown
def crown(root: Path, exp_dir: Path, results: dict, manifest: dict, staging: Path) -> dict:
    src = Path(exp_dir) / "artifacts" / "outputs"
    if not src.is_dir():
        raise CrownError(f"crown refused: {Path(exp_dir).name} has no artifacts/outputs to keep")
    shutil.copytree(src, Path(staging) / "outputs", symlinks=True)
    return {}


def model_card(ch: dict, exp_dir: Path, cfg: dict) -> str:
    import yaml
    exp_cfg_text = (Path(exp_dir) / "config.yaml").read_text()
    method = (yaml.safe_load(exp_cfg_text) or {}).get("method") or {}
    sd = "n/a" if ch["cv_metric"].get("sd") is None else f"{ch['cv_metric']['sd']:.4f}"
    return f"""# Model card: {ch['experiment']}

Draft written by `supermodel crown`; Claude fills in the narrative sections and the modeler reviews.

## What it is
- Method: `{method.get('name', '?')}`
- {ch['cv_metric']['name']} on the dev cases: {ch['cv_metric']['mean']:.4f} ± {sd} (eval v{ch['eval_version']})
- Crowned {ch['crowned_at']}: {ch['reason']}

## Config
```yaml
{exp_cfg_text.rstrip()}
```

## Known weaknesses
TODO
"""


def has_holdout(manifest: dict) -> bool:
    return bool(manifest.get("has_holdout", False))


# ====================================================================== promote
def check_promote(root: Path, champion: dict) -> None:
    """Promote scores the crowned code only: refuse if modeling/ differs from the champion's commit."""
    root = Path(root)
    commit = str(champion.get("commit") or "")
    diff = subprocess.run(["git", "diff", "--quiet", commit, "--", "modeling/"], cwd=root,
                          capture_output=True, text=True) if commit else None
    untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "--", "modeling/"],
                               cwd=root, capture_output=True, text=True).stdout.strip()
    if diff is None or diff.returncode != 0 or untracked:
        raise PromoteUnavailable(
            f"promote refused: modeling/ has changed since {champion.get('experiment')} was crowned "
            f"(commit {commit or '?'}), and promote only scores the crowned code. To promote after changing "
            "methods, run the champion's experiment again and re-crown it (`supermodel crown E### --reason ...`).")


def _run_method(root: Path, inputs: Path, out: Path, pycache: Path) -> None:
    """Run the champion's method on the holdout inputs in its own process group; kill whatever
    it leaves behind once it exits."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPYCACHEPREFIX=str(pycache))
    proc = subprocess.Popen([sys.executable, "-m", "runner.kind", "produce", "--config", "champion",
                             "--config-file", "champion/config.yaml", "--inputs", str(inputs), "--out", str(out)],
                            cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    try:
        _, stderr = proc.communicate()
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if proc.returncode != 0:
        err = out / "error.json"
        msg = json.loads(err.read_text())["error"] if err.exists() else (stderr.strip() or f"exit {proc.returncode}")
        raise RuntimeError(f"promote failed, no holdout read counted: the champion's method failed on the "
                           f"holdout cases: {msg}")


def promote_score(root: Path, champion: dict, manifest: dict, passphrase: str) -> dict:
    """Decrypt the holdout cases in memory, run the champion's method on their inputs/ only (in a
    subprocess, from a temp dir outside the project), then unpack the answers into a fresh dir and
    score in process. Only the method's outputs are kept.

    The scorer (runner/kind.py, eval/evaluate.py and what they import) is loaded before the method
    runs, from source with imports restricted to project packages; after the method, the pin is
    re-verified, the project must be unchanged, and later imports use a fresh bytecode cache, so
    method code cannot swap or shadow the scorer this process uses. The answers are not on disk
    while the method runs. Failed checks are returned in the result (core counts them as a failed read)."""
    from supermodel import integrity
    from supermodel.modeler import _import_project, decrypt
    from supermodel.util import stray_changes, worktree_changes
    root = Path(root)
    try:
        blob = decrypt((root / SEALED).read_bytes(), passphrase)
    except Exception:  # noqa: BLE001
        raise PromoteUnavailable("promote refused: wrong passphrase or corrupt holdout.") from None
    with tempfile.TemporaryDirectory(prefix="supermodel-promote-") as tmp:
        tmp = Path(tmp)
        old_prefix = sys.pycache_prefix
        # Never read project bytecode: the redirect stays on through scoring.
        sys.pycache_prefix = str(tmp / "pycache-score")
        try:
            K = _import_project(root, "runner.kind")
            K.preload()
            method_dir = tmp / "method"
            method_dir.mkdir()
            _extract(blob, method_dir, only="cases/inputs")
            inputs = method_dir / "cases" / "inputs"
            if not inputs.is_dir():
                raise PromoteUnavailable("promote refused: the sealed holdout has no inputs/ folder. The modeler "
                                         "unfreezes and re-freezes with eval/cases/holdout/inputs/ and answers/.")
            out = tmp / "out"
            before = worktree_changes(root)
            _run_method(root, inputs, out, tmp / "pycache-worker")
            # Anything the method could write to is left behind: later imports compile from source.
            sys.pycache_prefix = tempfile.mkdtemp(prefix="pycache-after-", dir=tmp)
            problems = integrity.verify(root)
            if problems:
                raise RuntimeError("promote refused, no holdout read counted: pinned files changed while the "
                                   "champion's method ran:\n  " + "\n  ".join(problems))
            stray = stray_changes(root, before)
            if stray:
                raise RuntimeError("promote refused, no holdout read counted: the champion's method wrote into "
                                   "the project: " + ", ".join(stray[:10]))
            # The answers appear only now, in a directory the method never saw.
            score_dir = Path(tempfile.mkdtemp(prefix="score-", dir=tmp))
            _extract(blob, score_dir)
            result = K.score(out, split="holdout", cases=score_dir / "cases")
        finally:
            sys.pycache_prefix = old_prefix
        dest = root / "champion" / "holdout_outputs"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(out / "outputs", dest, symlinks=True)
    return result


# ====================================================================== memory / experiments
def describe(cfg: dict, frozen: str) -> list[str]:
    ev = cfg.get("evaluation") or {}
    return [f"Kind: custom; {frozen}", f"Primary metric: {ev.get('primary')} ({ev.get('direction')} better)"]


def experiment_desc(exp_cfg: dict) -> str:
    m = exp_cfg.get("method") or {}
    params = " ".join(f"{k}={v}" for k, v in (m.get("params") or {}).items())
    return f"{m.get('name', '?')} {params}".strip()


def baseline_experiment(cfg: dict) -> dict:
    return {"method": {"name": "TODO", "params": {}}, "seed": 42}
