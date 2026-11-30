"""Run one experiment end to end. Pinned.

    python runner/run.py E014

1. verify the pin and manifest (refuse on any mismatch)
2. refuse if eval/ has uncommitted changes (anything else unrelated is ignored);
   commit code changes and the experiment's config so the row maps to a commit
3. produce outputs with the kind's pinned runner/kind.py (in a subprocess, under run.timeout_s)
4. score them with runner/kind.py (which uses the frozen eval/); a failed check is a crash
5. write results.json and run.log, append the ledger row (status: better, worse or within noise against the best run)
"""
from __future__ import annotations

import os
import sys

# The project root and runner/ are agent-writable and not fully pinned (a root-level numpy.py,
# say), so this process never imports from them first. Python put runner/ (the script dir)
# at sys.path[0]; drop it and the root before loading dependencies. Only the
# project packages are made available below.
_RUNNER_DIR = os.path.dirname(os.path.realpath(__file__))
_ROOT_DIR = os.path.dirname(_RUNNER_DIR)
sys.path[:] = [p for p in sys.path if os.path.realpath(p or os.getcwd()) not in (_RUNNER_DIR, _ROOT_DIR)]

import atexit  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

# Never read bytecode from the project: runner/__pycache__ (like eval/__pycache__) is not
# pinned, so a forged .pyc matching a pinned module's mtime and size would otherwise run
# in its place. A fresh cache prefix makes every import compile from the hashed source.
# Set before any project import. The worker (which runs model code) gets its own prefix,
# and run.py moves to a new one after each worker exits, so bytecode written by model
# code never reaches the imports used for scoring.
def fresh_pycache_prefix(label: str = "supermodel-pycache-") -> str:
    d = tempfile.mkdtemp(prefix=label)
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    return d


sys.pycache_prefix = fresh_pycache_prefix()

ROOT = Path(__file__).resolve().parents[1]
from supermodel.project_imports import project_on_path

project_on_path(ROOT)

import numpy  # noqa: E402,F401 - scoring dependencies are imported before any worker runs
import yaml  # noqa: E402

from runner import ledger as L  # noqa: E402
from supermodel import config as C  # noqa: E402

# What can change a run's result is committed with it; other uncommitted files are ignored.
RESULT_INPUTS = ("modeling", "utils", "supermodel.yaml", "runner/train.py", "runner/predict.py")
NEVER_DIRTY = ("eval/",)
EXIT_CRASH, EXIT_REFUSED = 1, 3


class Refused(SystemExit):
    def __init__(self, msg):
        print(f"REFUSED: {msg}", file=sys.stderr)
        super().__init__(EXIT_REFUSED)


def git(*args, check=True) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def dirty_paths() -> list[str]:
    out = git("status", "--porcelain=v1", "-uall")
    paths = []
    for line in out.splitlines():
        p = line[3:]
        if " -> " in p:
            p = p.split(" -> ", 1)[1]
        paths.append(p.strip('"'))
    return paths


def verify_integrity():
    from supermodel import integrity
    problems = integrity.verify(ROOT)
    if problems:
        from supermodel import paths
        cmd = "supermodel pin" if paths.standard(ROOT) else "sudo supermodel pin"
        raise Refused("pin/manifest verification failed; ask the modeler to re-pin "
                      f"({cmd} --reason ...):\n  " + "\n  ".join(problems))


def commit_inputs(exp_dir: Path, hypothesis: str) -> str:
    bad = [p for p in dirty_paths() if p.startswith(NEVER_DIRTY)]
    if bad:
        raise Refused("uncommitted changes in eval/: " + ", ".join(bad[:10]))
    rel = exp_dir.relative_to(ROOT)
    to_add = [p for p in RESULT_INPUTS if (ROOT / p).exists()] + \
        [str(rel / f) for f in ("config.yaml", "hypothesis.md", "protocol.yaml") if (exp_dir / f).exists()]
    git("add", "-A", "--", *to_add)
    staged = git("diff", "--cached", "--name-only").strip()
    if staged:
        git("commit", "-q", "-m", f"{exp_dir.name}: {hypothesis}"[:200], "--", *to_add)
    return git("rev-parse", "--short=7", "HEAD").strip()


def stray_paths(before: set[str], exp_dir: Path) -> list[str]:
    """Paths the worker created or changed outside its experiment folder and modeling/."""
    allowed = (exp_dir.relative_to(ROOT).as_posix() + "/", "modeling/")
    return sorted(p for p in set(dirty_paths()) - before if not p.startswith(allowed))


def verify_run(K, info: dict) -> None:
    """The kind confirms the worker used the frozen evaluation design (e.g. the frozen folds).
    A mismatch is a crash row, never a score."""
    if hasattr(K, "verify_run"):
        K.verify_run(info)


def find_experiment(exp_id: str, root: Path = ROOT) -> Path:
    exp_root = root / "experiments"
    hits = sorted(p for p in exp_root.iterdir() if p.is_dir() and (p.name == exp_id or p.name.startswith(exp_id + "-")))
    if not hits:
        raise SystemExit(f"experiment {exp_id} not found under experiments/")
    return hits[0]


def load_exp_config(exp_dir: Path) -> dict:
    return yaml.safe_load((exp_dir / "config.yaml").read_text())


def load_cfg() -> dict:
    try:
        return C.load(ROOT, complete=True)
    except C.ConfigError as exc:
        raise Refused(str(exc)) from None


def champion_info() -> dict | None:
    p = ROOT / "champion" / "champion.json"
    return json.loads(p.read_text()) if p.exists() else None


def paired_vs_best(per_unit: list[float] | None, best: dict | None, direction: str) -> dict | None:
    if not best or not per_unit:
        return None
    try:
        prev = json.loads((find_experiment(best["id"], ROOT) / "results.json").read_text())
        prim = (prev.get("metric") or {})["primary"]
        ref = prim["per_unit"] if "per_unit" in prim else prim["per_fold"]  # older results.json
    except Exception:  # noqa: BLE001
        return None
    if not ref or len(ref) != len(per_unit):
        return None
    d = [L.signed_delta(a, b, direction) for a, b in zip(per_unit, ref)]
    return {"against": best["id"], "mean_delta": float(numpy.mean(d)),
            "sd_delta": float(numpy.std(d, ddof=1)) if len(d) > 1 else 0.0, "per_fold_delta": d}


def run_worker(exp_id: str, out_dir: Path, timeout_s: float, log) -> tuple[int | None, str]:
    worker_prefix = fresh_pycache_prefix("supermodel-worker-pycache-")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPYCACHEPREFIX=worker_prefix)
    try:
        proc = subprocess.Popen([sys.executable, "-m", "runner.kind", "produce", "--config", exp_id,
                                 "--out", str(out_dir)],
                                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=timeout_s)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return proc.returncode, out
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, _ = proc.communicate()
            return None, (out or "") + f"\nKILLED: exceeded run.timeout_s={timeout_s}\n"
    finally:
        shutil.rmtree(worker_prefix, ignore_errors=True)
        # anything the worker could have written to (including run.py's own prefix) is
        # left behind: later imports here compile from source into a new prefix
        sys.pycache_prefix = fresh_pycache_prefix()


def maybe_rescore_champion(cfg_version) -> None:
    """On a new eval_version, the first run re-scores the stale champion as the reference."""
    champ = champion_info()
    rows = L.read(ROOT)
    if not champ or not champ.get("stale"):
        return
    if any(str(r["eval_version"]) == str(cfg_version) for r in rows):
        return
    from supermodel import experiments as X
    src = ROOT / "champion" / "config.yaml"
    exp_dir = X.create(ROOT, f"re-score champion {champ['experiment']} on eval v{cfg_version}",
                       parent=champ["experiment"].split("-")[0], config_path=src)
    print(f"Re-scoring the stale champion first as {exp_dir.name}")
    execute(exp_dir.name.split("-")[0], rescoring=True)


def execute(exp_id: str, rescoring: bool = False) -> int:
    cfg = load_cfg()
    verify_integrity()
    from supermodel import deps
    missing_deps = deps.refusal(cfg)
    if missing_deps:
        raise Refused(missing_deps)
    manifest = json.loads((ROOT / "eval" / "manifest.json").read_text())
    version = manifest["eval_version"]
    if not rescoring:
        maybe_rescore_champion(version)
    exp_dir = find_experiment(exp_id, ROOT)
    exp_cfg = load_exp_config(exp_dir)
    eid = exp_dir.name.split("-")[0]
    if (exp_dir / "results.json").exists():
        raise Refused(f"{exp_dir.name} already has results; create a new experiment instead")
    if any(r["id"] == eid for r in L.read(ROOT)):
        raise Refused(f"{eid} is already in the ledger")
    for p in exp_dir.rglob("*.py"):
        raise Refused(f"Python file {p.relative_to(ROOT)} in experiments/: experiments hold config only")
    hypothesis = str(exp_cfg.get("hypothesis", "")).strip().splitlines()[0] if exp_cfg.get("hypothesis") else exp_dir.name
    commit = commit_inputs(exp_dir, hypothesis)

    timeout_s = float((cfg.get("run") or {}).get("timeout_s", 3600))
    if exp_cfg.get("timeout_s"):
        timeout_s = min(timeout_s, float(exp_cfg["timeout_s"]))
    direction = C.direction(cfg)
    from runner import kind as K
    K.preload()  # everything scoring imports, loaded while only verified code has run
    before = set(dirty_paths())
    tmp = Path(tempfile.mkdtemp(prefix=f"{eid}-", dir=exp_dir))
    log_lines = [f"experiment {exp_dir.name} commit {commit} eval_version {version}"]
    t0 = time.time()
    status, error, result, info, failed_checks = None, None, None, None, None
    try:
        rc, out = run_worker(exp_dir.name, tmp, timeout_s, log_lines)
        log_lines.append(out)
        if rc is None:
            raise RuntimeError(f"timeout: run exceeded run.timeout_s={timeout_s}s and was killed")
        stray = stray_paths(before, exp_dir)
        if stray:
            raise RuntimeError("the run wrote outside its experiment folder and modeling/, so it is not scored: "
                               + ", ".join(stray[:10]))
        if rc != 0:
            err = json.loads((tmp / "error.json").read_text())["error"] if (tmp / "error.json").exists() else f"exit {rc}"
            raise RuntimeError(err)
        info = json.loads((tmp / "info.json").read_text())
        verify_run(K, info)
        result = K.score(tmp, split="dev")
        failed = next((c for c in result.get("checks") or [] if c.get("passed") is False), None)
        if failed:
            failed_checks, result = result.get("checks"), None  # a crash row carries no score
            detail = failed.get("detail")
            raise RuntimeError(f"check failed: {failed.get('name')}" + (f": {detail}" if detail else ""))
    except Exception as exc:  # noqa: BLE001 - any failure is a crash row, never a score
        status, error = "crash", f"{type(exc).__name__}: {exc}" if not isinstance(exc, RuntimeError) else str(exc)
        log_lines.append(f"CRASH: {error}")
    runtime = round(time.time() - t0, 1)

    rows = L.read(ROOT)
    best = L.current_best(rows, version, direction)
    champ = champion_info()
    k = float(cfg["keep_rule"]["k"])
    min_sd = float(cfg["keep_rule"].get("min_sd", 0.0))
    paired = noise = None
    metric = sd = d_best = d_champ = None
    if status != "crash":
        metric, sd = result["primary"]["value"], result["primary"]["std"]
        paired = paired_vs_best(result["primary"].get("per_unit"), best, direction)
        status, d_best, noise = L.compare(metric, best, direction, k, min_sd, paired=paired, new_sd=sd)
        if champ and not champ.get("stale") and str(champ.get("eval_version")) == str(version):
            d_champ = L.signed_delta(metric, float(champ["cv_metric"]["mean"]), direction)
        art = exp_dir / "artifacts"
        if art.exists():
            shutil.rmtree(art)
        tmp.rename(art)
    else:
        shutil.rmtree(tmp, ignore_errors=True)  # leave no partial artifacts behind

    model = K.model_name(exp_cfg)
    results = {
        "id": eid, "experiment": exp_dir.name, "parent": exp_cfg.get("parent"), "commit": commit,
        "hypothesis": hypothesis, "dataset": cfg.get("data") or {},
        "methodology": manifest.get("config", {}), "frozen_files": manifest.get("files", {}),
        "eval_version": version, "model": model, "status": status,
        "metric": result, "folds": (info or {}).get("folds"), "paired_vs_best": paired, "noise": noise,
        "simplification": bool(exp_cfg.get("simplification")),
        "delta_vs_best": d_best, "delta_vs_champion": d_champ, "best_at_run": best["id"] if best else None,
        "runtime_s": runtime, "error": error,
    }
    if failed_checks is not None:
        results["checks"] = failed_checks  # for diagnosis; the score itself is withheld
    (exp_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    (exp_dir / "run.log").write_text("\n".join(log_lines) + "\n")
    L.append({"id": eid, "parent": exp_cfg.get("parent") or "", "commit": commit, "eval_version": version,
              "model": model, "metric": L.fmt(metric), "metric_sd": L.fmt(sd),
              "delta_vs_best": L.fmt(d_best, signed=True), "delta_vs_champion": L.fmt(d_champ, signed=True),
              "status": status, "runtime_s": runtime, "description": hypothesis,
              "tracking_url": exp_cfg.get("tracking_url", "")}, ROOT)
    if status == "crash":
        print(f"{eid}: crash ({error})")
        return EXIT_CRASH
    note = ""
    if best is None:
        note = " (first row on this eval version: becomes the reference)"
    sd_txt = "n/a" if sd is None else f"{sd:.4f}"
    band_txt = ""
    if d_best is not None and noise:
        how = {"paired": f"paired over {noise.get('n_units')} folds/cases", "spread": f"{k:g}×sd",
               "none": "min_sd only"}.get(noise["method"], noise["method"])
        band_txt = f" (vs best {best['id']}: {d_best:+.4f}, noise band ±{noise['band']:.4f}, {how})"
    print(f"{eid}: {C.primary_name(cfg)} = {metric:.4f} ± {sd_txt} -> {status}{band_txt}{note}")
    if noise and noise["method"] == "none":
        print(f"{eid}: no noise estimate (the evaluator returned no per-unit scores or std); "
              "return per_unit from evaluate() to measure it.")
    train = ((result or {}).get("train") or {}).get(C.primary_name(cfg)) or {}
    if train.get("value") is not None:
        gap = result.get("overfit_gap")
        print(f"{eid}: train {C.primary_name(cfg)} = {train['value']:.4f}, validation {metric:.4f}"
              + ("" if gap is None else f" (train - validation gap {gap:+.4f}; larger means more overfitting)"))
    if champ and status == "better" and champ.get("experiment", "").split("-")[0] != eid:
        print(f"Note: the new best {eid} differs from the champion {champ['experiment']}; "
              f"the modeler decides whether to run `supermodel crown {eid} --reason ...`.")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python runner/run.py E###", file=sys.stderr)
        return 2
    try:
        return execute(argv[0])
    except Refused as r:
        return r.code


if __name__ == "__main__":
    sys.exit(main())
