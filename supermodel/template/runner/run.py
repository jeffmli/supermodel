"""Run one experiment end to end. Pinned.

    python runner/run.py E014

1. verify the pin and manifest (refuse on any mismatch)
2. refuse if the tree is dirty outside experiments/, modeling/, eda/, memory/;
   commit code changes and the experiment's config so the row maps to a commit
3. train per fold on training rows only (in a subprocess, under run.timeout_s)
4. predict out-of-fold, score with eval/evaluate.py
5. write results.json and run.log, append the ledger row (status from the keep rule)
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from runner import data as D  # noqa: E402
from runner import ledger as L  # noqa: E402

ALLOWED_DIRTY = ("experiments/", "modeling/", "eda/", "memory/")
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
        raise Refused("pin/manifest verification failed; ask the modeler to re-pin "
                      "(sudo supermodel pin --reason ...):\n  " + "\n  ".join(problems))


def commit_inputs(exp_dir: Path, hypothesis: str) -> str:
    bad = [p for p in dirty_paths() if not p.startswith(ALLOWED_DIRTY)]
    if bad:
        raise Refused("uncommitted changes outside experiments/, modeling/, eda/ and memory/: " + ", ".join(bad[:10]))
    rel = exp_dir.relative_to(ROOT)
    to_add = ["modeling"] + [str(rel / f) for f in ("config.yaml", "hypothesis.md") if (exp_dir / f).exists()]
    git("add", "-A", "--", *to_add)
    staged = git("diff", "--cached", "--name-only").strip()
    if staged:
        git("commit", "-q", "-m", f"{exp_dir.name}: {hypothesis}"[:200], "--", *to_add)
    return git("rev-parse", "--short=7", "HEAD").strip()


def champion_info() -> dict | None:
    p = ROOT / "champion" / "champion.json"
    return json.loads(p.read_text()) if p.exists() else None


def paired_vs_best(per_fold: list[float], best: dict | None, direction: str) -> dict | None:
    if not best:
        return None
    from runner.train import find_experiment
    try:
        prev = json.loads((find_experiment(best["id"], ROOT) / "results.json").read_text())
        ref = prev["metric"]["primary"]["per_fold"]
    except Exception:  # noqa: BLE001
        return None
    if not ref or len(ref) != len(per_fold):
        return None
    import numpy as np
    d = [L.signed_delta(a, b, direction) for a, b in zip(per_fold, ref)]
    return {"against": best["id"], "mean_delta": float(np.mean(d)),
            "sd_delta": float(np.std(d, ddof=1)) if len(d) > 1 else 0.0, "per_fold_delta": d}


def run_worker(exp_id: str, out_dir: Path, timeout_s: float, log) -> tuple[int | None, str]:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.Popen([sys.executable, "-m", "runner.train", "--config", exp_id, "--folds", "--out", str(out_dir)],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                            start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        return proc.returncode, out
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, _ = proc.communicate()
        return None, (out or "") + f"\nKILLED: exceeded run.timeout_s={timeout_s}\n"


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
    from runner.train import find_experiment, load_exp_config
    verify_integrity()
    cfg = D.load_cfg(ROOT)
    manifest = D.load_manifest(ROOT)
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
    direction = cfg["metric"]["direction"]
    tmp = Path(tempfile.mkdtemp(prefix=f"{eid}-", dir=exp_dir))
    log_lines = [f"experiment {exp_dir.name} commit {commit} eval_version {version}"]
    t0 = time.time()
    status, error, result, info = None, None, None, None
    try:
        rc, out = run_worker(exp_dir.name, tmp, timeout_s, log_lines)
        log_lines.append(out)
        if rc is None:
            raise RuntimeError(f"timeout: run exceeded run.timeout_s={timeout_s}s and was killed")
        if rc != 0:
            err = json.loads((tmp / "error.json").read_text())["error"] if (tmp / "error.json").exists() else f"exit {rc}"
            raise RuntimeError(err)
        info = json.loads((tmp / "fold_info.json").read_text())
        oof = pd.read_parquet(tmp / "oof.parquet")
        from eval.evaluate import evaluate
        result = evaluate(oof, split="dev", root=ROOT)
    except Exception as exc:  # noqa: BLE001 - any failure is a crash row, never a score
        status, error = "crash", f"{type(exc).__name__}: {exc}" if not isinstance(exc, RuntimeError) else str(exc)
        log_lines.append(f"CRASH: {error}")
    runtime = round(time.time() - t0, 1)

    rows = L.read(ROOT)
    best = L.current_best(rows, version)
    champ = champion_info()
    k = float(cfg["keep_rule"]["k"])
    min_sd = float(cfg["keep_rule"].get("min_sd", 0.0))
    paired = None
    metric = sd = d_best = d_champ = None
    if status != "crash":
        metric, sd = result["primary"]["value"], result["primary"]["std"]
        status, d_best = L.decide_status(metric, sd, best, direction, k, min_sd, bool(exp_cfg.get("simplification")))
        paired = paired_vs_best(result["primary"]["per_fold"], best, direction)
        if champ and not champ.get("stale") and str(champ.get("eval_version")) == str(version):
            d_champ = L.signed_delta(metric, float(champ["cv_metric"]["mean"]), direction)
        art = exp_dir / "artifacts"
        if art.exists():
            shutil.rmtree(art)
        tmp.rename(art)
    else:
        shutil.rmtree(tmp, ignore_errors=True)  # leave no partial artifacts behind

    results = {
        "id": eid, "experiment": exp_dir.name, "parent": exp_cfg.get("parent"), "commit": commit,
        "eval_version": version, "model": exp_cfg["estimator"]["name"], "status": status,
        "metric": result, "folds": (info or {}).get("folds"), "paired_vs_best": paired,
        "delta_vs_best": d_best, "delta_vs_champion": d_champ, "best_at_run": best["id"] if best else None,
        "runtime_s": runtime, "error": error,
    }
    (exp_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    (exp_dir / "run.log").write_text("\n".join(log_lines) + "\n")
    L.append({"id": eid, "parent": exp_cfg.get("parent") or "", "commit": commit, "eval_version": version,
              "model": exp_cfg["estimator"]["name"], "metric": L.fmt(metric), "metric_sd": L.fmt(sd),
              "delta_vs_best": L.fmt(d_best, signed=True), "delta_vs_champion": L.fmt(d_champ, signed=True),
              "status": status, "runtime_s": runtime, "description": hypothesis,
              "tracking_url": exp_cfg.get("tracking_url", "")}, ROOT)
    if status == "crash":
        print(f"{eid}: crash ({error})")
        return EXIT_CRASH
    note = ""
    if best is None:
        note = " (first row on this eval version: becomes the reference)"
    print(f"{eid}: {cfg['metric']['primary']} = {metric:.4f} ± {sd:.4f} -> {status}"
          f"{'' if d_best is None else f' (delta vs best {d_best:+.4f}, noise band {k}×sd)'}{note}")
    if champ and status == "keep" and champ.get("experiment", "").split("-")[0] != eid:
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
