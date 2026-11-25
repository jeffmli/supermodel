"""Modeler-run commands: freeze, pin, crown, promote, unfreeze.

Each needs a real terminal (Claude's Bash tool is not one); pin, crown's re-pin and
unfreeze need sudo outside test mode; promote needs the holdout passphrase.
"""
from __future__ import annotations

import csv
import getpass
import importlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from supermodel import config as C
from supermodel import integrity, paths
from supermodel.util import git_commit_paths, git_head, log_decision, now_iso, require_terminal


def _import_project(root: Path, module: str):
    root = str(Path(root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module(module)


def _ask_passphrase(confirm: bool) -> str:
    pw = getpass.getpass("Holdout passphrase: ")
    if not pw:
        raise SystemExit("empty passphrase")
    if confirm and getpass.getpass("Repeat passphrase: ") != pw:
        raise SystemExit("passphrases do not match")
    return pw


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


def load_holdout(root: Path, passphrase: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decrypt the holdout in memory: (features+meta, row_id+target)."""
    sp = Path(root) / "eval" / "splits"
    X = pd.read_parquet(io.BytesIO(decrypt((sp / "holdout.X.age").read_bytes(), passphrase)))
    y = pd.read_parquet(io.BytesIO(decrypt((sp / "holdout.y.age").read_bytes(), passphrase)))
    return X, y


# ====================================================================== freeze
def freeze(root: Path) -> int:
    root = Path(root)
    try:
        cfg = C.validate_for_freeze(root)
    except C.ConfigError as exc:
        print(f"freeze refused: {exc}", file=sys.stderr)
        return 2
    require_terminal("freeze")
    manifest_path = root / "eval" / "manifest.json"
    if manifest_path.exists():
        print("eval/ is already frozen. To change it, run `sudo supermodel unfreeze --reason ...` first.", file=sys.stderr)
        return 2
    bs = _import_project(root, "eval.build_splits")
    src = Path(cfg["data"]["source"])
    src = src if src.is_absolute() else root / src
    df = bs.load_source(src)
    try:
        res = bs.build(df, cfg)
        bs.check(res, cfg)
    except bs.SplitError as exc:
        print(f"freeze refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(res.summary, indent=2, default=str))
    ans = input("Review the summary above. Type 'freeze' to freeze the evaluation design: ").strip()
    if ans != "freeze":
        print("Not frozen.")
        return 1
    passphrase = _ask_passphrase(confirm=True)
    write_frozen(root, cfg, res, passphrase)
    print(f"Next, in this terminal: sudo supermodel pin --reason \"initial freeze\"")
    return 0


def write_frozen(root: Path, cfg: dict, res, passphrase: str) -> dict:
    """Write splits, the encrypted holdout and the manifest (after the modeler confirmed)."""
    manifest_path = root / "eval" / "manifest.json"
    target = cfg["task"]["target"]
    splits = root / "eval" / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    res.dev.to_parquet(splits / "dev.parquet", index=False)
    (splits / "folds.json").write_text(json.dumps(res.fold_plan, indent=2, default=str))
    hold_X = res.holdout.drop(columns=[target])
    hold_y = res.holdout[["row_id", target]]
    # Encrypted straight from memory: the plaintext holdout never touches disk.
    (splits / "holdout.X.age").write_bytes(_encrypt(_parquet_bytes(hold_X), passphrase))
    (splits / "holdout.y.age").write_bytes(_encrypt(_parquet_bytes(hold_y), passphrase))

    version_file = root / "eval" / ".next_version"
    version = int(version_file.read_text().strip()) if version_file.exists() else 1
    if version_file.exists():
        version_file.unlink()
    classes = None
    if cfg["task"]["type"] == "classification":
        vals = pd.unique(pd.concat([res.dev[target], res.holdout[target]]))
        classes = [v.item() if hasattr(v, "item") else v for v in sorted(vals, key=lambda v: (str(type(v)), v))]
    hashed = ["eval/splits/dev.parquet", "eval/splits/folds.json", "eval/splits/holdout.X.age",
              "eval/splits/holdout.y.age", "eval/metrics.py", "eval/evaluate.py", "eval/build_splits.py"]
    manifest = {
        "eval_version": version,
        "frozen_at": now_iso(),
        "git_commit": git_head(root),
        "files": {rel: integrity.sha256_file(root / rel) for rel in hashed},
        "row_counts": {"dev": len(res.dev), "holdout": len(res.holdout),
                       "dev_with_validation_fold": int((res.dev["fold"] >= 0).sum())},
        "config": {s: cfg.get(s) for s in C.PINNED_SECTIONS},
        "config_section_hashes": C.section_hashes(cfg),
        "meta_columns": C.meta_columns(cfg),
        "feature_columns": C.feature_columns([c for c in res.dev.columns if c != "fold"], cfg),
        "classes": classes,
        "summary": res.summary,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    spec = root / "eval" / "spec.md"
    with spec.open("a") as f:
        f.write(f"\n## Frozen split (eval v{version}, {manifest['frozen_at']})\n"
                f"- split: `{C.canonical(cfg['split'])}`\n- holdout: `{C.canonical(cfg['holdout'])}`\n"
                f"- metric: `{C.canonical(cfg['metric'])}`\n"
                f"- dev rows {len(res.dev)}, holdout rows {len(res.holdout)} (holdout encrypted with age)\n")
    log_decision(root, f"Froze eval v{version}",
                 f"Policy {cfg['split']['policy']}, holdout {cfg['holdout']['method']}, metric {cfg['metric']['primary']}. "
                 f"Dev {len(res.dev)} rows, holdout {len(res.holdout)} rows.")
    git_commit_paths(root, f"freeze: eval v{version}", ["eval", "supermodel.yaml", "memory/decisions.md"])
    print(f"Frozen eval v{version}.")
    return manifest


# ====================================================================== pin
def _require_root(command: str):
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
    _require_root("pin")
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


def repin(root: Path, reason: str) -> int:
    """Re-pin after crown/promote. Escalates with sudo outside test mode."""
    if paths.test_mode() or paths.is_root():
        return pin(root, reason)
    print("Re-pinning requires sudo:")
    return subprocess.call(["sudo", sys.executable, "-m", "supermodel.cli", "pin", "--reason", reason], cwd=root)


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


def champion_iterations(fold_best: list, fold_n_train: list, n_dev: int) -> int | None:
    """Median per-fold best_iteration, scaled for the larger (all-dev) training set."""
    vals = [b for b in fold_best if b is not None]
    if not vals:
        return None
    return max(1, int(round(float(np.median(vals)) * n_dev / float(np.median(fold_n_train)))))


def crown(root: Path, exp_id: str, reason: str) -> int:
    root = Path(root)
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
    if row["status"] != "keep" or str(row["eval_version"]) != str(version):
        print(f"crown refused: {eid} is not a candidate (needs status keep on eval v{version}; "
              f"it is {row['status']} on v{row['eval_version']})", file=sys.stderr)
        return 2
    exp_dir = _find_exp(root, eid)
    results = json.loads((exp_dir / "results.json").read_text())
    folds = results["folds"]
    n_dev = int(manifest["row_counts"]["dev"])
    fold_best = [f.get("best_iteration") for f in folds]
    n_iter = champion_iterations(fold_best, [f["n_train"] for f in folds], n_dev)
    champ_dir = root / "champion"
    staging = root / ".champion_staging"
    shutil.rmtree(staging, ignore_errors=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "runner.train", "--config", exp_dir.name, "--all", "--out", str(staging / "model")]
    if n_iter is not None:
        cmd += ["--n-iterations", str(n_iter)]
    r = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout + r.stderr, file=sys.stderr)
        shutil.rmtree(staging, ignore_errors=True)
        return 1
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
    if (champ_dir / "model").exists():
        shutil.rmtree(champ_dir / "model")
    shutil.move(str(staging / "model"), str(champ_dir / "model"))
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copy(exp_dir / "config.yaml", champ_dir / "config.yaml")
    prim = results["metric"]["primary"]
    champion = {
        "experiment": exp_dir.name, "commit": results["commit"], "eval_version": version,
        "cv_metric": {"name": prim["name"], "mean": prim["value"], "sd": prim["std"]},
        "fold_best_iteration": fold_best, "fold_n_train": [f["n_train"] for f in folds],
        "n_dev": n_dev, "n_iterations": n_iter, "crowned_at": now_iso(), "reason": reason,
        "holdout_reads": 0, "holdout_result": None, "promoted": False, "stale": False,
    }
    (champ_dir / "champion.json").write_text(json.dumps(champion, indent=2))
    cfg = C.load(root)
    (champ_dir / "model_card.md").write_text(_model_card(champion, exp_dir, cfg))
    for stale in ("holdout_predictions.parquet",):
        if (champ_dir / stale).exists():
            (champ_dir / stale).unlink()
    log_decision(root, f"Crowned {exp_dir.name} as champion",
                 f"Reason: {reason}\nCV {prim['name']} {prim['value']:.4f} ± {prim['std']:.4f}; "
                 f"final refit n_iterations={n_iter}." + (f" Replaces {prev['experiment']}." if prev else ""))
    git_commit_paths(root, f"crown: {exp_dir.name}", ["champion", "memory/decisions.md"])
    print(f"Crowned {exp_dir.name} (n_iterations={n_iter}). Review champion/model_card.md.")
    return repin(root, f"crown {exp_dir.name}")


def _model_card(ch: dict, exp_dir: Path, cfg: dict) -> str:
    exp_cfg = (exp_dir / "config.yaml").read_text()
    return f"""# Model card: {ch['experiment']}

Draft written by `supermodel crown`; Claude fills in the narrative sections and the modeler reviews.

## What it is
- Task: {cfg['task']['type']}, target `{cfg['task']['target']}`
- CV {ch['cv_metric']['name']}: {ch['cv_metric']['mean']:.4f} ± {ch['cv_metric']['sd']:.4f} (eval v{ch['eval_version']})
- Refit on all {ch['n_dev']} dev rows with n_iterations={ch['n_iterations']}
- Crowned {ch['crowned_at']}: {ch['reason']}

## Config
```yaml
{exp_cfg.rstrip()}
```

## Features
TODO

## Known weaknesses
TODO

## Calibration notes
TODO
"""


# ====================================================================== promote
def promote(root: Path, args: list[str]) -> int:
    root = Path(root)
    if args:
        print("promote takes no experiment ID: it only ever scores the current champion. "
              "To promote a different model, the modeler crowns it first.", file=sys.stderr)
        return 2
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
    passphrase = _ask_passphrase(confirm=False)
    try:
        hold_X, hold_y = load_holdout(root, passphrase)
    except Exception:  # noqa: BLE001
        print("promote refused: wrong passphrase or corrupt holdout.", file=sys.stderr)
        return 2
    # The child process sees only the holdout features; the target stays in this process.
    meta_cols = [c for c in manifest["meta_columns"] if c in hold_X.columns]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-m", "runner.predict", "--model", "champion/model", "--stdin",
                        "--meta-cols", ",".join(meta_cols)],
                       cwd=root, input=_parquet_bytes(hold_X), capture_output=True, env=env)
    if r.returncode != 0:
        print("champion prediction failed:\n" + r.stderr.decode(), file=sys.stderr)
        return 1
    preds = pd.read_parquet(io.BytesIO(r.stdout))
    ev = _import_project(root, "eval.evaluate")
    truth = hold_y.merge(hold_X[["row_id"] + [c for c in meta_cols if c != "row_id"]], on="row_id")
    result = ev.evaluate(preds, split="holdout", y_true=truth, root=root)
    score = result["primary"]["value"]
    cv = float(champ["cv_metric"]["mean"])
    tol = float(cfg["promote"]["tolerance"])
    direction = cfg["metric"]["direction"]
    shortfall = (cv - score) if direction == "higher" else (score - cv)
    passed = shortfall <= tol
    champ["holdout_reads"] = int(champ.get("holdout_reads", 0)) + 1
    champ["holdout_result"] = {"value": score, "cv_mean": cv, "tolerance": tol, "passed": passed,
                               "read_at": now_iso(), "secondary": {k: v["value"] for k, v in result["secondary"].items()}}
    champ["promoted"] = bool(passed)
    champ_path.write_text(json.dumps(champ, indent=2))
    preds.to_parquet(root / "champion" / "holdout_predictions.parquet", index=False)
    n = champ["holdout_reads"]
    log_decision(root, f"Holdout read #{n}: promote {champ['experiment']}",
                 f"Holdout {result['primary']['name']} {score:.4f} vs CV {cv:.4f} (tolerance {tol}): "
                 f"{'PASSED' if passed else 'FAILED'}. The holdout confirms; it never chooses.")
    git_commit_paths(root, f"promote: {champ['experiment']} ({'passed' if passed else 'failed'})",
                     ["champion", "memory/decisions.md"])
    print(f"Holdout {result['primary']['name']} = {score:.4f} (CV {cv:.4f}, tolerance {tol}): "
          f"{'PASSED — promoted' if passed else 'FAILED — champion stays unpromoted'}")
    max_reads = int(cfg["promote"]["max_holdout_reads"])
    if n > max_reads:
        print(f"WARNING: the holdout has been read {n} times (max_holdout_reads={max_reads}); it is wearing out.")
    rc = repin(root, f"promote {champ['experiment']} (holdout read #{n})")
    return rc if rc else (0 if passed else 4)


# ====================================================================== unfreeze
def unfreeze(root: Path, reason: str) -> int:
    root = Path(root)
    require_terminal("unfreeze")
    _require_root("unfreeze")
    mp = root / "eval" / "manifest.json"
    if not mp.exists():
        print("eval/ is not frozen.", file=sys.stderr)
        return 2
    version = int(json.loads(mp.read_text())["eval_version"])
    ev = root / "eval"
    if paths.is_root():
        owner = os.environ.get("SUDO_UID")
        if owner:
            subprocess.run(["chown", "-R", owner, str(ev)], check=True)
    _make_writable(ev)
    splits = ev / "splits"
    for p in splits.glob("*"):
        p.unlink()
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
    print(f"Unfroze eval v{version}. Edit supermodel.yaml if needed, then `supermodel freeze` and "
          f"`sudo supermodel pin --reason ...`.")
    return 0
