"""The supervised kind's runner seam. Pinned.

runner/run.py calls the same names in every kind:

    preload() -> None   # import everything score() needs, before any worker runs
    produce(exp_id, out_dir, config_file=None, inputs=None) -> info   # writes out_dir/info.json
    score(out_dir, split="dev", cases=None) -> normalized result
    verify_run(info) -> None   # optional: raise if the worker did not use the frozen design
    model_name(exp_cfg) -> str

    python -m runner.kind produce --config E014 --out DIR [--config-file PATH] [--inputs PATH]

Supervised: produce fits per fold and writes out-of-fold predictions (runner.train),
score runs eval/evaluate.py on them, model_name is the estimator name.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from supermodel.project_imports import project_on_path

project_on_path(ROOT)


def preload() -> None:
    """Import what score() uses while only verified code has run in this process."""
    import pandas  # noqa: F401
    import pyarrow.parquet  # noqa: F401
    import eval.evaluate  # noqa: F401
    import eval.build_splits  # noqa: F401  (verify_run uses it after the worker; never load it fresh then)


def produce(exp_id: str, out_dir: Path, config_file: Path | None = None, inputs: Path | None = None) -> dict:
    """Fit per fold, write oof.parquet and info.json to out_dir. config_file and inputs are unused here."""
    from runner.train import train_folds
    out_dir = Path(out_dir)
    info = train_folds(exp_id, out_dir)
    (out_dir / "info.json").write_text(json.dumps(info, indent=2, default=str))
    return info


def verify_run(info: dict) -> None:
    """The folds the worker trained on are the frozen ones, checked by the frozen eval/build_splits.py."""
    import importlib
    bs = importlib.import_module("eval.build_splits")
    if hasattr(bs, "verify_fold_info"):
        try:
            bs.verify_fold_info(ROOT, (info or {}).get("folds"))
        except bs.SplitError as exc:
            raise RuntimeError(str(exc)) from None


def score(out_dir: Path, split: str = "dev", cases: Path | None = None) -> dict:
    """Score out_dir/oof.parquet with eval/evaluate.py and return the normalized result."""
    import pandas as pd
    from eval.evaluate import evaluate
    oof = pd.read_parquet(Path(out_dir) / "oof.parquet")
    result = evaluate(oof, split=split, root=ROOT)
    result["primary"]["per_unit"] = result["primary"].get("per_fold")
    add_train_scores(result, Path(out_dir))
    result["checks"] = []
    return result


def add_train_scores(result: dict, out_dir: Path) -> None:
    """Train scores beside validation: result["train"][metric] and result["overfit_gap"] for the primary."""
    import eval.evaluate as ev
    path = out_dir / "train_oof.parquet"
    if not hasattr(ev, "score_training_folds") or not path.exists():
        return
    import pandas as pd

    from supermodel import config as C
    cfg = C.load(ROOT, complete=True)
    manifest = json.loads((ROOT / "eval" / "manifest.json").read_text())
    dev = pd.read_parquet(ROOT / "eval" / "splits" / "dev.parquet")
    train = ev.train_summary(ev.score_training_folds(pd.read_parquet(path), dev, cfg, manifest.get("classes")), cfg)
    if not train:
        return
    result["train"] = train
    name, val = result["primary"]["name"], result["primary"]["value"]
    tv = (train.get(name) or {}).get("value")
    if tv is not None and val is not None:
        result["overfit_gap"] = (tv - val) if result.get("direction", "higher") == "higher" else (val - tv)


def model_name(exp_cfg: dict) -> str:
    return exp_cfg["estimator"]["name"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m runner.kind")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("produce")
    pr.add_argument("--config", required=True, help="experiment id, e.g. E014")
    pr.add_argument("--out", required=True)
    pr.add_argument("--config-file", default=None)
    pr.add_argument("--inputs", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out)
    try:
        info = produce(a.config, out,
                       Path(a.config_file) if a.config_file else None,
                       Path(a.inputs) if a.inputs else None)
    except Exception as exc:  # noqa: BLE001
        out.mkdir(parents=True, exist_ok=True)
        (out / "error.json").write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}",
                                                    "traceback": traceback.format_exc()}))
        traceback.print_exc()
        return 1
    print(json.dumps(info, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
