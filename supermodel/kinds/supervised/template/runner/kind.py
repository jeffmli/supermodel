"""The supervised kind's runner seam. Pinned.

runner/run.py calls the same names in every kind:

    preload() -> None   # import everything score() needs, before any worker runs
    produce(exp_id, out_dir, config_file=None, inputs=None) -> info   # writes out_dir/info.json
    score(out_dir, split="dev", cases=None) -> normalized result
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
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # last: a root-level module never shadows an installed one


def preload() -> None:
    """Import what score() uses while only verified code has run in this process."""
    import pandas  # noqa: F401
    import pyarrow.parquet  # noqa: F401
    import eval.evaluate  # noqa: F401


def produce(exp_id: str, out_dir: Path, config_file: Path | None = None, inputs: Path | None = None) -> dict:
    """Fit per fold, write oof.parquet and info.json to out_dir. config_file and inputs are unused here."""
    from runner.train import train_folds
    out_dir = Path(out_dir)
    info = train_folds(exp_id, out_dir)
    (out_dir / "info.json").write_text(json.dumps(info, indent=2, default=str))
    return info


def score(out_dir: Path, split: str = "dev", cases: Path | None = None) -> dict:
    """Score out_dir/oof.parquet with eval/evaluate.py and return the normalized result."""
    import pandas as pd
    from eval.evaluate import evaluate
    oof = pd.read_parquet(Path(out_dir) / "oof.parquet")
    result = evaluate(oof, split=split, root=ROOT)
    result["primary"]["per_unit"] = result["primary"].get("per_fold")
    result["checks"] = []
    return result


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
