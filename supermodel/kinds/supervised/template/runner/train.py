"""Build a model class from an experiment config and fit it.

    python -m runner.train --config E014 --folds --out DIR      # per-fold fits + OOF predictions
    python -m runner.train --config E014 --all --n-iterations N --out DIR   # fit_fixed on all dev rows

Only ModelClass.fit / fit_fixed / predict / predict_proba / save are called here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from supermodel.project_imports import project_on_path

project_on_path(ROOT)

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from runner import data as D  # noqa: E402


def find_experiment(exp_id: str, root: Path = ROOT) -> Path:
    exp_root = root / "experiments"
    hits = sorted(p for p in exp_root.iterdir() if p.is_dir() and (p.name == exp_id or p.name.startswith(exp_id + "-")))
    if not hits:
        raise SystemExit(f"experiment {exp_id} not found under experiments/")
    return hits[0]


def load_exp_config(exp_dir: Path) -> dict:
    return yaml.safe_load((exp_dir / "config.yaml").read_text())


def build_model(exp_cfg: dict, cfg: dict):
    from modeling import registry
    seed = exp_cfg.get("seed", 0)
    return registry.build(exp_cfg, task_type=cfg["task"]["type"], inner_split=D.inner_split_spec(cfg, seed))


def train_folds(exp_id: str, out_dir: Path, root: Path = ROOT) -> dict:
    cfg = D.load_cfg(root)
    exp_dir = find_experiment(exp_id, root)
    exp_cfg = load_exp_config(exp_dir)
    dev = D.load_dev(root)
    plan = D.load_fold_plan(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    task = cfg["task"]["type"]
    oof_parts, fold_info = [], []
    for k, tr_mask, va_mask in D.folds(dev, plan):
        t0 = time.time()
        tr, va = dev[tr_mask], dev[va_mask]
        Xtr, ytr, mtr = D.split_frame(tr, cfg)
        Xva, _, mva = D.split_frame(va, cfg, feature_cols=list(Xtr.columns), with_target=False)
        model = build_model(exp_cfg, cfg)
        model.fit(Xtr, ytr, mtr)
        pred = D.prediction_frame(model, Xva, mva, task)
        pred.insert(1, "fold", k)
        oof_parts.append(pred)
        model.save(out_dir / f"fold{k}")
        fold_info.append({"fold": k, "n_train": int(len(tr)), "n_val": int(len(va)),
                          "best_iteration": model.best_iteration_,
                          "inner_best_iteration": model.inner_best_iteration_,
                          "fit_s": round(time.time() - t0, 3)})
        print(f"fold {k}: n_train={len(tr)} n_val={len(va)} best_iteration={model.best_iteration_}", flush=True)
    oof = pd.concat(oof_parts, ignore_index=True)
    oof.to_parquet(out_dir / "oof.parquet", index=False)
    info = {"experiment": exp_dir.name, "folds": fold_info, "model": exp_cfg["estimator"]["name"]}
    (out_dir / "fold_info.json").write_text(json.dumps(info, indent=2, default=str))
    return info


def train_all(exp_id: str, out_dir: Path, n_iterations, root: Path = ROOT) -> dict:
    cfg = D.load_cfg(root)
    exp_cfg = load_exp_config(find_experiment(exp_id, root))
    dev = D.load_dev(root)
    X, y, meta = D.split_frame(dev, cfg)
    model = build_model(exp_cfg, cfg)
    model.fit_fixed(X, y, meta, n_iterations)
    model.save(out_dir)
    return {"n_dev": int(len(dev)), "n_iterations": n_iterations}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="experiment id, e.g. E014")
    ap.add_argument("--folds", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--n-iterations", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    try:
        if a.all:
            info = train_all(a.config, out, a.n_iterations)
        else:
            info = train_folds(a.config, out)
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
