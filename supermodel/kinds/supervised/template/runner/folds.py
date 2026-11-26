"""Shared training loop for supervised project runners."""
import importlib
import time

import pandas as pd

from runner import data as D


def fit_folds(cfg, exp_cfg, dev, plan, out_dir=None):
    """Shared fold runner for both frozen experiments and exploratory backtests."""
    from runner.train import build_model

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    task = cfg["task"]["type"]
    oof_parts, fold_info = [], []
    for k, tr_mask, va_mask in D.folds(dev, plan):
        t0 = time.time()
        tr, va = dev[tr_mask], dev[va_mask]
        if tr.empty or va.empty:
            raise ValueError(f"Fold {k} needs both training and validation rows.")
        Xtr, ytr, mtr = D.split_frame(tr, cfg)
        Xva, _, mva = D.split_frame(va, cfg, feature_cols=list(Xtr.columns), with_target=False)
        model = build_model(exp_cfg, cfg)
        model.fit(Xtr, ytr, mtr)
        if plan.get("horizon") is not None:
            # Rolling origins: each block is forecast with the actuals before its origin only.
            bs = importlib.import_module("eval.build_splits")
            pred = D.rolling_predictions(model, dev, bs.forecast_blocks(dev, plan, k), cfg, list(Xtr.columns), task)
        else:
            pred = D.prediction_frame(model, Xva, mva, task)
        pred.insert(1, "fold", k)
        oof_parts.append(pred)
        if out_dir is not None:
            model.save(out_dir / f"fold{k}")
        fold_info.append({"fold": k, "n_train": int(len(tr)), "n_val": int(len(va)),
                          "best_iteration": model.best_iteration_,
                          "inner_best_iteration": model.inner_best_iteration_,
                          "fit_s": round(time.time() - t0, 3)})
        print(f"fold {k}: n_train={len(tr)} n_val={len(va)} best_iteration={model.best_iteration_}", flush=True)
    return pd.concat(oof_parts, ignore_index=True), fold_info
