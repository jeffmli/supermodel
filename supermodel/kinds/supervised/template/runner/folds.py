"""Shared training loop for supervised project runners."""
import importlib
import time

import pandas as pd

from runner import data as D


def fit_folds(cfg, exp_cfg, dev, plan, out_dir=None, train_preds=None):
    """Shared fold runner for both frozen experiments and exploratory backtests. With a `train_preds`
    list, each fold's predictions on (a sample of) its own training rows are appended to it; they are
    scored by the parent with the frozen metrics, never here (model code runs in this process)."""
    from runner.train import build_model

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    task = cfg["task"]["type"]
    oof_parts, fold_info = [], []
    bs = importlib.import_module("eval.build_splits")
    for k, tr_mask, va_mask in D.folds(dev, plan):
        t0 = time.time()
        tr, va = dev[tr_mask], dev[va_mask]
        if tr.empty or va.empty:
            raise ValueError(f"Fold {k} needs both training and validation rows.")
        if hasattr(bs, "check_fold_before_fit"):  # the frozen folds, and no future rows in training
            bs.check_fold_before_fit(dev, plan, k, tr_mask, va_mask)
        Xtr, ytr, mtr = D.split_frame(tr, cfg)
        Xva, _, mva = D.split_frame(va, cfg, feature_cols=list(Xtr.columns), with_target=False)
        model = build_model(exp_cfg, cfg)
        model.fit(Xtr, ytr, mtr)
        if plan.get("horizon") is not None:
            # Rolling origins: each block is forecast with the actuals before its origin only.
            pred = D.rolling_predictions(model, dev, bs.forecast_blocks(dev, plan, k), cfg, list(Xtr.columns), task)
        else:
            pred = D.prediction_frame(model, Xva, mva, task, quantiles=cfg["task"].get("quantiles"))
        pred.insert(1, "fold", k)
        oof_parts.append(pred)
        if train_preds is not None:
            tp = _train_predictions(model, Xtr, mtr, cfg, task)
            if tp is not None:
                tp.insert(1, "fold", k)
                train_preds.append(tp)
        if out_dir is not None:
            model.save(out_dir / f"fold{k}")
        ranges = bs.fold_ranges(dev, plan, tr_mask, va_mask) if hasattr(bs, "fold_ranges") else {}
        fold_info.append({"fold": k, "n_train": int(len(tr)), "n_val": int(len(va)), **ranges,
                          "best_iteration": model.best_iteration_,
                          "inner_best_iteration": model.inner_best_iteration_,
                          "fit_s": round(time.time() - t0, 3)})
        span = f" train {ranges['train_range'][0]}..{ranges['train_range'][1]}" if "train_range" in ranges else ""
        print(f"fold {k}: n_train={len(tr)} n_val={len(va)}{span} best_iteration={model.best_iteration_}", flush=True)
    for w in training_size_warnings(plan, fold_info):
        print(f"WARNING: {w}", flush=True)
    return pd.concat(oof_parts, ignore_index=True), fold_info


TRAIN_PRED_MAX_ROWS = 100_000


def _train_predictions(model, Xtr, mtr, cfg, task):
    """The fold model's predictions on (a fixed sample of) its own training rows, for train scores."""
    if len(Xtr) > TRAIN_PRED_MAX_ROWS:
        pick = pd.Series(range(len(Xtr))).sample(TRAIN_PRED_MAX_ROWS, random_state=0).sort_values().to_numpy()
        Xtr, mtr = Xtr.iloc[pick], mtr.iloc[pick]
    try:
        return D.prediction_frame(model, Xtr, mtr, task, quantiles=cfg["task"].get("quantiles"))
    except Exception as exc:  # noqa: BLE001 - e.g. a series model that only forecasts from history
        print(f"(no train predictions: {type(exc).__name__}: {exc})", flush=True)
        return None


def training_size_warnings(plan, fold_info):
    """Expanding ordered folds should train on more rows each fold; flag when they don't."""
    ordered = plan.get("order_by") or plan.get("policy") == "time"
    expanding = not (plan.get("split") or {}).get("train_window") and \
        all(f.get("train_lo") is None for f in plan.get("folds") or [] if plan.get("format", 1) < 2)
    sizes = [f["n_train"] for f in fold_info]
    if ordered and expanding and plan.get("train_on", "past") == "past" and any(b <= a for a, b in zip(sizes, sizes[1:])):
        return [f"training size does not grow across expanding folds ({' -> '.join(map(str, sizes))}); "
                "check that the runner is reading the frozen folds"]
    return []
