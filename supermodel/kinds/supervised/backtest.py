"""Evaluate alternative splits using the project's model and evaluator."""
import json

import pandas as pd

from supermodel import config, integrity


def defaults(cfg):
    return {"split": cfg["split"], "metric": cfg["metric"], "through": None, "validation_from": None}


def prepare(method, cfg):
    from eval import metrics
    from supermodel.kinds.supervised.config import validate_sections

    method["metric"]["direction"] = metrics.resolve(method["metric"]["primary"])[1]
    for boundary in ("through", "validation_from"):
        if hasattr(method[boundary], "isoformat"):
            method[boundary] = method[boundary].isoformat()
    # The holdout reservation belongs to the project, independently of a backtest's folds.
    check = {**cfg, **{k: method[k] for k in ("split", "metric")}}
    check.pop("holdout", None)
    validate_sections(check, complete=False)
    if method["split"]["policy"] == "time" and method["validation_from"] is None:
        sp = method["split"]
        if not sp.get("time_col") or not any(sp.get(k) is not None for k in config.TIME_FOLD_BY):
            raise ValueError("A time backtest needs split.time_col and one of val_window, val_size or period_col "
                             "(or a validation_from date).")


def evaluate(root, scratch, cfg, method, model):
    from eval import build_splits as bs
    from eval.evaluate import evaluate as score
    from runner import train

    original = cfg
    cfg = {**cfg, "split": method["split"], "metric": dict(method["metric"])}
    source = root / "eval/splits/dev.parquet"
    frozen = (root / "eval/manifest.json").exists()
    if frozen:
        dev = pd.read_parquet(source)
    else:
        source = root / original["data"]["source"]
        # Reserve the project's proposed holdout before applying exploratory splits.
        dev = bs.build(bs.load_source(source), original).dev
    time_col = cfg["split"].get("time_col") or cfg["task"].get("time_col")
    if method["through"] is not None:
        if not time_col:
            raise ValueError("A through cutoff needs a time column.")
        dev = dev.loc[dev[time_col] <= bs.parse_time(method["through"], dev[time_col])].copy()
    if method["validation_from"] is not None:
        if cfg["split"]["policy"] != "time" or not time_col:
            raise ValueError("An explicit validation period requires a time split and time column.")
        t = dev[time_col]
        start = bs.parse_time(method["validation_from"], t)
        cutoff = start - bs.to_delta(cfg["split"].get("gap", 0), t)
        prior = t[t < cutoff]
        if prior.empty or not (t >= start).any():
            raise ValueError("The requested period needs both earlier training rows and validation rows.")
        train_lo = None
        if cfg["split"].get("scheme") == "sliding":
            train_lo = bs.ser_time(cutoff - bs.to_delta(cfg["split"]["min_train"], t))
        dev["fold"] = (t >= start).astype(int) - 1
        plan = dict(policy="time", time_col=time_col, n_folds=1, folds=[dict(
            train_hi=bs.ser_time(prior.max()), train_lo=train_lo,
            val_start_inclusive=bs.ser_time(start), val_hi=bs.ser_time(t.max()))])
    elif cfg["split"]["policy"] == "predefined" and cfg["split"]["fold_col"] not in dev:
        if cfg["split"] != original["split"]:
            raise ValueError("Requested predefined fold column is unavailable on development rows.")
        plan = {"policy": "predefined", "n_folds": int(dev["fold"].max()) + 1}
    else:
        dev["fold"], plan = bs.assign_folds(dev, cfg)
    horizon = cfg["split"].get("horizon")
    if horizon is not None:
        if not hasattr(bs, "forecast_blocks"):
            raise ValueError("split.horizon needs rolling-origin support that this project's frozen eval/ "
                             "predates; re-scaffold eval/ before freeze, or drop split.horizon.")
        plan["horizon"] = horizon
    if cfg["split"]["policy"] == "predefined":
        dev = dev.drop(columns=[cfg["split"]["fold_col"]], errors="ignore") if cfg["split"]["fold_col"] != "fold" else dev
    dest = scratch / "eval/splits"
    dest.mkdir(parents=True)
    dev.to_parquet(dest / "dev.parquet", index=False)
    if hasattr(bs, "save_plan"):
        bs.save_plan(plan, dest)
    else:
        (dest / "folds.json").write_text(json.dumps(plan, default=str))
    classes = (sorted(dev[cfg["task"]["target"]].dropna().unique().tolist())
               if cfg["task"]["type"] == "classification" else None)
    manifest = dict(eval_version="development", config=cfg, meta_columns=config.meta_columns(cfg), classes=classes)
    (dest.parent / "manifest.json").write_text(json.dumps(manifest))
    if hasattr(train, "fit_folds"):
        fit_folds = train.fit_folds
    else:
        # Older scaffold: use the packaged runner without replacing project files.
        from supermodel.kinds.supervised.template.runner.folds import fit_folds
    import inspect
    train_preds = []
    extra = {"train_preds": train_preds} if "train_preds" in inspect.signature(fit_folds).parameters else {}
    predictions, folds = fit_folds(cfg, model, dev, plan, **extra)
    result = score(predictions, root=scratch)
    from eval import evaluate as ev
    if hasattr(ev, "score_training_folds") and train_preds:
        train = ev.train_summary(ev.score_training_folds(pd.concat(train_preds, ignore_index=True), dev, cfg,
                                                         classes), cfg)
        if train:
            result["train"] = train
            tv, vv = (train.get(result["primary"]["name"]) or {}).get("value"), result["primary"]["value"]
            if tv is not None and vv is not None:
                result["overfit_gap"] = (tv - vv) if result.get("direction", "higher") == "higher" else (vv - tv)
    plan = {k: v for k, v in plan.items() if k != "_membership"}
    return result, dict(data_sha256=integrity.sha256_file(source), frozen_dev=frozen, fold_plan=plan,
                        folds=folds, membership=dev[["row_id", "fold"]].values.tolist())
