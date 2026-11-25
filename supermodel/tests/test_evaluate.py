"""Layer 1: evaluate.py validation (malformed predictions are a crash, never a score) and scoring."""
import shutil

import numpy as np
import pandas as pd
import pytest

from supermodel import kinds, modeler


def make_frozen(tmp_path, task="classification", n_classes=2):
    root = tmp_path / "proj"
    shutil.copytree(kinds.get("supervised").template_dir / "eval", root / "eval", ignore=shutil.ignore_patterns("__pycache__"))
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"g": rng.integers(0, 40, n), "x": rng.normal(size=n)})
    if task == "classification":
        df["y"] = rng.integers(0, n_classes, n)
        metric = {"primary": "roc_auc" if n_classes == 2 else "macro_f1", "aggregation": "fold_mean",
                  "direction": "higher", "secondary": ["log_loss"]}
    else:
        df["y"] = rng.normal(size=n)
        metric = {"primary": "rmse", "aggregation": "fold_mean", "direction": "lower", "secondary": ["mae"]}
    cfg = {"task": {"type": task, "target": "y", "id_cols": ["g"]}, "data": {"source": "x"},
           "split": {"policy": "group", "group_col": "g", "n_folds": 4},
           "holdout": {"method": "group", "frac": 0.2, "seed": 1}, "metric": metric,
           "keep_rule": {"k": 1.0}, "promote": {"tolerance": 0.01, "max_holdout_reads": 5}}
    from eval import build_splits as bs
    res = bs.build(df, cfg)
    bs.check(res, cfg)
    modeler.write_frozen(root, cfg, res, "pw")
    return root, res


def good_preds(res, task="classification", classes=(0, 1)):
    d = res.dev[res.dev["fold"] >= 0]
    out = pd.DataFrame({"row_id": d["row_id"].to_numpy(), "fold": d["fold"].to_numpy()})
    if task == "classification" and len(classes) > 2:
        p = np.full((len(d), len(classes)), 1 / len(classes))
        for i, c in enumerate(classes):
            out[f"proba__{c}"] = p[:, i]
    else:
        out["pred"] = 0.5 if task == "classification" else 0.0
    return out


@pytest.fixture
def frozen(template_project, tmp_path):
    return make_frozen(tmp_path)


def test_constant_scores_half_auc(frozen):
    from eval.evaluate import evaluate
    root, res = frozen
    r = evaluate(good_preds(res), root=root)
    assert r["primary"]["value"] == pytest.approx(0.5)
    assert len(r["primary"]["per_fold"]) == 4
    assert r["primary"]["std"] == pytest.approx(0.0)
    assert "log_loss" in r["secondary"]


@pytest.mark.parametrize("mutate,match", [
    (lambda p: p.assign(pred=1.5), r"\[0, 1\]"),
    (lambda p: p.assign(pred=np.nan), "NaN"),
    (lambda p: p.iloc[:-3], "missing"),
    (lambda p: pd.concat([p, p.iloc[:2]]), "duplicate"),
    (lambda p: p.assign(row_id=p["row_id"] + 100000), "unexpected"),
    (lambda p: p.drop(columns=["fold"]), "fold"),
    (lambda p: p.assign(fold=(p["fold"] + 1) % 4), "fold"),
    (lambda p: p.drop(columns=["pred"]), "missing"),
    (lambda p: p.drop(columns=["row_id"]), "row_id"),
])
def test_malformed_predictions_crash(frozen, mutate, match):
    from eval.evaluate import PredictionError, evaluate
    root, res = frozen
    with pytest.raises(PredictionError, match=match):
        evaluate(mutate(good_preds(res)), root=root)


def test_holdout_split_needs_truth(frozen):
    from eval.evaluate import PredictionError, evaluate
    root, res = frozen
    with pytest.raises(PredictionError, match="y_true"):
        evaluate(good_preds(res), split="holdout", root=root)


def test_holdout_scoring_with_decrypted_truth(frozen):
    from eval.evaluate import evaluate
    root, res = frozen
    X, y = modeler.load_holdout(root, "pw")
    assert "y" not in X.columns  # features file never contains the target
    preds = pd.DataFrame({"row_id": y["row_id"], "pred": 0.5})
    r = evaluate(preds, split="holdout", y_true=y, root=root)
    assert r["primary"]["value"] == pytest.approx(0.5)
    with pytest.raises(Exception):
        modeler.load_holdout(root, "wrong passphrase")


def test_multiclass_fixed_class_order(template_project, tmp_path):
    from eval.evaluate import PredictionError, evaluate
    root, res = make_frozen(tmp_path, n_classes=3)
    p = good_preds(res, classes=(0, 1, 2))
    evaluate(p, root=root)
    with pytest.raises(PredictionError, match="order"):
        evaluate(p[["row_id", "fold", "proba__2", "proba__1", "proba__0"]], root=root)
    bad = p.copy()
    bad["proba__0"] = 0.9
    with pytest.raises(PredictionError, match="sum to 1"):
        evaluate(bad, root=root)


def test_regression_constant_rmse(template_project, tmp_path):
    from eval.evaluate import evaluate
    root, res = make_frozen(tmp_path, task="regression")
    r = evaluate(good_preds(res, task="regression"), root=root)
    d = res.dev[res.dev["fold"] >= 0]
    expected = np.mean([np.sqrt(np.mean(d[d["fold"] == k]["y"] ** 2)) for k in range(4)])
    assert r["primary"]["value"] == pytest.approx(expected)
