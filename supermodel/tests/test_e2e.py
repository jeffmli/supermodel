"""Layer 3: end-to-end on all four synthetic datasets.

init -> freeze -> pin -> E001 baseline -> fake experiments -> crown -> promote -> wrap-up,
then the spec's success criteria are checked against the outputs.
"""
import json
import os
from pathlib import Path

import pytest

from supermodel import guards
from supermodel.modeler import champion_iterations
from supermodel.testing.data import DATASETS
from supermodel.testing.project import PASSPHRASE, SPECS

SNAPSHOTS = Path(__file__).parent / "snapshots"
pytestmark = pytest.mark.parametrize("dataset", DATASETS)


@pytest.fixture
def p(e2e, dataset):
    return e2e[dataset]


def test_full_flow_completed(p, dataset):
    roles = {"baseline", "constant", "lightgbm_es", "recording", "shuffled", "malformed_values", "malformed_missing",
             "malformed_duplicates", "crashing", "leaky_step", "val_peeking", "better_by", "seed_only", "oracle"}
    assert roles <= set(p.ids)
    ids = [r["id"] for r in p.ledger()]
    assert ids == sorted(ids) and len(ids) == len(set(ids))
    assert (p.root / "champion" / "champion.json").exists()
    assert p.promote_rc in (0, 4), p.promote_output  # 0 passed, 4 failed tolerance: both are completed reads
    assert "session:" in p.git("log", "-1", "--format=%s")


def test_ledger_statuses_match_expectations(p, dataset):
    expect = {"baseline": "first", "better_by": "better", "seed_only": "within_noise", "crashing": "crash",
              "malformed_values": "crash", "malformed_missing": "crash", "malformed_duplicates": "crash",
              "shuffled": "crash", "leaky_step": "crash", "oracle": "better", "constant": "worse"}
    if dataset == "synth_classification":
        expect["slow"] = "crash"
    got = {role: p.row(role)["status"] for role in expect}
    assert got == expect
    if dataset == "synth_classification":
        assert "timeout" in p.results("slow")["error"]


def test_better_beyond_noise_band(p, dataset):
    r = p.results("better_by")
    assert r["noise"]["method"] == "paired" and float(r["delta_vs_best"]) > r["noise"]["band"]
    s = p.results("seed_only")
    assert s["noise"]["method"] == "paired" and abs(float(s["delta_vs_best"])) <= s["noise"]["band"]
    assert s["paired_vs_best"]["against"] == s["noise"]["against"] == p.ids["better_by"]


def _analytic_constant(p):
    """Recompute the ConstantEstimator score from the frozen dev split by hand."""
    return p.py("""
        import numpy as np, pandas as pd
        from eval import build_splits as bs, metrics as M
        from runner import data as D
        cfg, dev, plan = D.load_cfg(), D.load_dev(), D.load_fold_plan()
        task, target = cfg['task']['type'], cfg['task']['target']
        vals = []
        for k in range(plan['n_folds']):
            tr = dev[bs.training_mask(dev, plan, k)]
            va = dev[dev['fold'] == k]
            y = va[target].to_numpy(dtype=float)
            const = np.full(len(va), tr[target].mean())
            if task == 'classification':
                vals.append(M.roc_auc(y, const))
            elif task == 'regression':
                vals.append(float(np.sqrt(np.mean((y - const) ** 2))))
            elif task == 'ranking':
                vals.append(M.ndcg(y, const, groups=va['query_id'].to_numpy(), row_ids=va['row_id'].to_numpy(), k=10))
            else:
                vals.append(float(np.abs(y - const).sum() / np.abs(y).sum()))
        print(json.dumps({'value': float(np.mean(vals)), 'y_std': float(dev[dev['fold'] >= 0][target].std(ddof=0))}))
    """)


def test_constant_matches_analytic_baseline(p, dataset):
    got = p.results("constant")["metric"]["primary"]["value"]
    a = _analytic_constant(p)
    assert got == pytest.approx(a["value"], abs=1e-9)
    if dataset == "synth_classification":
        assert got == pytest.approx(0.5)
    if dataset == "synth_regression":
        assert got == pytest.approx(a["y_std"], rel=0.05)  # RMSE = std(y) within tolerance


def test_oracle_near_perfect_and_shuffled_rejected(p, dataset):
    v = p.results("oracle")["metric"]["primary"]["value"]
    assert v >= 0.999 if SPECS[dataset]["metric"]["direction"] == "higher" else v <= 1e-9
    res = p.results("shuffled")
    assert res["status"] == "crash" and "index" in res["error"]
    assert res["metric"] is None  # rejected before scoring


def test_crashes_leave_no_partial_artifacts(p, dataset):
    for role in ("shuffled", "crashing", "malformed_values", "malformed_missing", "leaky_step") + \
            (("slow",) if dataset == "synth_classification" else ()):
        d = p.exp_dir(role)
        assert not (d / "artifacts").exists()
        assert not [x for x in d.iterdir() if x.is_dir()], f"leftover dirs in {d.name}"
    assert p.git("status", "--porcelain", "--", "runner", "eval", "modeling", "supermodel.yaml").strip() == ""


def test_val_peeking_scores_at_chance(p, dataset):
    vp = p.results("val_peeking")["metric"]["primary"]["value"]
    const = p.results("constant")["metric"]["primary"]["value"]
    assert vp == pytest.approx(const, abs=1e-9)
    if dataset == "synth_classification":
        assert vp == pytest.approx(0.5)


def test_no_validation_or_holdout_row_reaches_fit(p, dataset):
    """RecordingStep (fit rows) and RecordingEstimator (early-stopping eval set), every fold."""
    out = p.py(f"""
        import io, pandas as pd
        from modeling import registry; registry.load_all()
        from modeling.base import ModelClass
        from eval import build_splits as bs
        from runner import data as D
        from supermodel.modeler import load_holdout
        from supermodel.experiments import find
        dev, plan = D.load_dev(), D.load_fold_plan()
        hold_X, _ = load_holdout(__import__('pathlib').Path('.'), {PASSPHRASE!r})
        holdout = set(hold_X['row_id'])
        art = find('.', {p.ids['recording']!r}) / 'artifacts'
        res = []
        for k in range(plan['n_folds']):
            m = ModelClass.load(art / f'fold{{k}}')
            train = set(dev.loc[bs.training_mask(dev, plan, k), 'row_id'])
            val = set(dev.loc[dev['fold'] == k, 'row_id'])
            fit_ids = set(m.steps_[0].fit_row_ids_)
            ev = set(m.es_record_['eval_row_ids'])
            res.append(dict(fit_val=len(fit_ids & val), fit_hold=len(fit_ids & holdout), fit_in_train=fit_ids <= train,
                            ev_val=len(ev & val), ev_hold=len(ev & holdout), ev_in_train=ev <= train, n_ev=len(ev)))
        print(json.dumps(res))
    """)
    assert len(out) == SPECS[dataset]["split"]["n_folds"]
    for f in out:
        assert f == {**f, "fit_val": 0, "fit_hold": 0, "fit_in_train": True, "ev_val": 0, "ev_hold": 0, "ev_in_train": True}
        assert f["n_ev"] > 0


def test_group_policies_never_share_groups(p, dataset):
    s = json.loads((p.root / "eval" / "manifest.json").read_text())["summary"]
    if SPECS[dataset]["split"]["policy"] in ("group", "stratified_group"):
        assert s["groups_dev_and_holdout"] == 0
        assert s["groups_in_multiple_val_folds"] == 0
        gc = SPECS[dataset]["split"]["group_col"]
        out = p.py(f"""
            import pandas as pd
            from supermodel.modeler import load_holdout
            dev = pd.read_parquet('eval/splits/dev.parquet')
            X, _ = load_holdout(__import__('pathlib').Path('.'), {PASSPHRASE!r})
            print(json.dumps([len(set(dev[{gc!r}]) & set(X[{gc!r}])),
                              int((dev.groupby({gc!r})['fold'].nunique() > 1).sum())]))
        """)
        assert out == [0, 0]


def test_champion_iterations_and_reload(p, dataset):
    ch = json.loads((p.root / "champion" / "champion.json").read_text())
    assert ch["experiment"].startswith(p.ids["better_by"])
    folds = p.results("better_by")["folds"]
    assert all(f["best_iteration"] is not None for f in folds)  # per-fold best_iteration recorded
    expected = champion_iterations([f["best_iteration"] for f in folds], [f["n_train"] for f in folds], ch["n_dev"])
    assert ch["n_iterations"] == expected
    import numpy as np
    assert expected == round(np.median([f["best_iteration"] for f in folds]) * ch["n_dev"] /
                             np.median([f["n_train"] for f in folds]))
    out = p.py(f"""
        import pandas as pd
        from runner.predict import predict_frame
        from modeling.base import ModelClass
        from supermodel.modeler import load_holdout
        X, _ = load_holdout(__import__('pathlib').Path('.'), {PASSPHRASE!r})
        fresh = predict_frame('champion/model', X)
        stored = pd.read_parquet('champion/holdout_predictions.parquet')
        m = ModelClass.load('champion/model')
        print(json.dumps({{'equal': bool(fresh.equals(stored)), 'n_iter': m.estimator_.n_iterations_,
                          'best': m.best_iteration_}}))
    """)
    assert out == {"equal": True, "n_iter": expected, "best": expected}
    assert (p.root / "champion" / "model_card.md").exists()
    assert (p.root / "champion" / "config.yaml").read_text() == (p.exp_dir("better_by") / "config.yaml").read_text()


def test_promote_only_champion_and_reads_logged(p, dataset):
    r = p.cli("promote", p.ids["oracle"])
    assert r.returncode == 2 and "no experiment ID" in r.stderr
    ch = json.loads((p.root / "champion" / "champion.json").read_text())
    assert ch["holdout_reads"] == p.promote_calls == 1
    assert ch["holdout_result"]["value"] is not None
    decisions = (p.root / "memory" / "decisions.md").read_text()
    assert decisions.count("Holdout read #") == p.promote_calls


def test_crown_refuses_non_candidate(p, dataset):
    rc, out = p.crown(p.ids["crashing"], "crashed run")
    assert rc == 2 and "not a candidate" in out


def test_state_after_wrap_up(p, dataset):
    state = (p.root / "memory" / "state.md").read_text()
    best = p.row("oracle")
    champ = p.row("better_by")
    assert f"Best: {best['id']} — {best['metric']} ± {best['metric_sd']}" in state
    assert f"Champion: {champ['id']} — {champ['metric']}" in state
    assert "promoted" in state
    assert len(state.splitlines()) <= 40
    # a later session gets best, champion and next step injected without opening other files
    env = {k: v for k, v in p.env.items() if k.startswith("SUPERMODEL_")}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        ctx = guards.session_context(p.root)
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    assert f"Best: {best['id']}" in ctx and f"Champion: {champ['id']}" in ctx and "investigate the oracle gap" in ctx
    assert "mismatch" not in ctx


def test_ledger_reproduces_snapshot(p, dataset):
    """Same seeds -> identical ledger, excluding commit and runtime_s."""
    rows = p.ledger()
    cols = [c for c in rows[0] if c not in ("commit", "runtime_s")]
    text = "\t".join(cols) + "\n" + "".join("\t".join(r[c] for c in cols) + "\n" for r in rows)
    snap = SNAPSHOTS / f"{dataset}.tsv"
    if os.environ.get("SUPERMODEL_UPDATE_SNAPSHOTS") == "1" or not snap.exists():
        if os.environ.get("SUPERMODEL_UPDATE_SNAPSHOTS") != "1":
            pytest.fail(f"no snapshot at {snap}; run with SUPERMODEL_UPDATE_SNAPSHOTS=1 to record one")
        snap.parent.mkdir(exist_ok=True)
        snap.write_text(text)
    assert text == snap.read_text()
