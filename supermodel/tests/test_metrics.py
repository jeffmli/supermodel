"""Layer 1: every metric against hand-computed values."""
import math

import numpy as np
import pytest


@pytest.fixture(scope="module")
def M(template_project):
    from eval import metrics
    return metrics


def test_roc_auc_hand(M):
    # pairs (pos, neg): (0.8>0.4) (0.8>0.2) (0.3<0.4) (0.3>0.2) -> 3/4
    assert M.roc_auc([1, 0, 1, 0], [0.8, 0.4, 0.3, 0.2]) == pytest.approx(0.75)


def test_roc_auc_ties_and_constant(M):
    assert M.roc_auc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert M.roc_auc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        M.roc_auc([1, 1], [0.1, 0.2])


def test_log_loss_hand(M):
    expected = -(math.log(0.9) + math.log(0.8)) / 2
    assert M.log_loss([1, 0], [0.9, 0.2]) == pytest.approx(expected)
    # multiclass with class indices
    assert M.log_loss([0, 2], np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])) == pytest.approx(-(math.log(0.7) + math.log(0.8)) / 2)


def test_pr_auc_hand(M):
    # ranking: pos(0.9), neg(0.8), pos(0.7): AP = (1/1 + 2/3)/2
    assert M.pr_auc([1, 0, 1], [0.9, 0.8, 0.7]) == pytest.approx((1 + 2 / 3) / 2)


def test_accuracy_macro_f1_calibration(M):
    assert M.accuracy([1, 0, 1, 0], [0.9, 0.1, 0.4, 0.6]) == pytest.approx(0.5)
    # preds [1,0,0,1] vs y [1,0,1,0]: class1 P=1/2 R=1/2 F=.5; class0 same -> .5
    assert M.macro_f1([1, 0, 1, 0], [0.9, 0.1, 0.4, 0.6]) == pytest.approx(0.5)
    # bins: 0.15 (y=0), 0.95 (y=1) -> |0.15-0| * .5 + |0.95-1| * .5
    assert M.calibration_error([0, 1], [0.15, 0.95]) == pytest.approx(0.1)


def test_regression_hand(M):
    y, p = [1.0, 2.0, 3.0], [1.0, 2.0, 5.0]
    assert M.rmse(y, p) == pytest.approx(math.sqrt(4 / 3))
    assert M.mae(y, p) == pytest.approx(2 / 3)
    assert M.r2(y, p) == pytest.approx(1 - 4 / 2)


def test_forecasting_hand(M):
    y, p = [10.0, 20.0, 30.0], [12.0, 18.0, 33.0]
    assert M.wape(y, p) == pytest.approx(7 / 60)
    assert M.bias(y, p) == pytest.approx(3 / 60)
    # naive scale: mean |diff| of [10,20,30] = 10; MAE = 7/3
    assert M.mase(y, p, groups=[0, 0, 0], order=[0, 1, 2]) == pytest.approx((7 / 3) / 10)


def test_ndcg_hand(M):
    rel = [3, 2, 0, 1]
    score = [0.1, 0.9, 0.5, 0.3]  # order: rel 2, 0, 1, 3
    dcg = (2**2 - 1) / math.log2(2) + 0 + (2**1 - 1) / math.log2(4) + (2**3 - 1) / math.log2(5)
    idcg = (7) / math.log2(2) + 3 / math.log2(3) + 1 / math.log2(4)
    assert M.ndcg(rel, score, groups=[0, 0, 0, 0], k=10) == pytest.approx(dcg / idcg)


def test_ranking_ties_broken_by_row_id(M):
    rel = [0, 3, 0, 1]
    const = [0.5] * 4
    a = M.ndcg(rel, const, groups=[0] * 4, row_ids=[0, 1, 2, 3], k=10)
    b = M.ndcg(rel, const, groups=[0] * 4, row_ids=[0, 1, 2, 3], k=10)
    assert a == b  # deterministic
    c = M.ndcg(rel, const, groups=[0] * 4, row_ids=[3, 0, 1, 2], k=10)  # row 1 (rel 3) now ranks first
    assert c > a


def test_map_recall_hand(M):
    rel, score = [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]
    assert M.map_at(rel, score, groups=[0] * 4, k=10) == pytest.approx((1 + 2 / 3) / 2)
    assert M.recall_at(rel, score, groups=[0] * 4, k=1) == pytest.approx(0.5)


def test_resolve_and_directions_match_config(M):
    from supermodel.config import METRIC_DIRECTIONS
    fn, direction, kind = M.resolve("ndcg@5")
    assert direction == "higher" and kind == "ranking"
    for name, (_, d, _) in M.METRICS.items():
        assert METRIC_DIRECTIONS[name] == d
    with pytest.raises(KeyError):
        M.resolve("nope")
