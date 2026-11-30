"""Layer 1: the ledger writer, the best run and the noise band."""
import pytest


@pytest.fixture(scope="module")
def L(template_project):
    from runner import ledger
    return ledger


def test_first_row_is_the_reference(L):
    assert L.compare(0.7, None, "higher") == ("first", None, None)


def _paired(deltas):
    return {"against": "E001", "per_fold_delta": deltas}


@pytest.mark.parametrize("new,deltas,direction,status", [
    # consistent +0.01 on every fold: tiny band, so a gain a fold-sd rule would call noise is real
    (0.81, [0.009, 0.011, 0.010, 0.012, 0.008], "higher", "better"),
    (0.79, [-0.009, -0.011, -0.010, -0.012, -0.008], "higher", "worse"),
    # same mean gain, but the folds disagree: within noise
    (0.81, [0.08, -0.05, 0.06, -0.04, 0.0], "higher", "within_noise"),
    (0.79, [0.009, 0.011, 0.010, 0.012, 0.008], "lower", "better"),  # lower is better
])
def test_paired_noise_band(L, new, deltas, direction, status):
    got, delta, noise = L.compare(new, {"id": "E001", "metric": "0.8000"}, direction, 1.0, paired=_paired(deltas))
    assert got == status
    assert noise["method"] == "paired" and noise["n_units"] == 5 and noise["t"] == pytest.approx(2.776)
    assert delta == pytest.approx(L.signed_delta(new, 0.8, direction))


def test_paired_band_is_the_95_interval_of_the_mean_difference(L):
    deltas = [0.01, 0.03, 0.02, 0.0, 0.04]  # mean 0.02, sd 0.0158, se 0.00707
    _, _, noise = L.compare(0.82, {"id": "E001", "metric": "0.8"}, "higher", 1.0, paired=_paired(deltas))
    assert noise["se"] == pytest.approx(0.0158114 / 5 ** 0.5, rel=1e-4)
    assert noise["band"] == pytest.approx(2.776 * noise["se"], rel=1e-4)
    _, _, wider = L.compare(0.82, {"id": "E001", "metric": "0.8"}, "higher", 2.0, paired=_paired(deltas))
    assert wider["band"] == pytest.approx(2 * noise["band"])  # k scales it


def test_fold_difficulty_does_not_count_as_noise(L):
    """Both runs swing together across folds (high fold sd), but the new one is ahead on every fold."""
    status, _, _ = L.compare(0.805, {"id": "E001", "metric": "0.8"}, "higher", 1.0, new_sd=0.05,
                             paired=_paired([0.004, 0.005, 0.006, 0.005, 0.005]))
    assert status == "better"


@pytest.mark.parametrize("new,sd,status", [(0.85, 0.01, "better"), (0.805, 0.01, "within_noise"),
                                           (0.75, 0.01, "worse")])
def test_spread_fallback_without_paired_scores(L, new, sd, status):
    got, _, noise = L.compare(new, {"id": "E001", "metric": "0.8000"}, "higher", 1.0, new_sd=sd)
    assert got == status and noise["method"] == "spread"


def test_min_sd_floor_for_deterministic_methods(L):
    got, _, noise = L.compare(0.80001, {"id": "E001", "metric": "0.8"}, "higher", 1.0, min_sd=0.001)
    assert got == "within_noise" and noise["method"] == "none"
    # identical per-fold deltas (sd 0) still respect the floor
    got, _, _ = L.compare(0.80001, {"id": "E001", "metric": "0.8"}, "higher", 1.0, min_sd=0.001,
                          paired=_paired([0.00001] * 5))
    assert got == "within_noise"


def test_signed_delta(L):
    assert L.signed_delta(0.9, 0.8, "higher") == pytest.approx(0.1)
    assert L.signed_delta(0.9, 0.8, "lower") == pytest.approx(-0.1)


def test_t95_table(L):
    assert L.t95(1) == pytest.approx(12.706) and L.t95(4) == pytest.approx(2.776) and L.t95(500) == 1.96


def test_writer_and_current_best(L, tmp_path):
    (tmp_path / "experiments").mkdir()
    L.append({"id": "E001", "eval_version": 1, "metric": "0.7", "status": "first", "description": "a\tb\nc"}, tmp_path)
    L.append({"id": "E002", "eval_version": 1, "metric": "0.8", "status": "better"}, tmp_path)
    L.append({"id": "E003", "eval_version": 1, "metric": "0.9", "status": "within_noise"}, tmp_path)
    L.append({"id": "E004", "eval_version": 1, "metric": "", "status": "crash"}, tmp_path)
    L.append({"id": "E005", "eval_version": 2, "metric": "0.5", "status": "first"}, tmp_path)
    L.append({"id": "E006", "eval_version": 1, "metric": "0.9", "status": "within_noise"}, tmp_path)
    rows = L.read(tmp_path)
    assert [r["id"] for r in rows] == ["E001", "E002", "E003", "E004", "E005", "E006"]
    assert rows[0]["description"] == "a b c"  # no tabs or newlines
    # the highest score, whatever its label, and the earliest on a tie: no ratchet
    assert L.current_best(rows, 1)["id"] == "E003"
    assert L.current_best(rows, 1, "lower")["id"] == "E001"
    assert L.current_best(rows, 2)["id"] == "E005"
    assert L.current_best(rows, 3) is None
    with pytest.raises(ValueError):
        L.append({"id": "E007", "status": "great"}, tmp_path)
    with pytest.raises(ValueError):  # new rows never use the old labels
        L.append({"id": "E007", "status": "keep"}, tmp_path)
    assert L.fmt(0.12345) == "0.1235" and L.fmt(0.1, signed=True) == "+0.1000" and L.fmt(None) == ""


def test_best_ignores_old_labels(L):
    """A ledger written by an older runner: the old 'latest keep' would be E002, the best score is E003."""
    rows = [{"id": "E001", "eval_version": "1", "metric": "0.70", "status": "keep"},
            {"id": "E002", "eval_version": "1", "metric": "0.72", "status": "keep"},
            {"id": "E003", "eval_version": "1", "metric": "0.75", "status": "inconclusive"},
            {"id": "E004", "eval_version": "1", "metric": "0.71", "status": "keep"}]
    assert L.current_best(rows, 1)["id"] == "E003"
    from supermodel import memory
    assert memory.best_row(rows, 1)["id"] == "E003"
    assert memory.best_row(rows, 1, "lower")["id"] == "E001"
