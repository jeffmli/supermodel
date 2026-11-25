"""Layer 1: the ledger writer and the keep rule."""
import pytest


@pytest.fixture(scope="module")
def L(template_project):
    from runner import ledger
    return ledger


def test_first_row_is_keep(L):
    assert L.decide_status(0.7, 0.01, None, "higher", 1.0) == ("keep", None)


@pytest.mark.parametrize("new,sd,direction,status", [
    (0.85, 0.01, "higher", "keep"),          # +0.05 > 1 x 0.01
    (0.805, 0.01, "higher", "inconclusive"),  # within noise
    (0.75, 0.01, "higher", "discard"),
    (0.75, 0.01, "lower", "keep"),            # lower is better
    (0.85, 0.01, "lower", "discard"),
])
def test_keep_rule(L, new, sd, direction, status):
    best = {"metric": "0.8000"}
    assert L.decide_status(new, sd, best, direction, 1.0)[0] == status


def test_simplification_within_noise_is_keep(L):
    assert L.decide_status(0.799, 0.01, {"metric": "0.8"}, "higher", 1.0, simplification=True)[0] == "keep"
    assert L.decide_status(0.70, 0.01, {"metric": "0.8"}, "higher", 1.0, simplification=True)[0] == "discard"


def test_min_sd_noise_floor_for_deterministic_models(L):
    assert L.decide_status(0.80001, 0.0, {"metric": "0.8"}, "higher", 1.0, min_sd=0.001)[0] == "inconclusive"


def test_signed_delta(L):
    assert L.signed_delta(0.9, 0.8, "higher") == pytest.approx(0.1)
    assert L.signed_delta(0.9, 0.8, "lower") == pytest.approx(-0.1)


def test_writer_and_current_best(L, tmp_path):
    (tmp_path / "experiments").mkdir()
    L.append({"id": "E001", "eval_version": 1, "metric": "0.7", "status": "keep", "description": "a\tb\nc"}, tmp_path)
    L.append({"id": "E002", "eval_version": 1, "metric": "0.8", "status": "keep"}, tmp_path)
    L.append({"id": "E003", "eval_version": 1, "metric": "0.9", "status": "inconclusive"}, tmp_path)
    L.append({"id": "E004", "eval_version": 2, "metric": "0.5", "status": "keep"}, tmp_path)
    rows = L.read(tmp_path)
    assert [r["id"] for r in rows] == ["E001", "E002", "E003", "E004"]
    assert rows[0]["description"] == "a b c"  # no tabs or newlines
    assert L.current_best(rows, 1)["id"] == "E002"
    assert L.current_best(rows, 2)["id"] == "E004"
    with pytest.raises(ValueError):
        L.append({"id": "E005", "status": "great"}, tmp_path)
    assert L.fmt(0.12345) == "0.1235" and L.fmt(0.1, signed=True) == "+0.1000" and L.fmt(None) == ""
