"""End-to-end flow for the custom kind on a revenue-breakdown toy."""
import json

import pytest


@pytest.fixture(params=["with_holdout", "no_holdout"])
def cp(custom_e2e, request):
    return custom_e2e[request.param]


def test_custom_statuses(cp):
    got = {r["id"]: r["status"] for r in cp.ledger()}
    assert got == {"E001": "keep", "E002": "keep", "E003": "crash", "E004": "crash",
                   "E005": "crash", "E006": "inconclusive"}
    assert cp.ledger()[1]["model"] == "trend"
    assert cp.results_by_id("E003")["error"].startswith("check failed: sums_to_goal")


def test_custom_crashes_leave_no_artifacts(cp):
    for eid in ("E003", "E004", "E005"):
        assert not (cp.exp_dir_by_id(eid) / "artifacts").exists()
    assert "method wrote no outputs" in cp.results_by_id("E005")["error"]
    assert "boom" in cp.results_by_id("E004")["error"]


def test_custom_flow_without_std_renders_everywhere(cp):
    assert cp.ledger()[0]["metric_sd"] == ""
    state = (cp.root / "memory" / "state.md").read_text()
    assert "Kind: custom" in state and "E002" in state
    assert "± n/a" in (cp.root / "champion" / "model_card.md").read_text()
    assert cp.cli("status").returncode == 0


def test_custom_paired_comparison(cp):
    assert cp.results_by_id("E006")["paired_vs_best"]["against"] == "E002"


def test_custom_promote(custom_e2e):
    yes, no = custom_e2e["with_holdout"], custom_e2e["no_holdout"]
    assert yes.promote_rc == 0, yes.promote_output
    ch = json.loads((yes.root / "champion" / "champion.json").read_text())
    assert ch["promoted"] and ch["holdout_reads"] == 1
    assert (yes.root / "champion" / "holdout_outputs").is_dir()
    assert no.promote_rc == 2 and "no holdout" in no.promote_output
