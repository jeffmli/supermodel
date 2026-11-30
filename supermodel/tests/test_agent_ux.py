"""Fewer agent turns: answers the agent used to go looking for are printed where it already is.

From the 2026-11-29 CLI benchmark: the agent re-read DATA_ACCESS.md and the ledger, opened notebook
pages and images, and read Supermodel's source for the configure answers format and fold statistics.
"""
import json
import subprocess
import sys

import pytest

from supermodel import cli, eda, guards, install, look, paths, review, scaffold, splits


@pytest.fixture(scope="module")
def p(e2e):
    return e2e["synth_classification"]


# ------------------------------------------------------------------ supermodel look
def test_look_runs_on_dev_rows_only(p):
    r = p.cli("look", "how many dev rows, and is the holdout in them?",
              "--code", "n = len(df)\nprint('rows', n)\ndf['row_id'].nunique() == n")
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("look: how many dev rows")
    manifest = json.loads((p.root / "eval" / "manifest.json").read_text())
    n_dev = manifest.get("n_dev") or manifest.get("rows", {}).get("dev")
    if n_dev:
        assert f"rows {n_dev}" in r.stdout
    assert r.stdout.strip().endswith("True")


def test_look_prints_the_last_expression_and_caps_output(p):
    r = p.cli("look", "fold sizes", "--code", "df.groupby('fold').size()")
    assert r.returncode == 0 and "fold" in r.stdout
    big = p.cli("look", "everything", "--code", "'x' * 10000", "--max-chars", "500")
    assert big.returncode == 0 and "more characters cut" in big.stdout and len(big.stdout) < 800


def test_look_refuses_before_freeze_and_reports_snippet_errors(tmp_path, anchor_env, p):
    root = tmp_path / "blank"
    root.mkdir()
    scaffold.init_blank(root, project_id="b", git_init=False)
    with pytest.raises(look.LookRefused):
        look.namespace(root)
    r = p.cli("look", "oops", "--code", "df['no_such_column']")
    assert r.returncode == 1 and "look failed: KeyError" in r.stderr


def test_look_snippet_rules():
    ns = {}
    assert look.run("x = 2\nx * 21", ns) == "42\n"
    assert look.run("print('a')\nNone", ns) == "a\n"
    assert look.run("y = 1", ns) == ""


# ------------------------------------------------------------------ notebook summaries
SESSION_HTML = """<html><script>window.__MARIMO_MOUNT_CONFIG__ = {"session": {"cells": [
 {"console": [{"name": "stdout", "text": "frozen: True\\n"}], "outputs": [{"data": {"text/plain": ""}, "type": "data"}]},
 {"console": [], "outputs": [{"data": {"text/markdown": "<span class=\\"markdown\\"><h1>Churn by plan</h1></span>"},
   "type": "data"}]},
 {"console": [], "outputs": [{"data": {"text/html": "<marimo-ui-element><marimo-table data-data='&quot;[{&#92;&quot;plan&#92;&quot;: &#92;&quot;a&#92;&quot;, &#92;&quot;rate&#92;&quot;: 0.1}, {&#92;&quot;plan&#92;&quot;: &#92;&quot;b&#92;&quot;, &#92;&quot;rate&#92;&quot;: 0.3}]&quot;'></marimo-table></marimo-ui-element>"},
   "type": "data"}]},
 {"console": [], "outputs": [{"data": {"text/html": "<div><b>Rate by month</b><svg width='10'><line/></svg></div>"},
   "type": "data"}]},
 {"console": [], "outputs": [{"data": {"image/png": "iVBORw0..."}, "type": "data"}]}
]}};</script></html>"""


def test_eda_summary_reads_the_rendered_page(tmp_path):
    h = tmp_path / "nb.html"
    h.write_text(SESSION_HTML)
    s = eda.summarize_html(h)
    assert "[cell 1]\nfrozen: True" in s
    assert "Churn by plan" in s
    assert "table: 2 rows x 2 columns" in s and "0.3" in s
    assert "Rate by month" in s and "[chart]" in s
    assert "[cell 5]\n[image]" in s
    assert eda.summarize_html(tmp_path / "missing.html") == ""


# ------------------------------------------------------------------ fold statistics
def test_splits_prints_class_balance_and_entity_overlaps():
    summary = {"folds": [{"fold": 0, "val_class_balance": {"0": 0.8, "1": 0.2}},
                         {"fold": 1, "val_class_balance": {"0": 0.75, "1": 0.25}}],
               "entities_dev_and_holdout": 0, "groups_in_multiple_val_folds": 2}
    out = splits.fold_stats(summary)
    assert "fold 0 0:0.80 1:0.20; fold 1 0:0.75 1:0.25" in out
    assert "entities in both dev and holdout: 0\n" in out + "\n"
    assert "entities in more than one validation fold: 2  <- should be 0" in out
    assert splits.fold_stats({"folds": [{"fold": 0}]}) == ""


# ------------------------------------------------------------------ configure answers format
def test_configure_help_documents_the_answers_keys():
    r = subprocess.run([sys.executable, "-m", "supermodel.cli", "configure", "--help"], capture_output=True, text=True)
    text = " ".join(r.stdout.split())
    for key in ("prediction_moment", "target_definition", "known_risks", "how_judged", "Example:"):
        assert key in text, key


# ------------------------------------------------------------------ run card: what next
@pytest.mark.parametrize("status,expect", [
    ("first", "is the reference"), ("better", "build on E002"), ("worse", "keep E030 as the parent"),
    ("within_noise", "not as an improvement"), ("crash", "run the fix as a new experiment"),
    ("discard", "keep E030 as the parent"),  # an older runner's label
])
def test_run_card_says_what_to_do_next(status, expect):
    res = {"id": "E002", "experiment": "E002-x", "status": status}
    line = review._next_step(res, None if status == "first" else {"id": "E030"}, "")
    assert line.startswith("**Next:**") and expect in line


# ------------------------------------------------------------------ session start context
def test_session_context_has_a_one_line_champion(p):
    ctx = guards.session_context(p.root)
    assert "## Champion\n" in ctx and "(full record: champion/champion.json)" in ctx
    assert "## champion/champion.json" not in ctx
    champ = json.loads((p.root / "champion" / "champion.json").read_text())
    assert champ["experiment"] in ctx


def test_standard_projects_are_never_told_to_sudo(tmp_path, anchor_env):
    root = tmp_path / "std"
    root.mkdir()
    scaffold.init_blank(root, project_id="s", git_init=False, trust="standard")
    ctx = guards.session_context(root)
    assert "sudo" not in ctx and "run `supermodel freeze`" in ctx
    assert "sudo" not in guards.repin_hint(root)
    strict = tmp_path / "strict"
    strict.mkdir()
    scaffold.init_blank(strict, project_id="t", git_init=False, trust="strict")
    assert "sudo supermodel pin" in guards.repin_hint(strict)


# ------------------------------------------------------------------ stale strict hooks
def test_stale_strict_hooks_are_reported(tmp_path, anchor_env):
    root = tmp_path / "strict"
    root.mkdir()
    scaffold.init_blank(root, project_id="old", git_init=False, trust="strict")
    assert install.install(root) == 0
    assert install.stale_strict_hooks(root) is None  # fresh copy
    g = paths.hooks_dir(root) / "lib" / "supermodel" / "guards.py"
    g.chmod(0o644)
    g.write_text(g.read_text() + "\n# older\n")
    assert install.stale_strict_hooks(root) == paths.hooks_dir(root)
    std = tmp_path / "std"
    std.mkdir()
    scaffold.init_blank(std, project_id="s", git_init=False, trust="standard")
    assert install.stale_strict_hooks(std) is None


def test_docs_point_at_look_and_inline_the_data_rules():
    from pathlib import Path
    for rel in ("template/CLAUDE.md", "kinds/supervised/template/CLAUDE.md", "kinds/custom/template/CLAUDE.md"):
        t = (paths.PACKAGE_DIR / rel).read_text()
        assert "supermodel look" in t, rel
        assert "Read and follow `DATA_ACCESS.md`" not in t and "checklist in AGENTS.md" not in t, rel
        assert "Never open or reconstruct" in t, rel
    sup = (paths.PACKAGE_DIR / "kinds/supervised/template/CLAUDE.md").read_text()
    assert "`split.folds`: window" not in sup
    assert "`split.folds`: window" in (paths.TEMPLATE_DIR / ".claude/commands/setup.md").read_text()
    assert Path(cli.__file__).exists()
