"""EDA notebooks are marimo .py files. The overview runs top to bottom on each dataset and flags
the planted leak; /eda writes a new notebook and renders it to a static .html next to it."""
import subprocess

import pytest

from supermodel import eda
from supermodel.testing.data import DATASETS, generate


@pytest.mark.parametrize("dataset", DATASETS)
def test_overview_notebook_flags_planted_leak(e2e, dataset):
    p = e2e[dataset]
    out = eda.run_notebook(p.root / "eda" / "00-overview.py", timeout=300)
    flagged = {f["column"] for f in eda.notebook_leak_flags(out)}
    leak = generate(dataset)[2]["leak"]
    if leak:
        assert leak in flagged
    target = generate(dataset)[2]["target"]
    assert target not in flagged
    assert len(flagged) <= 1, f"false positives: {flagged}"


def test_new_eda_notebook_renders_to_html(e2e):
    p = e2e["synth_regression"]
    root = p.root
    r = p.cli("eda", "why is y_lag1 missing for the first period?")
    assert r.returncode == 0, r.stderr
    nb = root / r.stdout.splitlines()[0].strip()
    html = nb.with_suffix(".html")
    try:
        assert nb.parent == root / "eda" and nb.name.endswith("-why-is-y-lag1-missing-for-the-first-peri.py")
        text = nb.read_text()
        assert "app = marimo.App" in text and "why is y_lag1 missing" in text
        assert html.exists() and "why is y_lag1 missing" in html.read_text()
        assert "open it in a browser" in r.stdout
        # --render refreshes the page after an edit
        nb.write_text(text.replace("why is y_lag1 missing", "EDITED QUESTION"))
        r2 = p.cli("eda", "--render", str(nb.relative_to(root)))
        assert r2.returncode == 0, r2.stderr
        assert "EDITED QUESTION" in html.read_text()
        # the notebook is tracked by git; its rendered page is not
        assert subprocess.run(["git", "check-ignore", "-q", str(html)], cwd=root).returncode == 0
        assert subprocess.run(["git", "check-ignore", "-q", str(nb)], cwd=root).returncode == 1
    finally:
        nb.unlink(missing_ok=True)
        html.unlink(missing_ok=True)


def test_failing_notebook_raises(tmp_path):
    nb = eda.write_generic_notebook(tmp_path / "eda" / "x.py", "q", "T")
    nb.write_text(nb.read_text().replace("import yaml", "raise ValueError('boom')"))
    with pytest.raises(RuntimeError, match="boom"):
        eda.run_notebook(nb, timeout=120)


def test_overview_rendered_at_setup(e2e):
    p = e2e["synth_classification"]
    assert (p.root / "eda" / "00-overview.html").exists()
