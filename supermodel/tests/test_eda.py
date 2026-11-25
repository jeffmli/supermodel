"""The 00-overview notebook runs top to bottom on each dataset and flags the planted leak."""
import os

import pytest

from supermodel import eda
from supermodel.testing.data import DATASETS, generate


@pytest.mark.parametrize("dataset", DATASETS)
def test_overview_notebook_flags_planted_leak(e2e, dataset):
    p = e2e[dataset]
    old = os.getcwd()
    try:
        nb = eda.run_notebook(p.root / "eda" / "00-overview.ipynb", timeout=300)
    finally:
        os.chdir(old)
    errors = [o for c in nb.cells for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors, errors
    flagged = {f["column"] for f in eda.notebook_leak_flags(nb)}
    leak = generate(dataset)[2]["leak"]
    if leak:
        assert leak in flagged
    target = generate(dataset)[2]["target"]
    assert target not in flagged
    assert len(flagged) <= 1, f"false positives: {flagged}"


def test_new_eda_notebook_from_template(e2e):
    p = e2e["synth_regression"]
    root = p.root
    out = eda.new_eda(root, "why is y_lag1 missing for the first period?")
    try:
        assert out.parent == root / "eda" and out.name.endswith("-why-is-y-lag1-missing-for-the-first-peri.ipynb")
        import nbformat
        nb = nbformat.read(str(out), as_version=4)
        assert "why is y_lag1 missing" in nb.cells[0].source
    finally:
        out.unlink()
