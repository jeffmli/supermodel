"""A small modeling exercise through the public CLI, with a real feature ablation."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from supermodel.testing.project import Project, base_env


def cli(project, *args):
    return project.check([sys.executable, "-m", "supermodel.cli", *args]).stdout


@pytest.fixture(scope="module")
def exercise(tmp_path_factory):
    base = tmp_path_factory.mktemp("ablation")
    root = base / "project"
    root.mkdir()
    p = Project(root, "quadratic", base_env(base / "anchor"))
    cli(p, "init", "--here")
    rng = np.random.default_rng(321)
    x = rng.uniform(-3, 3, 500)
    pd.DataFrame({"x": x, "y": 2*x*x + rng.normal(0, .2, len(x))}).to_csv(root / "data/signal.csv", index=False)
    cli(p, "configure", "--kind", "supervised", "--task", "regression", "--target", "y", "--data", "data/signal.csv")
    cfg = root / "supermodel.yaml"
    cfg.write_text(re.sub(r" *# suggested:[^\n]*", "", cfg.read_text()))
    cli(p, "install", "--project", str(root))
    rc, message = p.freeze()
    assert rc == 0, message
    cli(p, "pin", "--reason", "QA synthetic exercise")
    cli(p, "new-experiment", "Linear baseline", "--expected", "Measure baseline RMSE", "--set", '{"steps":[]}')
    cli(p, "run", "E001")
    cli(p, "new-experiment", "Squared feature captures curvature", "--expected", "Lower RMSE",
        "--parent", "E001", "--set", '{"steps":[{"name":"squared_feature"}]}')
    (root / "modeling/steps/squared_feature.py").write_text(
        'from modeling.registry import register_step\n\n'
        '@register_step("squared_feature")\n'
        'def squared_feature(X):\n    return X.assign(x_squared=X["x"] ** 2)\n')
    cli(p, "run", "E002")
    cli(p, "new-experiment", "Remove the squared feature", "--expected", "Return to baseline RMSE",
        "--parent", "E002", "--set", '{"steps":[]}')
    cli(p, "run", "E003")
    return p


def test_ablation_records_and_independent_scores(exercise):
    p = exercise
    dev = pd.read_parquet(p.root / "eval/splits/dev.parquet")
    scores = []
    rows = p.ledger()
    assert [(r["id"], r["parent"]) for r in rows] == [("E001", ""), ("E002", "E001"), ("E003", "E002")]
    for row in rows:
        folder, = (p.root / "experiments").glob(row["id"] + "-*")
        protocol = yaml.safe_load((folder / "protocol.yaml").read_text())
        result = json.loads((folder / "results.json").read_text())
        assert result["hypothesis"] == protocol["hypothesis"] and protocol["expected_effect"]
        assert protocol["dataset"]["source"] == "data/signal.csv"
        assert result["methodology"]["metric"]["primary"] == "rmse"
        assert not list(folder.rglob("*.py"))
        assert len(list((folder / "artifacts").glob("fold*/model.joblib"))) == 5
        oof = pd.read_parquet(folder / "artifacts/oof.parquet")
        paired = oof.merge(dev, on=["fold", "row_id"], validate="one_to_one")
        assert len(paired) == len(oof) == len(dev) == 425
        per_fold = [np.sqrt(np.mean((f.pred-f.y)**2)) for _, f in paired.groupby("fold")]
        np.testing.assert_allclose(per_fold, result["metric"]["primary"]["per_fold"])
        scores.append(np.mean(per_fold))
        assert float(row["metric"]) == pytest.approx(scores[-1], abs=.00005)
    assert scores[1] < .3 < scores[0]
    assert scores[2] == pytest.approx(scores[0])


def test_notebook_edits_survive_repeated_question(exercise):
    p = exercise
    question = "Which features capture curvature?"
    notebook = p.root / cli(p, "eda", question).splitlines()[0]
    assert notebook.parent == p.root / "eda"
    edited = notebook.read_text().replace("if __name__ ==", '@app.cell\ndef _():\n    print("QA saved cell")\n    return\n\nif __name__ ==')
    notebook.write_text(edited)
    p.check([sys.executable, "-m", "marimo", "check", str(notebook)])
    cli(p, "eda", "--render", str(notebook))
    html = notebook.with_suffix(".html").read_bytes()
    assert b"QA saved cell" in html
    second = p.root / cli(p, "eda", question).splitlines()[0]
    assert notebook.read_text() == edited and notebook.with_suffix(".html").read_bytes() == html
    assert second != notebook and second.with_suffix(".html").is_file()


def test_backtest_report_and_saved_model(exercise):
    p = exercise
    cli(p, "backtest", "E002")
    strategy, = (p.root / "experiments/backtests").glob("*/methodology.json")
    record = json.loads(strategy.read_text())
    assert record["experiment"] == "E002" and "modeling/steps/squared_feature.py" in record["modeling_files"]
    rc, message = p.crown("E002", "QA independently verified the lower RMSE")
    assert rc == 0, message
    data = p.root.parent / "fresh.csv"
    out = p.root.parent / "predictions.csv"
    pd.DataFrame({"x": [1., 2.]}).to_csv(data, index=False)
    cli(p, "predict", "--data", str(data), "--out", str(out))
    np.testing.assert_allclose(pd.read_csv(out).pred, [2., 8.], atol=.2)
    report = Path(cli(p, "report", "E002", "E003", "--decision", "Retain squared feature").strip())
    assert report.is_relative_to(p.root / "memory/reports")
    assert cli(p, "report", "--from-json", str(report.with_name("scores.json"))) == report.read_text()
