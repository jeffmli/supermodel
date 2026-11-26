import json

import pandas as pd

from supermodel.testing.custom_project import CustomProject


def test_backtest_before_freeze_reuse_change_restore(tmp_path, anchor_env):
    import subprocess
    import sys

    root = tmp_path / "project"
    root.mkdir()
    pd.DataFrame({"x": range(90), "y": [2 * x for x in range(90)]}).to_csv(root / "rows.csv", index=False)
    cli = [sys.executable, "-m", "supermodel.cli", "--root", str(root)]
    subprocess.run([*cli, "init", "--data", "rows.csv", "--target", "y", "--task", "regression"], check=True)
    archive = root / "experiments/backtests"

    def run(*args):
        r = subprocess.run([*cli, "backtest", *args], check=True, capture_output=True, text=True)
        path = sorted(archive.iterdir())[-1]
        assert str(path) in r.stdout
        return json.loads((path / "methodology.json").read_text()), json.loads((path / "results.json").read_text())

    first, scores = run()
    experiment, = (root / "experiments").glob("E001-*")
    assert first["experiment"] == scores["experiment"] == "E001"
    assert first["hypothesis"] and first["modeling_files"]
    assert "rows.csv" in (experiment / "protocol.yaml").read_text()
    assert (experiment / "backtests" / (first["run"] + ".md")).is_file()
    changed, result = run("--set", '{"split":{"n_folds":3}}', "--reason", "Three folds")
    assert changed["strategy"] != first["strategy"]
    assert len(result["selection"]["folds"]) == 3
    assert run()[0]["strategy"] == changed["strategy"]
    failed = subprocess.run([*cli, "backtest", "--set", '{"split":{"n_folds":999}}'], capture_output=True)
    assert failed.returncode != 0
    assert json.loads(sorted(archive.glob("*/methodology.json"))[-1].read_text())["status"] == "failed"
    assert run()[0]["strategy"] == changed["strategy"]
    restored, replay = run("--strategy", first["strategy"])
    assert restored["strategy"] == first["strategy"]
    assert replay["scores"] == scores["scores"]
    assert run()[0]["strategy"] == first["strategy"]
    assert not (root / "eval/manifest.json").exists()
    assert len((root / "experiments/ledger.tsv").read_text().splitlines()) == 1


def test_custom_backtest_uses_only_requested_dev_cases(tmp_path):
    project = CustomProject.create(tmp_path, "custom", with_holdout=False)
    project.method_experiment("proportional", "baseline")
    result = project.cli("backtest", "--set", '{"case_pattern":"case_00[12].json"}')
    assert result.returncode == 0, result.stderr
    path, = (project.root / "experiments/backtests").glob("*/results.json")
    saved = json.loads(path.read_text())
    assert sorted(saved["selection"]["dev_case_hashes"]) == [
        f"{part}/case_00{i}.json" for part in ("answers", "inputs") for i in (1, 2)]
