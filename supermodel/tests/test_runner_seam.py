"""The runner seam: run.py drives a pinned per-kind runner/kind.py (supervised here)."""


def test_info_json_and_per_unit(e2e):
    p = e2e["synth_regression"]
    res = p.results("better_by")
    assert res["metric"]["primary"]["per_unit"] == res["metric"]["primary"]["per_fold"]
    assert res["metric"]["checks"] == []
    assert (p.exp_dir("better_by") / "artifacts" / "info.json").exists()


def test_run_uses_kind_module(e2e):
    p = e2e["synth_regression"]
    assert "runner.kind" in (p.root / "runner" / "run.py").read_text()
    assert "estimator" not in (p.root / "runner" / "run.py").read_text()


def test_run_refuses_unset_kind(tmp_path):
    import subprocess
    import sys

    from supermodel import scaffold
    scaffold.copy_template(tmp_path, "supervised")
    (tmp_path / "supermodel.yaml").write_text("project:\n  id: seam-unset\nkind: unset\n")
    r = subprocess.run([sys.executable, "runner/run.py", "E001"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 3
    assert "kind: not set; describe what you want to build and Claude will run /setup" in r.stderr
    assert "Traceback" not in r.stderr
