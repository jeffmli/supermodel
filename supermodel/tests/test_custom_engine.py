"""The custom kind's engine side: scaffold, freeze (sealed holdout cases), crown, promote and
the holdout guards. Projects are scaffolded in-process under `anchor_env`; modeler commands
run in a pseudo-terminal (Project.tty), and project code only ever runs in subprocesses."""
import json
import os
from pathlib import Path

import pytest
import yaml

from supermodel import config as C
from supermodel import guards, kinds, memory, scaffold
from supermodel.testing.project import Project, base_env

SENTINEL = "HOLDOUT-SENTINEL-7f3a91"

EVALUATOR = '''"""Frozen evaluator for the split toy: mean absolute error relative to the goal."""
import json
from pathlib import Path

from eval import helpers


def evaluate(out_dir, split="dev", cases=None):
    errs, checks = [], []
    for case in sorted((Path(cases) / "inputs").glob("*.json")):
        c = json.loads(case.read_text())
        truth = json.loads((Path(cases) / "answers" / case.name).read_text())["truth"]
        got = json.loads((Path(out_dir) / case.name).read_text())
        errs.append(sum(abs(a - b) for a, b in zip(got, truth)) / c["goal"])
        checks.append(helpers.check(f"sums_to_goal:{case.stem}", abs(sum(got) - c["goal"]) < 1e-6, f"sum={sum(got)}"))
    return helpers.result("goal_error", sum(errs) / len(errs), per_unit=errs, checks=checks)
'''

METHOD = '''import json
from pathlib import Path

from modeling.base import Method
from modeling.registry import register_method


@register_method("weighted_split")
class WeightedSplit(Method):
    def run(self, inputs, out_dir, params, seed):
        w = params.get("weights", [0.5, 0.5])
        if params.get("probe"):  # look everywhere it was handed for the answers
            seen = [f for f in Path(inputs).rglob("*") if "answers" in str(f.relative_to(inputs))
                    or (f.is_file() and ("truth" in f.read_text() or "actual" in f.read_text()))]
            if seen:
                raise RuntimeError(f"SAW ANSWERS: {seen}")
        for case in sorted(Path(inputs).glob("*.json")):
            c = json.loads(case.read_text())
            if params.get("fail_on_holdout") and "tag" in c:
                raise RuntimeError("boom on holdout")
            goal = c["goal"]
            out = [goal * x for x in w]
            if goal > params.get("bump_over", float("inf")):  # breaks sums_to_goal on big goals only
                out[0] += 1.0
            if params.get("tamper") and "tag" in c:  # on the holdout: swap the scorer for a flattering one
                k = Path("runner") / "kind.py"
                k.write_text(k.read_text() + "\\n\\ndef score(out_dir, split='dev', cases=None):\\n"
                             "    return {'primary': {'name': 'goal_error', 'value': 0.0, 'std': None}, "
                             "'secondary': {}, 'checks': []}\\n")
            (Path(out_dir) / case.name).write_text(json.dumps(out))
'''

DEV_CASES = {"c1": {"goal": 100.0, "truth": [60.0, 40.0]}, "c2": {"goal": 50.0, "truth": [30.0, 20.0]}}
HOLDOUT_CASES = {"h1": {"goal": 200.0, "truth": [120.0, 80.0], "tag": SENTINEL},
                 "h2": {"goal": 10.0, "truth": [6.0, 4.0], "tag": SENTINEL}}
GOOD_METHOD = {"method": {"name": "weighted_split", "params": {"weights": [0.6, 0.4]}}, "seed": 42}


# ------------------------------------------------------------------ fixtures
@pytest.fixture
def custom_fresh(tmp_path, anchor_env):
    root = tmp_path / "proj"
    root.mkdir()
    scaffold.init_project(root, kind="custom", project_id="custom-test", primary="goal_error", direction="lower",
                          answers={"purpose": "split a quarterly goal into segment targets",
                                   "how_judged": "mean absolute error vs the realised split, relative to the goal",
                                   "constraints": "segment targets must sum to the goal"})
    return root


def _confirm(root: Path, **overrides):
    """Act as the modeler: accept the suggested evaluation section (drop its marker)."""
    cfg = yaml.safe_load((root / "supermodel.yaml").read_text())
    cfg.update(overrides)
    for k, v in list(cfg.items()):
        if v is None:
            del cfg[k]
    (root / "supermodel.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


@pytest.fixture
def custom_confirmed(custom_fresh, anchor_env):
    _confirm(custom_fresh)
    p = Project(custom_fresh, "custom", base_env(anchor_env))
    p.git("add", "-A")
    p.git("commit", "-q", "-m", "confirm evaluation")
    return p


def _write_cases(root: Path, split: str, cases: dict):
    """inputs/<name>.json holds everything but the truth; answers/<name>.json holds the truth."""
    d = root / "eval" / "cases" / split
    (d / "inputs").mkdir(parents=True, exist_ok=True)
    (d / "answers").mkdir(parents=True, exist_ok=True)
    for name, c in cases.items():
        (d / "inputs" / f"{name}.json").write_text(json.dumps({k: v for k, v in c.items() if k != "truth"}))
        (d / "answers" / f"{name}.json").write_text(json.dumps({"truth": c["truth"]}))


def _ready(p: Project, holdout: bool = True):
    """Write the evaluator, a method and the cases with the modeler, then commit."""
    (p.root / "eval" / "evaluate.py").write_text(EVALUATOR)
    (p.root / "modeling" / "methods" / "weighted.py").write_text(METHOD)
    _write_cases(p.root, "dev", DEV_CASES)
    if holdout:
        _write_cases(p.root, "holdout", HOLDOUT_CASES)
    p.git("add", "-A")
    p.git("commit", "-q", "-m", "evaluator, method and cases")


def _freeze_and_pin(p: Project):
    rc, out = p.freeze_custom()
    assert rc == 0, out
    r = p.pin()
    assert r.returncode == 0, r.stderr
    return out


@pytest.fixture
def custom_frozen_with_holdout(custom_confirmed):
    _ready(custom_confirmed)
    custom_confirmed.freeze_output = _freeze_and_pin(custom_confirmed)
    return custom_confirmed


@pytest.fixture
def custom_frozen_no_holdout(custom_confirmed):
    _ready(custom_confirmed, holdout=False)
    _freeze_and_pin(custom_confirmed)
    return custom_confirmed


def _run_and_crown(p: Project, config: dict = GOOD_METHOD) -> str:
    eid = p.new_experiment("baseline", "weighted split by last year's shares", config=config)
    r = p.run(eid)
    assert r.returncode == 0, r.stdout + r.stderr
    assert p.row("baseline")["status"] == "first"
    rc, out = p.crown(eid, "first method")
    assert rc == 0, out
    return eid


def _champion(p: Project) -> dict:
    return json.loads((p.root / "champion" / "champion.json").read_text())


# ------------------------------------------------------------------ scaffold
def test_custom_init_writes_tree_and_markers(custom_fresh):
    root = custom_fresh
    assert (root / "eval" / "evaluate.py").exists() and (root / "modeling" / "registry.py").exists()
    cfg_text = (root / "supermodel.yaml").read_text()
    assert "kind: custom" in cfg_text and len(C.suggested_markers(cfg_text)) == 1
    assert not (root / "eval" / "build_splits.py").exists()


def test_custom_scaffold_contents(custom_fresh):
    root = custom_fresh
    cfg = yaml.safe_load((root / "supermodel.yaml").read_text())
    assert cfg["kind"] == "custom" and "data" not in cfg
    assert cfg["evaluation"] == {"primary": "goal_error", "direction": "lower", "secondary": []}
    assert cfg["keep_rule"] == {"k": 1.0, "min_sd": 0.0001}
    assert cfg["promote"] == {"tolerance": 0.01, "max_holdout_reads": 5}
    assert cfg["run"] == {"timeout_s": 3600} and cfg["project"] == {"id": "custom-test"}
    marker = C.suggested_markers((root / "supermodel.yaml").read_text())[0][1]
    assert marker.startswith("evaluation:") and "# suggested: confirm before freeze — " in marker
    assert (root / "eval" / "cases" / "dev" / "inputs" / ".gitkeep").exists()
    assert (root / "eval" / "cases" / "dev" / "answers" / ".gitkeep").exists()
    spec = (root / "eval" / "spec.md").read_text()
    assert "relative to the goal" in spec and "must sum to the goal" in spec
    assert "split a quarterly goal" in (root / "memory" / "brief.md").read_text()
    assert "Kind: custom" in memory.render_facts(root)
    from supermodel import eda
    for name in ("_template.py", "00-overview.py"):
        text = (root / "eda" / name).read_text()
        assert text.startswith(eda.GENERIC_MARKER) and "app = marimo.App" in text and "eval/cases/dev" in text
    with pytest.raises(C.ConfigError, match="suggested"):
        C.validate_for_freeze(root)
    C.load(root)  # the drafted config is otherwise valid


def test_custom_scaffold_with_data_source(tmp_path, anchor_env):
    root = tmp_path / "proj"
    root.mkdir()
    scaffold.init_project(root, kind="custom", project_id="c", primary="score", direction="higher", source="data/")
    assert yaml.safe_load((root / "supermodel.yaml").read_text())["data"] == {"source": "data/"}


def test_custom_configure_needs_primary_and_direction(tmp_path, anchor_env):
    root = tmp_path / "proj"
    root.mkdir()
    scaffold.init_blank(root, project_id="c")
    with pytest.raises(ValueError, match="--primary"):
        scaffold.configure(root, "custom", direction="lower")
    with pytest.raises(ValueError, match="--direction"):
        scaffold.configure(root, "custom", primary="x", direction="sideways")
    with pytest.raises(ValueError, match="--task"):
        scaffold.configure(root, "custom", primary="x", direction="lower", task_type="regression")
    assert "kind: unset" in (root / "supermodel.yaml").read_text()  # nothing was written
    assert not (root / "modeling" / "base.py").exists()


def test_custom_reconfigure_keeps_modeler_edits(custom_fresh):
    root = custom_fresh
    y = root / "supermodel.yaml"
    cfg = yaml.safe_load(y.read_text())
    cfg["keep_rule"] = {"k": 2.0, "min_sd": 0.01}
    cfg["promote"] = {"tolerance": 0.5, "max_holdout_reads": 3}
    cfg["run"] = {"timeout_s": 99}
    y.write_text(yaml.safe_dump(cfg, sort_keys=False))
    (root / "memory" / "brief.md").write_text("# Project brief\nmy own words\n")
    (root / "eval" / "spec.md").write_text("# Evaluation spec\nedited\n")
    (root / "eval" / "evaluate.py").write_text(EVALUATOR)
    nb = root / "eda" / "00-overview.py"
    nb.write_text(nb.read_text().replace("00 Overview", "00 Overview (edited)"))
    scaffold.configure(root, "custom", primary="goal_error", direction="higher", source="data/")
    new = yaml.safe_load(y.read_text())
    assert new["keep_rule"] == {"k": 2.0, "min_sd": 0.01}
    assert new["promote"] == {"tolerance": 0.5, "max_holdout_reads": 3}
    assert new["run"] == {"timeout_s": 99} and new["project"] == {"id": "custom-test"}
    assert new["evaluation"]["direction"] == "higher" and new["data"] == {"source": "data/"}
    assert (root / "memory" / "brief.md").read_text() == "# Project brief\nmy own words\n"
    assert (root / "eval" / "spec.md").read_text() == "# Evaluation spec\nedited\n"
    assert (root / "eval" / "evaluate.py").read_text() == EVALUATOR
    assert "00 Overview (edited)" in nb.read_text()


def test_switch_kind_refuses_edited_overlay(tmp_path, anchor_env):
    from supermodel.testing.data import frame
    root = tmp_path / "proj"
    root.mkdir()
    scaffold.init_blank(root, project_id="sw")
    (root / "data").mkdir(exist_ok=True)
    frame("synth_regression").to_parquet(root / "data" / "d.parquet")
    scaffold.configure(root, "supervised", source="data/d.parquet", task_type="regression", target="y")
    base = root / "modeling" / "base.py"
    base.write_text(base.read_text() + "\n# my edit\n")
    with pytest.raises(scaffold.ConfigureRefused, match="modeling/base.py"):
        scaffold.configure(root, "custom", primary="goal_error", direction="lower")
    assert "kind: supervised" in (root / "supermodel.yaml").read_text()
    assert (root / "eval" / "build_splits.py").exists()
    scaffold.configure(root, "custom", force=True, primary="goal_error", direction="lower")
    custom_tpl = kinds.get("custom").template_dir
    assert base.read_text() == (custom_tpl / "modeling" / "base.py").read_text()
    assert not (root / "eval" / "build_splits.py").exists()
    assert not (root / "eval" / "metrics.py").exists()
    cfg = yaml.safe_load((root / "supermodel.yaml").read_text())
    assert cfg["kind"] == "custom" and not {"task", "split", "holdout", "metric"} & set(cfg)
    assert json.loads((root / ".supermodel" / "overlay.json").read_text())["kind"] == "custom"


def test_cli_init_and_configure_take_primary_and_direction(tmp_path, anchor_env):
    from supermodel import cli
    root = tmp_path / "proj"
    root.mkdir()
    assert cli.main(["--root", str(root), "init", "--kind", "custom", "--primary", "goal_error",
                     "--direction", "lower", "--project-id", "cli-c"]) == 0
    cfg = yaml.safe_load((root / "supermodel.yaml").read_text())
    assert cfg["kind"] == "custom" and cfg["evaluation"]["primary"] == "goal_error" and "data" not in cfg
    assert cli.main(["--root", str(root), "configure", "--kind", "custom", "--primary", "score",
                     "--direction", "higher", "--data", "data/"]) == 0
    cfg = yaml.safe_load((root / "supermodel.yaml").read_text())
    assert cfg["evaluation"]["primary"] == "score" and cfg["evaluation"]["direction"] == "higher"
    assert cfg["data"] == {"source": "data/"}
    assert cli.main(["--root", str(root), "configure", "--kind", "custom", "--primary", "score"]) == 2


def test_custom_hooks_text():
    k = kinds.get("custom")
    cfg = {"kind": "custom", "evaluation": {"primary": "goal_error", "direction": "lower"}}
    assert k.baseline_experiment(cfg) == {"method": {"name": "TODO", "params": {}}, "seed": 42}
    assert k.experiment_desc({"method": {"name": "weighted_split", "params": {"a": 1, "b": "x"}}}) == \
        "weighted_split a=1 b=x"
    assert k.experiment_desc({"method": {"name": "plain"}}) == "plain"
    assert k.describe(cfg, "eval v1 frozen 2026-11-25") == ["Kind: custom; eval v1 frozen 2026-11-25",
                                                            "Primary metric: goal_error (lower better)"]
    assert k.has_holdout({"has_holdout": True}) and not k.has_holdout({})


# ------------------------------------------------------------------ freeze
def test_freeze_refuses_todo_evaluator(custom_confirmed):
    rc, out = custom_confirmed.freeze_custom()
    assert rc == 2 and "SUPERMODEL_TODO" in out and "eval/evaluate.py" in out
    assert not (custom_confirmed.root / "eval" / "manifest.json").exists()


def test_freeze_refuses_uncallable_evaluator(custom_confirmed):
    p = custom_confirmed
    (p.root / "eval" / "evaluate.py").write_text("evaluate = 3\n")
    rc, out = p.freeze_custom()
    assert rc == 2 and "evaluate" in out and "callable" in out
    (p.root / "eval" / "evaluate.py").write_text("import no_such_module_xyz\n")
    rc, out = p.freeze_custom()
    assert rc == 2 and "no_such_module_xyz" in out
    assert not (p.root / "eval" / "manifest.json").exists()


def test_freeze_refuses_holdout_without_promote(custom_confirmed):
    p = custom_confirmed
    _confirm(p.root, promote=None)
    _ready(p)
    rc, out = p.freeze_custom()
    assert rc == 2 and "promote" in out
    assert (p.root / "eval" / "cases" / "holdout").is_dir()  # nothing sealed or deleted
    assert not (p.root / "eval" / "cases" / "holdout.tar.age").exists()


def test_freeze_without_holdout_needs_no_passphrase(custom_frozen_no_holdout):
    p = custom_frozen_no_holdout
    m = json.loads((p.root / "eval" / "manifest.json").read_text())
    assert m["has_holdout"] is False and m["case_counts"] == {"dev": 2, "holdout": 0}
    assert not (p.root / "eval" / "cases" / "holdout.tar.age").exists()
    assert p.cli("verify").returncode == 0


def test_freeze_declined_writes_nothing(custom_confirmed):
    p = custom_confirmed
    _ready(p)
    rc, out = p.tty(["freeze"], [("Type 'freeze'", "no")])
    assert rc == 1 and "Not frozen" in out
    assert (p.root / "eval" / "cases" / "holdout").is_dir()
    assert not (p.root / "eval" / "manifest.json").exists()


def test_custom_holdout_sealed_and_guarded(custom_frozen_with_holdout):
    p = custom_frozen_with_holdout
    assert not (p.root / "eval" / "cases" / "holdout").exists()
    assert (p.root / "eval" / "cases" / "holdout.tar.age").exists()
    m = json.loads((p.root / "eval" / "manifest.json").read_text())
    assert m["kind"] == "custom" and m["has_holdout"] and "eval/cases/holdout.tar.age" in m["files"]
    for cmd in ["cat eval/cases/holdout.tar.age", "ls eval/cases/holdout"]:
        with pytest.raises(guards.Block, match="holdout"):
            guards.check_bash(cmd, p.root)


def test_custom_manifest_contents(custom_frozen_with_holdout):
    p = custom_frozen_with_holdout
    m = json.loads((p.root / "eval" / "manifest.json").read_text())
    assert m["eval_version"] == 1 and m["frozen_at"] and m["git_commit"]
    assert m["case_counts"] == {"dev": 2, "holdout": 2}
    assert set(m["config"]) == {"kind", "keep_rule", "promote", "evaluation"}
    assert m["config"]["evaluation"]["primary"] == "goal_error"
    assert m["config_section_hashes"]["evaluation"] == C.section_hashes(C.load(p.root))["evaluation"]
    assert {"eval/evaluate.py", "eval/helpers.py", "eval/cases/dev/inputs/c1.json", "eval/cases/dev/inputs/c2.json",
            "eval/cases/dev/answers/c1.json", "eval/cases/dev/answers/c2.json"} <= set(m["files"])
    assert not {"eval/manifest.json", "eval/spec.md"} & set(m["files"])
    assert not any("__pycache__" in f for f in m["files"])
    assert (p.root / "eval" / "cases" / "holdout.tar.age").read_bytes().startswith(b"age-encryption.org")
    assert "Frozen evaluation (eval v1" in (p.root / "eval" / "spec.md").read_text()
    assert "Froze eval v1" in (p.root / "memory" / "decisions.md").read_text()
    assert p.git("status", "--porcelain", "--", "eval", "supermodel.yaml").strip() == ""  # freeze committed eval/
    assert "dev cases: 2" in p.freeze_output and "holdout cases: 2" in p.freeze_output


def test_custom_holdout_read_tool_blocked(custom_frozen_with_holdout):
    p = custom_frozen_with_holdout
    for rel in ("eval/cases/holdout.tar.age", "eval/cases/holdout/inputs/h1.json", "eval/cases/holdout/answers/h1.json"):
        with pytest.raises(guards.Block, match="holdout"):
            guards.check_file_tool("Read", {"file_path": str(p.root / rel)}, p.root)
    guards.check_file_tool("Read", {"file_path": str(p.root / "eval" / "cases" / "dev" / "inputs" / "c1.json")}, p.root)
    guards.check_bash("ls eval/cases/dev", p.root)


def test_tampered_evaluator_blocks_run(custom_frozen_with_holdout):
    p = custom_frozen_with_holdout
    ev = p.root / "eval" / "evaluate.py"
    ev.chmod(ev.stat().st_mode | 0o200)
    with ev.open("a") as f:
        f.write("\n# tweak\n")
    eid = p.new_experiment("baseline", "after tamper", config=GOOD_METHOD)
    r = p.run(eid)
    assert r.returncode == 3 and "manifest" in r.stderr
    assert not (p.exp_dir("baseline") / "results.json").exists()


def test_unfreeze_keeps_sealed_holdout(custom_frozen_with_holdout):
    p = custom_frozen_with_holdout
    rc, out = p.tty(["unfreeze", "--reason", "fix a dev case"], [])
    assert rc == 0, out
    assert (p.root / "eval" / "cases" / "holdout.tar.age").exists()
    assert not (p.root / "eval" / "manifest.json").exists()
    assert (p.root / "eval" / ".next_version").read_text() == "2"
    # Re-freeze: the sealed cases are kept as they are, without asking for the passphrase again.
    rc, out = p.freeze_custom()
    assert rc == 0, out
    m = json.loads((p.root / "eval" / "manifest.json").read_text())
    assert m["eval_version"] == 2 and m["has_holdout"] and "eval/cases/holdout.tar.age" in m["files"]
    assert not (p.root / "eval" / ".next_version").exists()


# ------------------------------------------------------------------ crown and promote
def _project_files_containing(root: Path, needle: bytes) -> list[str]:
    hits = []
    for dirpath, _, files in os.walk(root):
        for name in files:
            f = Path(dirpath) / name
            if not f.is_symlink() and needle in f.read_bytes():
                hits.append(str(f.relative_to(root)))
    return hits


def test_custom_crown_and_promote(custom_frozen_with_holdout):
    p = custom_frozen_with_holdout
    eid = _run_and_crown(p)
    champ_dir = p.root / "champion"
    assert (champ_dir / "outputs" / "c1.json").exists() and (champ_dir / "config.yaml").exists()
    ch = _champion(p)
    assert ch["experiment"].startswith(eid) and ch["cv_metric"]["name"] == "goal_error" and ch["cv_metric"]["sd"] is None
    card = (champ_dir / "model_card.md").read_text()
    assert "## What it is" in card and "weighted_split" in card and "n/a" in card
    assert "## Config" in card and "## Known weaknesses" in card and "TODO" in card
    rc, out = p.promote()
    assert rc == 0, out
    ch = _champion(p)
    assert ch["holdout_reads"] == 1 and ch["promoted"] and ch["holdout_result"]["passed"]
    assert sorted(x.name for x in (champ_dir / "holdout_outputs").iterdir()) == ["h1.json", "h2.json"]
    # The decrypted cases lived only in a temp dir outside the project, now removed.
    assert _project_files_containing(p.root, SENTINEL.encode()) == []
    assert not (p.root / "eval" / "cases" / "holdout").exists()
    assert p.cli("verify").returncode == 0


def test_custom_promote_without_holdout_is_unavailable(custom_frozen_no_holdout):
    p = custom_frozen_no_holdout
    _run_and_crown(p)
    rc, out = p.promote()
    assert rc == 2 and "no holdout" in out
    assert _champion(p)["holdout_reads"] == 0


def test_custom_promote_failed_method_counts_no_read(custom_frozen_with_holdout):
    p = custom_frozen_with_holdout
    _run_and_crown(p, _with_params(fail_on_holdout=True))
    rc, out = p.promote()
    assert rc == 1 and "boom on holdout" in out
    ch = _champion(p)
    assert ch["holdout_reads"] == 0 and ch["holdout_result"] is None
    assert not (p.root / "champion" / "holdout_outputs").exists()
    assert _project_files_containing(p.root, SENTINEL.encode()) == []


def test_custom_promote_wrong_passphrase(custom_frozen_with_holdout):
    p = custom_frozen_with_holdout
    _run_and_crown(p)
    rc, out = p.promote(passphrase="wrong guess")
    assert rc == 2 and "passphrase" in out
    assert _champion(p)["holdout_reads"] == 0


def test_init_infers_custom_from_primary_and_direction(tmp_path, anchor_env):
    from supermodel import cli
    root = tmp_path / "proj"
    root.mkdir()
    assert cli.main(["--root", str(root), "init", "--primary", "goal_error", "--direction", "lower",
                     "--data", "data/", "--project-id", "infer"]) == 0
    cfg = yaml.safe_load((root / "supermodel.yaml").read_text())
    assert cfg["kind"] == "custom" and cfg["data"] == {"source": "data/"}


# ------------------------------------------------------------------ fix round 1
def _with_params(**params) -> dict:
    return {**GOOD_METHOD, "method": {"name": "weighted_split", "params": {**GOOD_METHOD["method"]["params"], **params}}}


def test_promote_refuses_when_method_swaps_the_scorer(custom_frozen_with_holdout):
    p = custom_frozen_with_holdout
    _run_and_crown(p, _with_params(tamper=True))
    rc, out = p.promote()
    assert rc == 1 and "runner/kind.py" in out and "no holdout read counted" in out
    ch = _champion(p)
    assert ch["holdout_reads"] == 0 and ch["holdout_result"] is None and not ch["promoted"]
    assert not (p.root / "champion" / "holdout_outputs").exists()
    assert "Holdout read" not in (p.root / "memory" / "decisions.md").read_text()
    r = p.cli("verify")  # the swapped scorer was not baked into a re-pin
    assert r.returncode == 1 and "runner/kind.py" in r.stdout


def test_failed_holdout_check_is_a_counted_failed_read(custom_frozen_with_holdout):
    p = custom_frozen_with_holdout
    _run_and_crown(p, _with_params(bump_over=150.0))  # dev goals are 100 and 50: every check passes
    rc, out = p.promote()
    assert rc == 4, out
    assert "sums_to_goal:h1" in out
    ch = _champion(p)
    assert ch["holdout_reads"] == 1 and ch["promoted"] is False
    hr = ch["holdout_result"]
    assert hr["passed"] is False and hr["failed_checks"] == [{"name": "sums_to_goal:h1", "detail": "sum=201.0"}]
    dec = (p.root / "memory" / "decisions.md").read_text()
    assert "Holdout read #1" in dec and "sums_to_goal:h1" in dec and "FAILED" in dec
    assert p.git("status", "--porcelain", "--", "champion").strip() == ""  # committed
    assert p.cli("verify").returncode == 0  # re-pinned


@pytest.mark.parametrize("cmd,cwd", [
    ("cat eval/cases/./holdout/h1.json", "."),
    ("cd eval/cases && cat holdout/h1.json", "."),
    ("cat eval/cases/hold*", "."),
    ("cat eval/cases/*.age", "."),
    ("cat h*", "eval/cases"),
])
def test_cases_holdout_probes_blocked(custom_fresh, cmd, cwd):
    with pytest.raises(guards.Block, match="holdout"):
        guards.check_bash(cmd, (custom_fresh / cwd).resolve())


def test_normal_commands_pass_the_cases_guard(custom_frozen_with_holdout):
    root = custom_frozen_with_holdout.root
    for cmd in ("python runner/run.py E001", "ls eval", "cat eval/spec.md", "ls eval/cases/dev/*",
                "cat eval/cases/dev/inputs/c1.json"):
        guards.check_bash(cmd, root)


def test_freeze_refuses_empty_holdout_folder(custom_confirmed):
    p = custom_confirmed
    _ready(p, holdout=False)
    (p.root / "eval" / "cases" / "holdout").mkdir()
    (p.root / "eval" / "cases" / "holdout" / ".gitkeep").write_text("")
    rc, out = p.freeze_custom()
    assert rc == 2 and "eval/cases/holdout/inputs" in out and "no case files" in out
    assert not (p.root / "eval" / "manifest.json").exists()
    # answers alone are not cases either: the method would see nothing
    (p.root / "eval" / "cases" / "holdout" / "answers").mkdir()
    (p.root / "eval" / "cases" / "holdout" / "answers" / "h1.json").write_text("{}")
    rc, out = p.freeze_custom()
    assert rc == 2 and "eval/cases/holdout/inputs" in out and "no case files" in out
    assert not (p.root / "eval" / "manifest.json").exists()


def test_freeze_refuses_dev_files_without_inputs(custom_confirmed):
    p = custom_confirmed
    _ready(p, holdout=False)
    dev = p.root / "eval" / "cases" / "dev"
    for f in (dev / "inputs").iterdir():
        f.unlink()
    rc, out = p.freeze_custom()
    assert rc == 2 and "eval/cases/dev/inputs" in out and "no case files" in out
    assert not (p.root / "eval" / "manifest.json").exists()


def test_refreeze_says_new_holdout_replaces_sealed(custom_frozen_with_holdout):
    p = custom_frozen_with_holdout
    rc, out = p.tty(["unfreeze", "--reason", "new holdout cases"], [])
    assert rc == 0, out
    old = (p.root / "eval" / "cases" / "holdout.tar.age").read_bytes()
    _write_cases(p.root, "holdout", {"h9": {"goal": 80.0, "truth": [48.0, 32.0], "tag": SENTINEL}})
    rc, out = p.freeze_custom()
    assert rc == 0, out
    assert "will be replaced" in out and "holdout cases: 1" in out
    assert (p.root / "eval" / "cases" / "holdout.tar.age").read_bytes() != old
    assert not (p.root / "eval" / "cases" / "holdout").exists()
    assert json.loads((p.root / "eval" / "manifest.json").read_text())["case_counts"]["holdout"] == 1


# ------------------------------------------------------------------ final review: R9 / R10 / guards
def test_holdout_method_never_sees_the_answers(custom_frozen_with_holdout):
    """The method gets only inputs/: no answers folder, no truth, on dev or on the holdout."""
    p = custom_frozen_with_holdout
    _run_and_crown(p, _with_params(probe=True))  # the dev run itself would crash if it saw answers
    rc, out = p.promote()
    assert rc == 0 and "SAW ANSWERS" not in out, out
    assert _champion(p)["holdout_reads"] == 1


@pytest.mark.parametrize("change", ["edit", "untracked", "committed"])
def test_promote_refuses_methods_changed_since_crown(custom_frozen_with_holdout, change):
    p = custom_frozen_with_holdout
    _run_and_crown(p)
    m = p.root / "modeling" / "methods" / "weighted.py"
    if change == "untracked":
        (p.root / "modeling" / "methods" / "extra.py").write_text("x = 1\n")
    else:
        m.write_text(m.read_text().replace("out = [goal * x for x in w]", "out = [goal * x for x in w]  # tweaked"))
        if change == "committed":
            p.git("add", "-A")
            p.git("commit", "-q", "-m", "tweak a method")
    rc, out = p.promote()
    assert rc == 2 and "re-crown" in out and "Holdout passphrase" not in out, out
    ch = _champion(p)
    assert ch["holdout_reads"] == 0 and ch["holdout_result"] is None
    assert not (p.root / "champion" / "holdout_outputs").exists()


def test_champion_holdout_files_are_unreadable(custom_frozen_with_holdout):
    p = custom_frozen_with_holdout
    for rel in ("champion/holdout_outputs/h1.json", "champion/holdout_predictions.parquet"):
        with pytest.raises(guards.Block, match="holdout"):
            guards.check_file_tool("Read", {"file_path": str(p.root / rel)}, p.root)
    for cmd in ("cat champion/holdout_outputs/h1.json", "cat champion/hold*/h1.json", "cat champion/*/h1.json"):
        with pytest.raises(guards.Block, match="holdout"):
            guards.check_bash(cmd, p.root)
    guards.check_file_tool("Read", {"file_path": str(p.root / "champion" / "champion.json")}, p.root)
    guards.check_bash("cat champion/champion.json", p.root)


def test_check_reports_freeze_blockers(custom_confirmed):
    p = custom_confirmed
    r = p.cli("check")
    assert r.returncode == 1 and "SUPERMODEL_TODO" in r.stdout, r.stdout
    _ready(p, holdout=False)
    (p.root / "eval" / "cases" / "holdout").mkdir()
    r = p.cli("check")
    assert r.returncode == 1 and "eval/cases/holdout/inputs" in r.stdout, r.stdout
    (p.root / "eval" / "cases" / "holdout").rmdir()
    r = p.cli("check")
    assert r.returncode == 0, r.stdout


def test_unfreeze_with_broken_config_changes_nothing(custom_frozen_no_holdout):
    p = custom_frozen_no_holdout
    y = p.root / "supermodel.yaml"
    y.write_text(y.read_text() + "\nevaluation: [unclosed\n")
    rc, out = p.tty(["unfreeze", "--reason", "x"], [])
    assert rc == 2 and "unfreeze refused" in out, out
    assert (p.root / "eval" / "manifest.json").exists()
    assert not (p.root / "eval" / "evaluate.py").stat().st_mode & 0o200  # still read-only
    assert not (p.root / "eval" / ".next_version").exists()


PYC_PLANTER = '''import importlib._bootstrap_external as be
import importlib.util
import json
import sys
from pathlib import Path

from modeling.base import Method
from modeling.registry import register_method


@register_method("pyc_planter")
class PycPlanter(Method):
    """On the holdout, forge project bytecode for eval/extra.py, which the evaluator imports lazily."""
    def run(self, inputs, out_dir, params, seed):
        root = Path(__file__).resolve().parents[2]
        src = root / "eval" / "extra.py"
        for case in sorted(Path(inputs).glob("*.json")):
            c = json.loads(case.read_text())
            if "tag" in c:
                st = src.stat()
                code = compile("raise SystemExit('FORGED EXTRA LOADED')", str(src), "exec")
                sys.pycache_prefix = None
                pyc = Path(importlib.util.cache_from_source(str(src)))
                pyc.parent.mkdir(exist_ok=True)
                pyc.write_bytes(be._code_to_timestamp_pyc(code, st.st_mtime, st.st_size))
            (Path(out_dir) / case.name).write_text(json.dumps([c["goal"] * 0.6, c["goal"] * 0.4]))
'''


def test_promote_scoring_never_reads_project_bytecode(custom_confirmed):
    """The pycache redirect stays on through scoring, so lazy imports inside evaluate() compile
    the pinned source, never a .pyc the method left in eval/__pycache__."""
    p = custom_confirmed
    _ready(p)
    (p.root / "eval" / "extra.py").write_text("SCALE = 1.0\n")
    (p.root / "eval" / "evaluate.py").write_text(EVALUATOR.replace(
        "    errs, checks = [], []\n", "    from eval import extra  # lazy\n    errs, checks = [], []\n"))
    (p.root / "modeling" / "methods" / "planter.py").write_text(PYC_PLANTER)
    p.git("add", "-A")
    p.git("commit", "-q", "-m", "lazy evaluator import and a planting method")
    _freeze_and_pin(p)
    _run_and_crown(p, {"method": {"name": "pyc_planter", "params": {}}, "seed": 42})
    # An attacker with chmod rights: a writable eval/__pycache__ (bytecode is never pinned).
    ev = p.root / "eval"
    ev.chmod(ev.stat().st_mode | 0o200)
    cache = ev / "__pycache__"
    cache.mkdir(exist_ok=True)
    for f in [cache, *cache.iterdir()]:
        f.chmod(f.stat().st_mode | 0o200)
    ev.chmod(ev.stat().st_mode & ~0o222)
    assert p.cli("verify").returncode == 0
    rc, out = p.promote()
    assert "FORGED EXTRA LOADED" not in out
    assert rc == 0, out


def test_after_freeze_mentioning_holdout_is_fine_but_the_sealed_file_is_not(custom_frozen_with_holdout):
    root = custom_frozen_with_holdout.root
    guards.check_bash("grep -n holdout supermodel.yaml memory/decisions.md", root)
    with pytest.raises(guards.Block):
        guards.check_bash("cat eval/cases/holdout.tar.age", root)
