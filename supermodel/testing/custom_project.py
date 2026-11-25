"""Drive a whole custom-kind project end to end (revenue-breakdown toy)."""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from supermodel.testing.project import PASSPHRASE, Project, base_env
from supermodel.testing.revenue import REVENUE_EVALUATOR, REVENUE_METHODS, make_cases


@dataclass
class CustomProject(Project):
    with_holdout: bool = False

    @classmethod
    def create(cls, base: Path, name: str, with_holdout: bool, anchor: Path | None = None) -> "CustomProject":
        root = Path(base) / name
        root.mkdir(parents=True)
        anchor = anchor or Path(base) / f"anchor-{name}"
        anchor.mkdir(exist_ok=True)
        p = cls(root, name, base_env(anchor), with_holdout=with_holdout)
        cli = [sys.executable, "-m", "supermodel.cli", "--root", str(root)]
        p.check([*cli, "init", "--project-id", f"test-{name}"])
        p.check([*cli, "configure", "--kind", "custom", "--primary", "goal_error", "--direction", "lower"])
        make_cases(root / "eval" / "cases" / "dev", 12, 0)
        if with_holdout:
            make_cases(root / "eval" / "cases" / "holdout", 4, 1)
        (root / "modeling" / "methods" / "testing_methods.py").write_text(REVENUE_METHODS)
        (root / "eval" / "evaluate.py").write_text(REVENUE_EVALUATOR)
        cfg_path = root / "supermodel.yaml"
        text = re.sub(r"[ ]*# suggested:[^\n]*", "", cfg_path.read_text())
        assert "# suggested:" not in text
        cfg_path.write_text(text)
        p.git("add", "-A")
        p.git("commit", "-q", "-m", "test setup")
        p.check([sys.executable, "-m", "supermodel.cli", "install", "--project", str(root)])
        return p

    def freeze_custom(self, passphrase: str = PASSPHRASE):
        script = [("Type 'freeze'", "freeze")]
        if self.with_holdout:
            script += [("Holdout passphrase", passphrase), ("Repeat passphrase", passphrase)]
        return self.tty(["freeze"], script)

    def results_by_id(self, eid: str) -> dict:
        return json.loads((self.exp_dir_by_id(eid) / "results.json").read_text())

    def exp_dir_by_id(self, eid: str) -> Path:
        from supermodel.experiments import find
        return find(self.root, eid)

    def method_experiment(self, method: str, hypothesis: str, seed: int = 42, parent: str | None = None,
                          **extra) -> str:
        cfg = {"method": {"name": method, "params": {}}, "seed": seed, **extra}
        from supermodel import experiments
        d = experiments.create(self.root, hypothesis, parent=parent, config=cfg)
        return d.name.split("-")[0]


def custom_flow(base: Path, name: str, with_holdout: bool) -> CustomProject:
    p = CustomProject.create(base, name, with_holdout)
    rc, out = p.freeze_custom()
    if rc != 0:
        raise RuntimeError(f"freeze failed:\n{out}")
    r = p.pin()
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    steps = [("proportional", "proportional split", 42, None),
             ("trend", "linear trend split", 42, "E001"),
             ("broken_sum", "proportional times 1.1", 42, "E001"),
             ("crashing", "a method that raises", 42, "E001"),
             ("silent", "a method that writes nothing", 42, "E001"),
             ("trend", "trend with seed 7", 7, "E002"),
             ("sleeper", "a method that outlives its timeout", 42, "E001", {"timeout_s": 1})]
    for method, hyp, seed, parent, *extra in steps:
        eid = p.method_experiment(method, hyp, seed, parent, **(extra[0] if extra else {}))
        p.run(eid)
    rc, out = p.crown("E002", "best split on the dev cases")
    if rc != 0:
        raise RuntimeError(f"crown failed:\n{out}")
    p.crown_output = out
    p.promote_calls += 1
    rc, out = p.tty(["promote"], [("Holdout passphrase", PASSPHRASE)] if with_holdout else [])
    p.promote_rc, p.promote_output = rc, out
    p.cli("wrap-up", "--next", "try seasonality")
    return p
