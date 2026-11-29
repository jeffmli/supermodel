"""Drive a whole synthetic project end to end, the way a modeler and Claude would.

Modeler-run commands (freeze, crown, promote) are driven through a pseudo-terminal
with a test passphrase. The trust anchor lives in a temporary directory
(SUPERMODEL_PIN_ROOT etc.) with SUPERMODEL_TEST_MODE=1 standing in for sudo.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from supermodel.testing import data as D

PASSPHRASE = "correct horse battery staple"

SPECS = {
    "synth_classification": {
        "init": {"task_type": "classification", "target": "churned", "entity_col": "user_id"},
        "split": {"policy": "stratified_group", "group_col": "user_id", "stratify_col": "churned", "n_folds": 5, "seed": 42},
        "holdout": {"method": "stratified_group", "frac": 0.15, "seed": 42},
        "metric": {"primary": "roc_auc", "aggregation": "fold_mean", "direction": "higher", "secondary": ["log_loss", "pr_auc"]},
        "tolerance": 0.03, "noise_frac": 0.3, "drop": ["leak_score"],
    },
    "synth_regression": {
        "init": {"task_type": "regression", "target": "y", "entity_col": "entity_id"},
        "split": {"policy": "group", "group_col": "entity_id", "n_folds": 5},
        "holdout": {"method": "group", "frac": 0.15, "seed": 42},
        "metric": {"primary": "rmse", "aggregation": "fold_mean", "direction": "lower", "secondary": ["mae", "r2"]},
        "tolerance": 1.0, "noise_frac": 0.2, "drop": ["y_lag1"],
    },
    "synth_ranking": {
        "init": {"task_type": "ranking", "target": "relevance", "query_col": "query_id", "id_cols": ["item_id"]},
        "split": {"policy": "group", "group_col": "query_id", "n_folds": 5},
        "holdout": {"method": "group", "frac": 0.15, "seed": 42},
        "metric": {"primary": "ndcg@10", "aggregation": "fold_mean", "direction": "higher", "secondary": ["map@10", "recall@10"]},
        "tolerance": 0.03, "noise_frac": 0.1, "drop": [],
    },
    "synth_forecasting": {
        "init": {"task_type": "forecasting", "target": "sales", "time_col": "date", "series_col": "series_id",
                 "entity_col": "series_id"},
        "split": {"policy": "time", "time_col": "date", "scheme": "expanding", "n_folds": 3, "val_window": "90d",
                  "gap": "7d", "min_train": "365d", "max_feature_lag": "7d"},
        "holdout": {"method": "last_window", "window": "90d"},
        "metric": {"primary": "wape", "aggregation": "fold_mean", "direction": "lower", "secondary": ["mase", "bias"]},
        "tolerance": 0.01, "noise_frac": 0.02, "drop": ["future_mean_7"],
        "baseline_params": {"series_col": "series_code", "order_col": "t_idx", "window": 28},
    },
}

FAKES_MODULE = '''"""Test-suite fakes, registered into this project's registry."""
from modeling import registry
from supermodel.testing.fakes import register_all

register_all(registry)
'''


def base_env(anchor: Path) -> dict:
    env = dict(os.environ)
    env.update({
        "SUPERMODEL_TEST_MODE": "1",
        "SUPERMODEL_PIN_ROOT": str(anchor / "pins"),
        "SUPERMODEL_USER_ROOT": str(anchor / "user"),
        "SUPERMODEL_HOOKS_DIR": str(anchor / "hooks"),
        "SUPERMODEL_MANAGED_SETTINGS": str(anchor / "managed-settings.json"),
        "CLAUDE_CONFIG_DIR": str(anchor / "claude-config"),  # never touch the real ~/.claude
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_AUTHOR_NAME": "Supermodel Test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Supermodel Test", "GIT_COMMITTER_EMAIL": "test@example.invalid",
        "PATH": str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", ""),
    })
    return env


@dataclass
class Project:
    root: Path
    dataset: str
    env: dict
    ids: dict = field(default_factory=dict)
    promote_calls: int = 0

    # -------------------------------------------------------------- creation
    @classmethod
    def create(cls, base: Path, dataset: str, anchor: Path | None = None, confirm: bool = True,
               install_hooks: bool = True) -> "Project":
        root = Path(base) / dataset
        root.mkdir(parents=True)
        anchor = anchor or Path(base) / "anchor"
        anchor.mkdir(exist_ok=True)
        env = base_env(anchor)
        (root / "data").mkdir(exist_ok=True)
        D.frame(dataset).to_parquet(root / "data" / f"{dataset}.parquet", index=False)
        spec = SPECS[dataset]["init"]
        args = [sys.executable, "-m", "supermodel.cli", "--root", str(root), "init", "--data", f"data/{dataset}.parquet",
                "--task", spec["task_type"], "--target", spec["target"], "--project-id", f"test-{dataset}",
                "--trust", "strict"]
        for k in ("entity_col", "time_col", "query_col", "series_col"):
            if spec.get(k):
                args += [f"--{k.replace('_', '-')}", spec[k]]
        if spec.get("id_cols"):
            args += ["--id-cols", ",".join(spec["id_cols"])]
        p = cls(root, dataset, env)
        p.check(args)
        (root / "modeling" / "estimators" / "testing_fakes.py").write_text(FAKES_MODULE)
        if confirm:
            p.confirm_config()
        p.git("add", "-A")
        p.git("commit", "-q", "-m", "test setup")
        if install_hooks:
            p.check([sys.executable, "-m", "supermodel.cli", "install", "--project", str(root)])
        return p

    def confirm_config(self, **overrides):
        """Act as the modeler: replace the suggested sections with confirmed ones, no markers."""
        spec = SPECS[self.dataset]
        cfg = yaml.safe_load((self.root / "supermodel.yaml").read_text())
        cfg["split"], cfg["holdout"], cfg["metric"] = spec["split"], spec["holdout"], spec["metric"]
        cfg["promote"] = {"tolerance": spec["tolerance"], "max_holdout_reads": 5}
        cfg["run"] = {"timeout_s": 300}
        cfg.update(overrides)
        (self.root / "supermodel.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    # -------------------------------------------------------------- shell helpers
    def run_cmd(self, args, **kw) -> subprocess.CompletedProcess:
        kw.setdefault("capture_output", True)
        kw.setdefault("text", True)
        kw.setdefault("env", self.env)
        return subprocess.run(args, cwd=self.root, **kw)

    def check(self, args, **kw):
        r = self.run_cmd(args, **kw)
        if r.returncode != 0:
            raise RuntimeError(f"{args} failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
        return r

    def git(self, *args):
        return self.check(["git", *args]).stdout

    def cli(self, *args, **kw):
        return self.run_cmd([sys.executable, "-m", "supermodel.cli", *args], **kw)

    def py(self, code: str) -> object:
        """Run Python in the project root (fresh process) and return its JSON stdout."""
        prelude = "import sys, json; sys.path.insert(0, '.')\n"
        r = self.check([sys.executable, "-c", prelude + textwrap.dedent(code)])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def tty(self, args: list[str], script: list[tuple[str, str]], timeout: int = 300):
        """Run a modeler command in a pseudo-terminal, answering prompts in order."""
        import pexpect
        child = pexpect.spawn(sys.executable, ["-m", "supermodel.cli", *args], cwd=str(self.root), env=self.env,
                              encoding="utf-8", timeout=timeout)
        log = []
        for prompt, answer in script:
            if child.expect([prompt, pexpect.EOF]) == 1:  # the command exited (e.g. refused) before asking
                log.append(child.before)
                child.close()
                return child.exitstatus, "".join(log)
            log.append(child.before + child.after)
            child.sendline(answer)
        child.expect(pexpect.EOF)
        log.append(child.before)
        child.close()
        return child.exitstatus, "".join(log)

    # -------------------------------------------------------------- modeler commands
    def freeze(self, passphrase: str = PASSPHRASE):
        return self.tty(["freeze"], [("Type 'freeze'", "freeze"), ("Holdout passphrase", passphrase),
                                     ("Repeat passphrase", passphrase)])

    def freeze_custom(self, passphrase: str = PASSPHRASE):
        """Freeze a custom project: confirm, then the passphrase only when there are holdout cases
        to seal (tty returns early if the command exits before a prompt)."""
        return self.freeze(passphrase)

    def pin(self, reason="initial freeze"):
        return self.cli("pin", "--reason", reason)

    def crown(self, exp_id: str, reason: str):
        return self.tty(["crown", exp_id, "--reason", reason], [])

    def promote(self, passphrase: str = PASSPHRASE):
        self.promote_calls += 1
        return self.tty(["promote"], [("Holdout passphrase", passphrase)])

    # -------------------------------------------------------------- experiments
    def new_experiment(self, role: str, hypothesis: str, config: dict | None = None, parent: str | None = None,
                       changes: dict | None = None) -> str:
        from supermodel import experiments
        d = experiments.create(self.root, hypothesis, parent=parent, config=config, changes=changes)
        eid = d.name.split("-")[0]
        self.ids[role] = eid
        return eid

    def run(self, eid: str) -> subprocess.CompletedProcess:
        return self.run_cmd([sys.executable, "runner/run.py", eid])

    def ledger(self) -> list[dict]:
        with (self.root / "experiments" / "ledger.tsv").open(newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    def row(self, role: str) -> dict:
        eid = self.ids[role]
        return next(r for r in self.ledger() if r["id"] == eid)

    def results(self, role: str) -> dict:
        from supermodel.experiments import find
        return json.loads((find(self.root, self.ids[role]) / "results.json").read_text())

    def exp_dir(self, role: str) -> Path:
        from supermodel.experiments import find
        return find(self.root, self.ids[role])


# ------------------------------------------------------------------ the scripted flow
def exp_configs(dataset: str) -> dict:
    spec = SPECS[dataset]
    target = spec["init"]["target"]
    drop = [{"name": "drop_columns", "params": {"cols": spec["drop"]}}] if spec["drop"] else []
    es = {"inner_frac": 0.15, "patience": 20, "refit": True, "scale_iterations": True}

    def cfg(steps, est, seed=42, **extra):
        return {"model_class": "tabular", "steps": steps, "estimator": est, "seed": seed, **extra}
    fake = lambda name, **params: {"name": name, "params": params}  # noqa: E731
    return {
        "constant": cfg([], fake("constant")),
        "lightgbm_es": cfg(drop + [{"name": "ordinal_encode"}],
                           {"name": "lightgbm", "params": {"n_estimators": 400, "learning_rate": 0.1, "num_leaves": 15},
                            "early_stopping": es}),
        "recording": cfg([{"name": "recording_step"}], {**fake("recording_estimator"), "early_stopping": es}),
        "shuffled": cfg([], fake("shuffled", dataset=dataset)),
        "malformed_values": cfg([], fake("malformed", mode="out_of_range")),
        "malformed_missing": cfg([], fake("malformed", mode="missing_rows")),
        "malformed_duplicates": cfg([], fake("malformed", mode="duplicate_ids")),
        "crashing": cfg([], fake("crashing", crash_on_fold=min(3, len_folds(dataset) - 1))),
        "leaky_step": cfg([{"name": "leaky_step", "params": {"target": target}}], fake("constant")),
        "val_peeking": cfg([], {**fake("val_peeking"), "early_stopping": es}),
        "better_by": cfg([], {**fake("better_by", dataset=dataset, noise_frac=spec["noise_frac"]), "early_stopping": es}),
        "slow": cfg([], fake("slow", seconds=30), timeout_s=3),
        "oracle": cfg([], fake("oracle", dataset=dataset)),
    }


def len_folds(dataset: str) -> int:
    return SPECS[dataset]["split"]["n_folds"]


def full_flow(base: Path, dataset: str, with_slow: bool = False) -> Project:
    """init -> freeze -> pin -> E001 baseline -> fake experiments -> crown -> promote -> wrap-up."""
    p = Project.create(base, dataset)
    rc, out = p.freeze()
    if rc != 0:
        raise RuntimeError(f"freeze failed:\n{out}")
    r = p.pin()
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    cfgs = exp_configs(dataset)
    from supermodel.experiments import baseline_config
    base_changes = baseline_config(SPECS[dataset]["init"]["task_type"])
    if SPECS[dataset]["drop"]:  # the EDA overview flags the planted leak; the modeler drops it
        base_changes["steps"] = [{"name": "drop_columns", "params": {"cols": SPECS[dataset]["drop"]}}] + base_changes["steps"]
    if SPECS[dataset].get("baseline_params"):
        base_changes["estimator"] = {"name": "naive_forecast", "params": SPECS[dataset]["baseline_params"]}
    p.new_experiment("baseline", "baseline for the task type", changes=base_changes)
    p.run(p.ids["baseline"])
    order = ["constant", "lightgbm_es", "recording", "shuffled", "malformed_values", "malformed_missing",
             "malformed_duplicates", "crashing", "leaky_step", "val_peeking", "better_by"]
    if with_slow:
        order.append("slow")
    for role in order:
        eid = p.new_experiment(role, f"fake: {role.replace('_', ' ')}", config=cfgs[role], parent=p.ids["baseline"])
        p.run(eid)
    # SeedOnlyChange: same as better_by except the seed
    from supermodel.testing.fakes import seed_only_change
    seed_cfg = seed_only_change(cfgs["better_by"], 7)
    eid = p.new_experiment("seed_only", "better_by again with seed 7", config=seed_cfg, parent=p.ids["better_by"])
    p.run(eid)
    eid = p.new_experiment("oracle", "fake: oracle", config=cfgs["oracle"], parent=p.ids["baseline"])
    p.run(eid)
    rc, out = p.crown(p.ids["better_by"], "best fake with early stopping")
    if rc != 0:
        raise RuntimeError(f"crown failed:\n{out}")
    p.crown_output = out
    rc, out = p.promote()
    p.promote_rc, p.promote_output = rc, out
    p.cli("wrap-up", "--next", "investigate the oracle gap")
    return p
