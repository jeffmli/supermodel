"""Run a whole Supermodel project end to end with real models, unattended.

    python examples/run_demo.py churn            # or: diabetes, sales, all
    python examples/run_demo.py churn --out /tmp/demo

Steps: init (intake answers scripted) -> modeler confirms split/holdout/metric -> EDA
leak check -> freeze (typed into a pseudo-terminal) -> pin -> experiments -> crown the
best -> promote on the holdout -> wrap-up. The trust anchor (pin file, hooks, managed
settings) lives in a sandbox folder inside the run, so no sudo is needed. The finished
project is left on disk to explore.
"""
from __future__ import annotations

import argparse
import json
import shutil
import stat
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import yaml  # noqa: E402

from catalog import EXAMPLES  # noqa: E402
from supermodel.testing.project import PASSPHRASE, Project, base_env  # noqa: E402


def say(msg=""):
    print(msg, flush=True)


def step(n, title):
    say(f"\n━━ {n}. {title} " + "━" * max(3, 60 - len(title)))


def make_writable(path: Path):
    for p in [path, *path.rglob("*")]:
        if not p.is_symlink():
            p.chmod(p.stat().st_mode | stat.S_IWUSR)


def init_project(name: str, root: Path, anchor: Path) -> Project:
    ex = EXAMPLES[name]
    (root / "data").mkdir(parents=True)
    ex["data"]().to_parquet(root / "data" / ex["file"], index=False)
    env = base_env(anchor)
    p = Project(root, name, env)
    answers = root.parent / f"{name}-answers.json"
    answers.write_text(json.dumps(ex["answers"]))
    i = ex["init"]
    args = ["init", "--data", f"data/{ex['file']}", "--task", i["task"], "--target", i["target"],
            "--answers", str(answers), "--project-id", f"example-{name}-{root.parent.name}"]
    for k in ("entity_col", "time_col", "series_col"):
        if i.get(k):
            args += [f"--{k.replace('_', '-')}", i[k]]
    r = p.cli("--root", str(root), *args)
    if r.returncode:
        raise SystemExit(r.stdout + r.stderr)
    say(r.stdout.strip())
    return p


def confirm(p: Project, name: str):
    """The modeler reviews the suggestions and writes the confirmed sections (no markers)."""
    cfg = yaml.safe_load((p.root / "supermodel.yaml").read_text())
    cfg.update(EXAMPLES[name]["confirmed"])
    cfg["run"] = {"timeout_s": 600}
    (p.root / "supermodel.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    p.git("commit", "-qam", "modeler: confirm split, holdout and metric")
    for sec in ("split", "holdout", "metric"):
        say(f"  {sec}: {json.dumps(cfg[sec])}")


def run_demo(name: str, out: Path) -> Path:
    ex = EXAMPLES[name]
    run_dir = out / name
    if run_dir.exists():
        make_writable(run_dir)
        shutil.rmtree(run_dir)
    root, anchor = run_dir / "project", run_dir / "sandbox-anchor"
    anchor.mkdir(parents=True)
    say(f"\n{ex['summary']}\nProject: {root}")

    step(1, "Init (intake answers scripted)")
    p = init_project(name, root, anchor)

    step(2, "Modeler confirms the evaluation design")
    confirm(p, name)

    step(3, "Install guards into the sandbox anchor")
    r = p.cli("install", "--project", str(root))
    say(r.stdout.strip())

    step(4, "Freeze (typed confirmation + passphrase in a pseudo-terminal) and pin")
    rc, log = p.freeze()
    if rc:
        raise SystemExit(log)
    m = json.loads((root / "eval" / "manifest.json").read_text())
    say(f"  eval v{m['eval_version']}: dev {m['row_counts']['dev']} rows, holdout {m['row_counts']['holdout']} rows "
        f"(encrypted), {m['summary']['folds'].__len__()} folds")
    say("  " + p.pin().stdout.strip())

    step(5, "EDA overview on dev rows: leakage flags")
    flags = p.py("""
        from supermodel import eda
        print(json.dumps(eda.leak_flags(eda.load('.'))))
    """)
    for f in flags:
        say(f"  FLAG {f['column']}: {f['why']}")
    if not flags:
        say("  no leakage flags")
    drop = ex["drop"]
    if drop:
        say(f"  -> the modeler drops {drop} from every experiment")

    step(6, "Experiments (runner trains per fold, scores with eval/evaluate.py, writes the ledger)")
    ids = []
    for hypothesis, parent_idx, cfg in ex["experiments"]:
        cfg = {"model_class": "tabular", **json.loads(json.dumps(cfg)), "seed": 42}
        if drop:
            cfg["steps"] = [{"name": "drop_columns", "params": {"cols": drop}}] + cfg["steps"]
        parent = ids[parent_idx - 1] if parent_idx else None
        eid = p.new_experiment(f"e{len(ids) + 1}", hypothesis, config=cfg, parent=parent)
        ids.append(eid)
        r = p.run(eid)
        say("  " + (r.stdout.strip() or r.stderr.strip().splitlines()[-1]).replace("\n", "\n  "))
    # a seed-only rerun of the best: should be within noise, not an improvement
    from supermodel import memory
    best = memory.facts(root)["best"]["id"]  # the highest-scoring run, as `supermodel status` reports it
    eid = p.new_experiment("seed", f"{best} again with seed 7 (noise check)", parent=best, changes={"seed": 7})
    say("  " + p.run(eid).stdout.strip())

    step(7, f"Modeler crowns the best ({best})")
    rc, log = p.crown(best, "best CV score in the demo")
    say("  " + (log.strip().splitlines()[-2] if rc == 0 else log))
    ch = json.loads((root / "champion" / "champion.json").read_text())
    say(f"  final refit n_iterations = {ch['n_iterations']} (median per-fold best_iteration, scaled to all dev rows)")

    step(8, "Modeler promotes: one holdout read")
    rc, log = p.promote(PASSPHRASE)
    for line in log.splitlines():
        if line.startswith(("Holdout ", "WARNING")) and "passphrase" not in line:
            say("  " + line)

    step(9, "Wrap-up and status")
    p.cli("wrap-up", "--next", "try interaction features")
    say(p.cli("status").stdout)
    say(f"Explore it:  cd {root} && cat experiments/ledger.tsv memory/decisions.md")
    return root


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("example", choices=[*EXAMPLES, "all"])
    ap.add_argument("--out", default=str(HERE / "runs"), help="where to put the run (default: examples/runs/)")
    a = ap.parse_args(argv)
    for name in (EXAMPLES if a.example == "all" else [a.example]):
        run_demo(name, Path(a.out).resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
