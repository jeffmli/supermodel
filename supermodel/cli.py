"""The `supermodel` command.

Modeler-run (terminal; sudo or passphrase where noted):
  supermodel freeze | sudo supermodel pin --reason ... | supermodel crown E### --reason ...
  supermodel promote | sudo supermodel unfreeze --reason ... | sudo supermodel install --project PATH
  sudo supermodel remove-machine-policy   (undo the machine-wide policy older versions installed)
  supermodel selftest
Agent-usable helpers (called by the slash commands):
  supermodel init | configure | profile | check | verify | deps | new-experiment | eda | status | state | wrap-up
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from supermodel import paths


def _root(args) -> Path:
    return paths.require_project_root(getattr(args, "root", None))


def _kind_opts(a) -> dict:
    """Kind flags -> configure options (None when not given). Supervised: --data/--task/--target/...;
    custom: --primary/--direction and an optional --data."""
    return {"source": a.data, "task_type": a.task, "target": a.target,
            "id_cols": a.id_cols.split(",") if a.id_cols else None, "entity_col": a.entity_col,
            "time_col": a.time_col, "query_col": a.query_col, "series_col": a.series_col,
            "primary": a.primary, "direction": a.direction}


def _render_overview(root: Path) -> None:
    """Best effort: render eda/00-overview.py to a static HTML page the modeler can click open."""
    from supermodel import eda
    nb = root / "eda" / "00-overview.py"
    if not nb.exists():
        return
    try:
        html = eda.render(nb)
        print(f"Overview notebook rendered: {html.relative_to(root.resolve())} (open it in a browser)")
    except Exception as exc:  # noqa: BLE001 - a failed render never blocks setup
        print(f"Note: could not render {nb.relative_to(root)} yet ({str(exc).splitlines()[0]}). "
              f"Run `supermodel eda --render {nb.relative_to(root)}` later.")


def _print_configured(out: dict, root: Path) -> None:
    from supermodel import scaffold
    for sec, (val, reason) in (out.get("suggestions") or {}).items():
        print(f"  suggested {sec}: {json.dumps(val)}\n    why: {reason}")
    _render_overview(root)
    steps = scaffold.INSTALL_STEPS_STANDARD if paths.standard(root) else scaffold.INSTALL_STEPS
    print(steps.format(root=root.resolve()))


def _install_user_commands() -> None:
    from supermodel import install
    for path in install.install_user_commands():
        print(f"Installed the Claude Code command {path.stem!r} -> {path}")


def cmd_init(a):
    from supermodel import scaffold
    answers = json.loads(Path(a.answers).read_text()) if a.answers else None
    brief = Path(a.brief).read_text() if a.brief else None
    if a.name and a.here:
        print("Give a project name or --here, not both.", file=sys.stderr)
        return 2
    if not a.name and not a.here and not a.root:
        print("supermodel init needs a project name: `supermodel init my-project` creates ./my-project.\n"
              f"To make this folder ({Path.cwd()}) the project instead, run `supermodel init --here`.", file=sys.stderr)
        return 2
    root = Path(a.root or os.getcwd())
    opts = {k: v for k, v in _kind_opts(a).items() if v is not None}
    if a.name:
        if Path(a.name).name != a.name or a.name in (".", ".."):
            print(f"Project name '{a.name}' must be a plain folder name (no slashes).", file=sys.stderr)
            return 2
        # A --data path is given relative to where the command runs, not to the new folder.
        src = opts.get("source")
        if src and not Path(src).is_absolute() and (root / src).exists():
            opts["source"] = str((root / src).resolve())
        root = root / a.name
        root.mkdir(parents=True, exist_ok=True)
    try:
        out = scaffold.init_project(root, kind=a.kind, brief=brief, answers=answers, project_id=a.project_id,
                                    trust=a.trust, **opts)
    except (scaffold.AlreadyInitialized, scaffold.ConfigureRefused, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    _install_user_commands()
    if not a.no_venv and not paths.test_mode():
        from supermodel import venv
        venv.ensure(root)  # a failure here never fails init; `supermodel env` retries
    if a.trust == "standard":
        from supermodel import install
        install.install_project_hooks(root)
        scaffold._git_commit_all(root, "guards: project hooks (trust: standard)")
    if a.kind is None and not opts:
        if a.name:
            print(f"Created {root.resolve()}. Next: cd {shlex.quote(a.name)}")
        print(f"Created blank Supermodel project {out['project_id']} (kind not set).\n"
              "Open your coding agent here and describe what you want to build. See AGENTS.md for startup."
              + ("" if a.trust == "standard" else
                 f"\nFor the strict guards (this project only): sudo supermodel install --project \"{root.resolve()}\""))
        return 0
    print(f"Scaffolded Supermodel project {out['project_id']}" + (f" in {root.resolve()}" if a.name else "") + ".")
    _print_configured(out, root)
    return 0


def cmd_configure(a):
    from supermodel import scaffold
    answers = json.loads(Path(a.answers).read_text()) if a.answers else None
    brief = Path(a.brief).read_text() if a.brief else None
    root = _root(a)
    opts = {k: v for k, v in _kind_opts(a).items() if v is not None}
    try:
        out = scaffold.configure(root, a.kind, brief=brief, answers=answers, force=a.force, **opts)
    except (scaffold.ConfigureRefused, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"Configured kind {a.kind}.")
    _print_configured(out, root)
    return 0


def cmd_profile(a):
    from supermodel.profile import render_profile, schema_profile
    prof = schema_profile(a.path, a.target)
    print(json.dumps(prof, indent=2, default=str) if a.json else render_profile(prof))
    return 0


def cmd_check(a):
    from supermodel import config as C
    from supermodel import kinds
    from supermodel.modeler import _strip_markers, _suggestions
    root = _root(a)
    try:
        text = C.read_text(root)
        cfg = C.validate(C.parse(_strip_markers(text)), complete=True)
    except C.ConfigError as exc:
        print(f"Not ready to freeze: {exc}")
        return 1
    blockers = kinds.for_config(cfg).freeze_blockers(root)
    if blockers:
        print("Not ready to freeze:\n  " + "\n  ".join(blockers))
        return 1
    pending = list(dict.fromkeys(s for s, _ in _suggestions(text)))
    confirm = (f" It will show the suggested {', '.join(pending)} for them to accept or edit." if pending else "")
    print("supermodel.yaml is complete. `supermodel freeze` without a terminal runs every freeze check; the "
          "modeler's own `supermodel freeze` freezes, installs the guards if needed and pins, with one sudo prompt."
          + confirm)
    return 0


def cmd_deps(a):
    from supermodel import config as C
    from supermodel import deps
    cfg = C.parse(C.read_text(_root(a)))
    declared = cfg.get("dependencies") or []
    bad = deps.problems_in(declared) if declared else None
    if bad:
        print(f"dependencies: {bad}", file=sys.stderr)
        return 2
    if not declared:
        print("No dependencies declared. Add a `dependencies:` list to supermodel.yaml for packages the "
              "project's model code imports beyond supermodel's own.")
        return 0
    msg = deps.refusal(cfg)
    print(msg or f"All {len(declared)} declared dependencies are installed ({sys.executable}).")
    return 1 if msg else 0


def cmd_verify(a):
    from supermodel import integrity
    problems = integrity.verify(_root(a))
    if problems:
        print("MISMATCH:\n  " + "\n  ".join(problems))
        return 1
    print("pin and manifest match")
    return 0


def cmd_freeze(a):
    from supermodel import modeler
    return modeler.freeze(_root(a), accept_suggestions=a.accept_suggestions, check=a.check)


def cmd_pin(a):
    from supermodel import modeler
    root = _root(a)
    if a.install:
        if not (paths.test_mode() or paths.is_root() or paths.standard(root)):
            print("`supermodel pin --install` writes root-owned files; run it with sudo.", file=sys.stderr)
            return 2
        return modeler.install_and_pin(root, a.reason)
    return modeler.pin(root, a.reason)


def cmd_crown(a):
    from supermodel import modeler
    return modeler.crown(_root(a), a.experiment, a.reason)


def cmd_promote(a):
    from supermodel import modeler
    return modeler.promote(_root(a), a.extra)


def cmd_unfreeze(a):
    from supermodel import modeler
    return modeler.unfreeze(_root(a), a.reason)


def cmd_install(a):
    from supermodel import install
    project = Path(a.project) if a.project else paths.find_project_root(a.root or os.getcwd())
    return install.install(project)


def cmd_remove_machine_policy(a):
    from supermodel import install
    return install.remove_machine_policy()


def _warn_legacy_machine_policy(argv) -> None:
    """Older strict installs left a machine-wide Claude Code policy that switches off every project's
    own hooks. Say so on every command until it's gone."""
    if argv[:1] == ["remove-machine-policy"]:
        return
    from supermodel import install
    p = install.legacy_machine_policy()
    stale = install.stale_strict_hooks(paths.find_project_root(os.getcwd()))
    if stale:
        print(f"NOTE: this strict project's guard hooks ({stale}) are from an older Supermodel than the one installed. "
              "The modeler refreshes them with `sudo supermodel install --project .`, then re-pins with "
              "`sudo supermodel pin --reason \"refresh guards\"`.", file=sys.stderr)
    if p is not None:
        print(f"WARNING: {p} is a machine-wide Claude Code policy left by an older Supermodel install. It turns "
              "off every project's own hooks on this machine (including standard-trust projects' guards). "
              "Remove it: `sudo supermodel remove-machine-policy`, then `sudo supermodel install --project PATH` "
              "in each strict project.", file=sys.stderr)


def cmd_new_experiment(a):
    import yaml
    from supermodel import experiments
    root = _root(a)
    changes = yaml.safe_load(a.set) if a.set else None
    d = experiments.create(root, a.hypothesis, parent=a.parent, changes=changes, expected_effect=a.expected or "")
    print(d.relative_to(root))
    return 0


def cmd_eda(a):
    from supermodel import eda
    root = _root(a)
    if a.render:
        nb = Path(a.render)
        nb = nb if nb.is_absolute() else Path.cwd() / nb
    elif a.question:
        nb = eda.new_eda(root, a.question)
        print(nb.relative_to(root))
    else:
        print("give a question, or --render <notebook.py>", file=sys.stderr)
        return 2
    edit_command = shlex.join(["marimo", "edit", "--no-sandbox", str(nb.resolve())])
    if a.no_render:
        print(f"Open the editable notebook:\n{edit_command}")
        return 0
    try:
        html = eda.render(nb)
    except Exception as exc:  # noqa: BLE001
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Rendered {html} (open it in a browser)")
    summary = eda.summarize_html(html)
    if summary:
        print("What each cell shows (text summary, so there's no need to open the page or images):\n" + summary)
    print(f"Open the editable notebook:\n{edit_command}")
    _print_review(root, str(nb))
    return 0


def cmd_look(a):
    from supermodel import look
    code = sys.stdin.read() if a.code == "-" else a.code
    try:
        print(look.look(_root(a), a.question, code, a.max_chars), end="")
    except look.LookRefused as exc:
        print(f"look refused: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - a broken snippet is the agent's to fix, shown briefly
        print(f"look failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_run(a):
    """Run one experiment with this interpreter (the one that has supermodel installed)."""
    import subprocess
    from supermodel import memory
    root = _root(a)
    before = {r["id"] for r in memory.ledger_rows(root)}
    # run.py's own summary lines are replaced by one run card per new ledger row (a stale
    # champion's re-score runs first); refusals go to stderr, which passes straight through.
    r = subprocess.run([sys.executable, str(root / "runner" / "run.py"), a.experiment], cwd=root,
                       stdout=subprocess.PIPE, text=True)
    new = [row["id"] for row in memory.ledger_rows(root) if row["id"] not in before]
    if not new:
        print(r.stdout, end="")
        if r.returncode != 3:  # a refused run wrote nothing worth reviewing
            _print_review(root, a.experiment)
        return r.returncode
    own = tuple(f"{eid}:" for eid in new) + ("Note: the new best",)
    rest = [line for line in r.stdout.splitlines() if line.strip() and not line.startswith(own)]
    if rest:
        print("\n".join(rest) + "\n")
    for i, eid in enumerate(new):
        print(("\n" if i else ""), end="")
        _print_review(root, eid)
    return r.returncode


def _print_review(root: Path, target: str) -> bool:
    """Print the run card for E### (the linked file tree before it has results) or a notebook's
    file tree; never fail the command over it."""
    from supermodel import experiments, review
    try:
        if target.endswith(".py"):
            nb = Path(target) if Path(target).is_absolute() else Path.cwd() / target
            print("\n" + review.for_notebook(root, nb, nb.with_suffix(".html")), end="")
            return True
        exp_dir = experiments.find(root, target)
        res = exp_dir / "results.json"
        if res.exists():
            print(review.run_card(root, exp_dir), end="")
            return True
        print("\n" + review.for_experiment(root, exp_dir), end="")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"(could not list the files for {target}: {exc})", file=sys.stderr)
        return False


def cmd_review(a):
    return 0 if _print_review(_root(a), a.target) else 2


def cmd_status(a):
    from supermodel import memory, splits
    root = _root(a)
    print(memory.status(root))
    for w in splits.drift_for_status(root):
        print(f"drift: {w}")
    return 0


def cmd_engine(a):
    from supermodel import scaffold
    root = _root(a)
    try:
        if a.diff:
            print(scaffold.engine_diff(root, a.diff) or f"{a.diff} matches the installed supermodel.")
            return 0
        if a.merged:
            scaffold.mark_merged(root, a.merged)
            print(f"Recorded {a.merged} as merged with the installed supermodel version.")
            return 0
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    stale = scaffold.stale_edited_engine_files(root)
    dirty = scaffold.package_dirty()
    if dirty:
        print("The installed supermodel checkout has uncommitted template changes; projects are not refreshed from it.")
    if not stale:
        print("Engine files are current (unedited ones update at the next freeze).")
        return 0
    print("Edited engine files whose supermodel template changed since (they block freeze):")
    for rel in stale:
        print(f"  {rel}   (supermodel engine --diff {rel})")
    return 1


def cmd_env(a):
    from supermodel import venv
    return venv.ensure(_root(a), recreate=a.recreate)


def cmd_notebook(a):
    from supermodel import venv
    root = _root(a)
    py = venv.python(root) if venv.python(root).exists() else Path(sys.executable)
    path = Path(a.path)
    if not path.exists():
        print(f"{path} does not exist; create one with `supermodel eda \"<question>\"`.", file=sys.stderr)
        return 2
    return subprocess.call([str(py), "-m", "marimo", "edit", str(path)], cwd=root)


def cmd_splits(a):
    import yaml

    from supermodel import config as C
    from supermodel import splits
    root = _root(a)
    try:
        if a.suggest:
            return splits.print_suggestions(root)
        changes = yaml.safe_load(a.set) if a.set else None
        if changes is not None and not isinstance(changes, dict):
            raise ValueError("--set takes a mapping with split and/or holdout")
        return splits.preview(root, changes)
    except (C.ConfigError, ValueError, OSError) as exc:
        print(f"Cannot preview splits: {exc}", file=sys.stderr)
        return 2


def cmd_backtest(a):
    from supermodel import backtest
    try:
        backtest.run(_root(a), a)
    except (ValueError, KeyError, OSError) as exc:
        print(f"Cannot run backtest: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_predict(a):
    root = _root(a)
    runner = root / "runner" / "predict.py"
    if not runner.is_file():
        print("Prediction requires a configured project with runner/predict.py (supervised projects include it).",
              file=sys.stderr)
        return 2
    model = a.model.resolve() if a.model else root / "champion" / "model"
    if not model.is_dir():
        print(f"No saved model at {model}. Crown an experiment or supply --model DIR.", file=sys.stderr)
        return 2
    if a.stdin and a.out:
        print("--stdin writes Parquet predictions to stdout; redirect stdout instead of using --out.", file=sys.stderr)
        return 2
    args = ["--model", str(model), "--meta-cols", a.meta_cols]
    args.extend(["--stdin"] if a.stdin else ["--data", str(a.data.resolve())])
    if a.out:
        args.extend(["--out", str(a.out.resolve())])
    if a.history:
        from supermodel import config as C
        target = a.target or ((C.parse(C.read_text(root)).get("task") or {}).get("target"))
        args.extend(["--history", str(a.history.resolve()), "--target", str(target)])
    return subprocess.call([sys.executable, str(runner), *args], cwd=root)


def cmd_report(a):
    from supermodel import reports
    try:
        if a.from_json:
            print(reports.markdown(json.loads(Path(a.from_json).read_text())), end="")
            return 0
        path = reports.save(_root(a), ids=a.experiments, title=a.title, decision=a.decision,
                            interpretation=a.interpretation, next_step=a.next_step, promotion=a.promotion)
    except (ValueError, KeyError, OSError) as exc:
        print(f"Cannot save review: {exc}", file=sys.stderr)
        return 2
    print(path)
    return 0


def cmd_state(a):
    from supermodel import memory
    print(memory.write_state(_root(a)).read_text())
    return 0


def cmd_wrap_up(a):
    from supermodel import memory
    text = Path(a.log).read_text() if a.log else None
    p = memory.wrap_up(_root(a), text, nxt=a.next or None, hypotheses=a.hypothesis or None,
                       questions=a.question or None, commit=not a.no_commit)
    print(p.read_text())
    return 0


def cmd_selftest(a):
    tests = paths.PACKAGE_DIR / "tests"
    return subprocess.call([sys.executable, "-m", "pytest", str(tests), "-q", *a.pytest_args])


def _add_kind_flags(p) -> None:
    p.add_argument("--data")
    p.add_argument("--task", choices=["classification", "regression", "ranking", "forecasting", "custom"])
    p.add_argument("--target")
    p.add_argument("--id-cols")
    p.add_argument("--entity-col")
    p.add_argument("--time-col")
    p.add_argument("--query-col")
    p.add_argument("--series-col")
    p.add_argument("--primary", help="custom: the score name eval/evaluate.py reports as primary")
    p.add_argument("--direction", choices=["higher", "lower"], help="custom: which way the primary score improves")
    p.add_argument("--brief", help="brief markdown to write to memory/brief.md")
    p.add_argument("--answers", help="JSON object of what you inferred, all keys optional, values one-line strings. "
                                     "Supervised: purpose, prediction_moment, target_definition, data, structure, "
                                     "cost_of_errors, current_approach, constraints, known_risks, context. Custom: "
                                     "purpose, inputs, outputs, how_judged, constraints, current_approach, context. "
                                     "They fill memory/brief.md and eval/spec.md; a missing key becomes an open "
                                     "question. Example: {\"purpose\": \"flag churners a month ahead\", "
                                     "\"prediction_moment\": \"the 1st of each month\"}")


def build_parser():
    from supermodel import kinds
    ap = argparse.ArgumentParser(prog="supermodel")
    ap.add_argument("--root", help="project root (default: search upward from cwd)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="create a blank project (kind flags also configure it in one step)")
    p.add_argument("name", nargs="?", help="the project's folder, created here (required unless --here)")
    p.add_argument("--here", action="store_true", help="make the current folder the project instead of a new one")
    _add_kind_flags(p)
    p.add_argument("--kind", choices=kinds.NAMES)
    p.add_argument("--project-id")
    p.add_argument("--no-venv", action="store_true", help="don't create the project's .venv (`supermodel env` later)")
    p.add_argument("--trust", choices=("standard", "strict"), default="standard",
                   help="standard (default): no sudo or passphrase; the agent freezes, crowns and promotes after "
                        "your approval in Claude Code. strict: root-owned pin and guards, modeler-only commands "
                        "in your terminal, holdout passphrase")
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser("configure", help="set the project's kind and config (run by /setup; repeatable until freeze)")
    p.add_argument("--kind", required=True, choices=kinds.NAMES)
    p.add_argument("--force", action="store_true", help="switch kind even if overlay files were edited or the ledger has rows")
    _add_kind_flags(p)
    p.set_defaults(fn=cmd_configure)

    p = sub.add_parser("profile", help="schema-only profile of a data file")
    p.add_argument("path")
    p.add_argument("--target")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_profile)

    sub.add_parser("check", help="is supermodel.yaml complete enough to freeze?").set_defaults(fn=cmd_check)
    sub.add_parser("verify", help="verify the pin and manifest").set_defaults(fn=cmd_verify)
    f = sub.add_parser("freeze", help="build splits, confirm, encrypt holdout (without a terminal: check only, "
                                      "writes nothing)")
    f.add_argument("--accept-suggestions", action="store_true",
                   help="accept every `# suggested:` value (the modeler confirmed them)")
    f.add_argument("--check", action="store_true", help="run every freeze check and stop; nothing is written")
    f.set_defaults(fn=cmd_freeze)

    p = sub.add_parser("pin", help="[modeler, sudo] write the root-owned pin file")
    p.add_argument("--reason", required=True)
    p.add_argument("--install", action="store_true",
                   help="first install the guards for this project if they aren't installed (what freeze runs)")
    p.set_defaults(fn=cmd_pin)

    p = sub.add_parser("crown", help="[modeler] make an experiment the champion")
    p.add_argument("experiment")
    p.add_argument("--reason", required=True)
    p.set_defaults(fn=cmd_crown)

    p = sub.add_parser("promote", help="[modeler, passphrase] score the champion on the holdout")
    p.add_argument("extra", nargs="*", help=argparse.SUPPRESS)
    p.set_defaults(fn=cmd_promote)

    p = sub.add_parser("unfreeze", help="[modeler, sudo] escape hatch: bump eval_version")
    p.add_argument("--reason", required=True)
    p.set_defaults(fn=cmd_unfreeze)

    p = sub.add_parser("install", help="[sudo] root-owned guard hooks for one strict project (nothing machine-wide)")
    p.add_argument("--project", help="the project (default: the one containing the current folder)")
    p.set_defaults(fn=cmd_install)
    sub.add_parser("remove-machine-policy",
                   help="[sudo] remove the machine-wide Claude Code policy older Supermodel versions installed"
                   ).set_defaults(fn=cmd_remove_machine_policy)

    p = sub.add_parser("new-experiment", help="create the next E### folder")
    p.add_argument("hypothesis")
    p.add_argument("--parent")
    p.add_argument("--expected")
    p.add_argument("--set", help="YAML mapping of config changes vs the parent")
    p.set_defaults(fn=cmd_new_experiment)

    p = sub.add_parser("eda", help="new EDA notebook (marimo .py), rendered to a static .html next to it")
    p.add_argument("question", nargs="?")
    p.add_argument("--render", metavar="NOTEBOOK", help="re-run an existing notebook and refresh its .html")
    p.add_argument("--no-render", action="store_true", help="create the notebook without running it")
    p.set_defaults(fn=cmd_eda)

    p = sub.add_parser("look", help="quick answer from dev data: run a pandas snippet, print the result (no notebook)",
                       description="Runs a snippet with the allowed data loaded and prints its output and the value "
                                   "of its last line. Supervised (after freeze): df = dev rows (eval/splits/dev.parquet), "
                                   "target = the target column. Custom: cases / inputs = eval/cases/dev(/inputs), df = "
                                   "data.source when it is CSV or Parquet. pd and np are imported. The holdout is never "
                                   "loaded. Output is capped; aggregate rather than printing rows. For plots or anything "
                                   "worth rereading, use `supermodel eda`.")
    p.add_argument("question", help="what you want to know, one line (printed as the header)")
    p.add_argument("--code", required=True, help="the snippet, or - to read it from stdin")
    p.add_argument("--max-chars", type=int, default=4000)
    p.set_defaults(fn=cmd_look)

    p = sub.add_parser("run", help="run one experiment end to end (same as python runner/run.py E###)")
    p.add_argument("experiment")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("review", help="print where an experiment's or notebook's code lives, as linked files")
    p.add_argument("target", help="E### or eda/<file>.py")
    p.set_defaults(fn=cmd_review)

    p = sub.add_parser("backtest", help="run a development backtest with the latest successful methodology")
    p.add_argument("experiment", nargs="?", help="default: latest experiment or project baseline")
    p.add_argument("--set", help="YAML/JSON mapping of changes to the latest or selected methodology")
    p.add_argument("--reason", help="record the request or reasoning behind the evaluation design")
    p.add_argument("--history", action="store_true", help="list past runs and their strategy IDs")
    p.add_argument("--strategy", help="reuse or refine a previous strategy by ID")
    p.set_defaults(fn=cmd_backtest)

    p = sub.add_parser("predict", help="score new rows with the saved supervised champion")
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data", type=Path, help="input CSV or Parquet file")
    inputs.add_argument("--stdin", action="store_true", help="read and write Parquet via stdin/stdout")
    p.add_argument("--out", type=Path, help="write predictions as CSV or Parquet (default: stdout)")
    p.add_argument("--model", type=Path, help="saved model directory (default: the project's champion/model)")
    p.add_argument("--meta-cols", default="", help="comma-separated input columns to pass as model metadata")
    p.add_argument("--history", type=Path,
                   help="actuals known at forecast time (rows with the target), for rolling-origin forecasters")
    p.add_argument("--target", help="target column in --history (default: task.target)")
    p.set_defaults(fn=cmd_predict)

    sub.add_parser("status", help="best vs champion, recent runs, next steps").set_defaults(fn=cmd_status)
    p = sub.add_parser("engine", help="engine files (eval/, runner/) that were edited here and changed upstream")
    p.add_argument("--diff", metavar="FILE", help="show the diff from this project's copy to the installed version")
    p.add_argument("--merged", metavar="FILE", help="record that FILE now includes the installed version's changes")
    p.set_defaults(fn=cmd_engine)
    p = sub.add_parser("env", help="create or repair the project's .venv (supermodel, marimo, ipykernel, "
                                   "declared dependencies); re-run after adding dependencies")
    p.add_argument("--recreate", action="store_true", help="delete and rebuild .venv")
    p.set_defaults(fn=cmd_env)
    p = sub.add_parser("notebook", help="open an EDA notebook in the project's environment (marimo edit)")
    p.add_argument("path")
    p.set_defaults(fn=cmd_notebook)
    p = sub.add_parser("splits", help="preview the folds (fold table) without freezing; --suggest proposes splits "
                                      "from the data's shape, each test-built")
    p.add_argument("--set", help="try split/holdout changes without editing supermodel.yaml, as YAML or JSON")
    p.add_argument("--suggest", action="store_true", help="propose splits from the data's shape")
    p.set_defaults(fn=cmd_splits)
    sub.add_parser("deps", help="check the dependencies declared in supermodel.yaml; print the install command"
                   ).set_defaults(fn=cmd_deps)

    p = sub.add_parser("report", help="save a Markdown review and a versioned JSON score snapshot")
    p.add_argument("experiments", nargs="*", help="challenger IDs (default: latest run)")
    p.add_argument("--title", default="Evaluation review")
    p.add_argument("--decision", default="Decision pending.")
    p.add_argument("--interpretation", default="Interpretation pending.")
    p.add_argument("--next-step", default="Next step pending.")
    p.add_argument("--promotion", action="store_true", help="include the recorded aggregate promotion result")
    p.add_argument("--from-json", metavar="scores.json", help="render an archived snapshot to Markdown on stdout")
    p.set_defaults(fn=cmd_report)
    sub.add_parser("state", help="rewrite memory/state.md facts from the ledger").set_defaults(fn=cmd_state)

    p = sub.add_parser("wrap-up", help="session end: log, state.md, commit")
    p.add_argument("--log", help="markdown file to append to today's session log")
    p.add_argument("--next", action="append")
    p.add_argument("--hypothesis", action="append")
    p.add_argument("--question", action="append")
    p.add_argument("--no-commit", action="store_true")
    p.set_defaults(fn=cmd_wrap_up)

    p = sub.add_parser("selftest", help="run test layers 1-4")
    p.add_argument("pytest_args", nargs="*")
    p.set_defaults(fn=cmd_selftest)
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["selftest"]:  # pass everything after `selftest` straight to pytest
        tests = paths.PACKAGE_DIR / "tests"
        return subprocess.call([sys.executable, "-m", "pytest", str(tests), "-q", *argv[1:]])
    from supermodel import venv
    venv.maybe_reexec(argv)  # inside a project, run with its .venv (no activation needed)
    a = build_parser().parse_args(argv)
    _warn_legacy_machine_policy(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
