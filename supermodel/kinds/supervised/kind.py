"""The supervised kind's engine-side hooks: scaffold, freeze (splits + encrypted holdout),
crown (refit on all dev rows), promote (score the holdout), and the memory/experiment text.

The engine core calls these through `kinds.get("supervised")`; nothing here is imported
by the core except the re-exported helpers that existing callers use."""
from __future__ import annotations

import copy
import json
import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path

from supermodel import config as C
from supermodel.kinds.base import CrownError, PromoteUnavailable
from supermodel.util import git_commit_paths, git_head, log_decision, now_iso, today

TASK_FLAGS = (("task_type", "--task"), ("target", "--target"), ("source", "--data"))

BASELINES = {
    "classification": {"steps": [{"name": "ordinal_encode"}, {"name": "impute_median"}, {"name": "standard_scale"}],
                       "estimator": {"name": "logistic", "params": {"C": 1.0}}},
    "regression": {"steps": [{"name": "ordinal_encode"}, {"name": "impute_median"}, {"name": "standard_scale"}],
                   "estimator": {"name": "linear", "params": {"alpha": 1.0}}},
    "ranking": {"steps": [{"name": "ordinal_encode"}, {"name": "impute_median"}, {"name": "standard_scale"}],
                "estimator": {"name": "linear", "params": {"alpha": 1.0}}},
    "forecasting": {"steps": [],
                    "estimator": {"name": "naive_forecast", "params": {"series_col": None, "order_col": None, "window": 28}}},
    "custom": {"steps": [{"name": "ordinal_encode"}, {"name": "impute_median"}],
               "estimator": {"name": "mean"}},
}


def baseline_config(task_type: str) -> dict:
    return copy.deepcopy(BASELINES[task_type])


def champion_iterations(fold_best: list, fold_n_train: list, n_dev: int) -> int | None:
    """Median per-fold best_iteration, scaled for the larger (all-dev) training set."""
    import numpy as np
    vals = [b for b in fold_best if b is not None]
    if not vals:
        return None
    return max(1, int(round(float(np.median(vals)) * n_dev / float(np.median(fold_n_train)))))


# ====================================================================== scaffold
def render_config(*, project_id: str, task: dict, source: str, suggestions: dict, timeout_s: int = 3600,
                  confirmed: bool = False, keep_rule: dict | None = None, promote: dict | None = None) -> str:
    from supermodel.scaffold import _dump_section
    parts = [
        "# Supermodel project config. The modeler owns split, holdout and metric: Claude suggests, you decide.\n"
        "# Values marked 'suggested' need your review: `supermodel freeze` shows each one to accept or edit (or edit it here and delete its marker).\n"
        "# Write numbers with a decimal point (0.15, 1.0e-3).\n",
        _dump_section("project", {"id": project_id}, None),
        "kind: supervised\n",
        _dump_section("task", task, None),
        _dump_section("data", {"source": source}, None),
    ]
    for sec in ("split", "holdout", "metric"):
        val, reason = suggestions[sec]
        parts.append(_dump_section(sec, val, None if confirmed else reason))
    parts.append(_dump_section("keep_rule", keep_rule or {"k": 1.0, "min_sd": 0.0001}, None))
    parts.append(_dump_section("promote", promote or {"tolerance": 0.01, "max_holdout_reads": 5}, None))
    parts.append(_dump_section("run", {"timeout_s": timeout_s}, None))
    return "\n".join(parts)


def spec_draft(answers: dict) -> str:
    pm = answers.get("prediction_moment") or "TODO: what is one prediction, made when, about what window?"
    risks = answers.get("known_risks") or "none named yet"
    return f"""# Evaluation spec

How the splits were made and why, and the leakage rules every feature must respect.

## Prediction moment
{pm}

## Leakage rules
- Features may use only information available at the prediction moment.
- Target-derived features (target encoding, target statistics) must be fit inside folds: as fitted steps in modeling/steps/.
- Columns created after the prediction moment, or derived from the target, are banned. Known risks: {risks}
- Early stopping, thresholds, calibration and stacking use inner splits of the training rows only.
- For time splits, `gap` is at least the longest lag or window any feature uses.
"""


def brief_placeholder(task: dict, answers: dict) -> str:
    def a(key, default="open question"):
        return answers.get(key) or default
    return f"""# Project brief (confirmed {today()})

- Purpose: {a('purpose')}
- Prediction moment: {a('prediction_moment')}
- Target: `{task['target']}` — {a('target_definition')}
- Task type: {task['type']}
- Data: {a('data')}
- Structure: {a('structure')}
- Cost of errors: {a('cost_of_errors')}
- Current approach / bar to beat: {a('current_approach')}
- Constraints: {a('constraints')}
- Known risks: {a('known_risks')}
- Context: {a('context', 'none')}

## Open questions
- (anything answered "not sure" goes here)
"""


def initial_state(task: dict) -> str:
    return f"""# State (updated {today()})
Task: {task['type']}, target {task['target']}; eval not frozen yet
Best: none yet
Champion: none

## Active hypotheses
- (none)

## Open questions
- Confirm split, holdout and metric in supermodel.yaml, then freeze and pin.

## Next
- Modeler: `supermodel freeze` (confirms the suggested settings, freezes and pins)
- Then: run the baseline (E001)
"""


def _profile(root: Path, opts: dict):
    from supermodel.profile import schema_profile
    missing = [flag for key, flag in TASK_FLAGS if not opts.get(key)]
    if missing:
        raise ValueError(f"supervised setup needs --task, --target and --data; missing: {', '.join(missing)}")
    source, target = opts["source"], opts["target"]
    src_path = Path(source) if Path(source).is_absolute() else Path(root) / source
    prof = schema_profile(src_path, target)
    if target not in [c["name"] for c in prof["columns"]]:
        raise ValueError(f"target column '{target}' is not in {source}")
    return prof


def check_options(root: Path, opts: dict) -> None:
    _profile(root, opts)


def scaffold(root: Path, opts: dict) -> dict:
    import yaml

    from supermodel.eda import write_notebook
    from supermodel.profile import suggest
    root = Path(root)
    prof = _profile(root, opts)
    answers = opts.get("answers") or {}
    brief = opts.get("brief")
    task_type, target, source = opts["task_type"], opts["target"], opts["source"]
    id_cols, entity_col = opts.get("id_cols"), opts.get("entity_col")
    time_col, query_col, series_col = opts.get("time_col"), opts.get("query_col"), opts.get("series_col")
    task = {"type": task_type, "target": target}
    ids = list(id_cols or [])
    if entity_col and entity_col not in ids:
        ids.append(entity_col)
    if ids:
        task["id_cols"] = ids
    task["features"] = "all_except_meta"
    if query_col:
        task["query_col"] = query_col
    if time_col:
        task["time_col"] = time_col
    if series_col:
        task["series_col"] = series_col
    sugg = suggest(prof, task_type, target=target, entity_col=entity_col, time_col=time_col, query_col=query_col)

    old = yaml.safe_load((root / "supermodel.yaml").read_text()) or {}
    pid = (old.get("project") or {}).get("id") or f"{root.name.lower().replace(' ', '-')[:30]}-{uuid.uuid4().hex[:8]}"
    timeout_s = (old.get("run") or {}).get("timeout_s", 3600)
    # Only this kind's sections come from the options; project/keep_rule/promote/run are kept.
    (root / "data").mkdir(exist_ok=True)
    (root / "supermodel.yaml").write_text(render_config(project_id=pid, task=task, source=source, suggestions=sugg,
                                                       timeout_s=timeout_s, keep_rule=old.get("keep_rule"),
                                                       promote=old.get("promote")))
    # A same-kind reconfigure keeps the modeler's spec, brief and notebooks.
    reconfigure = bool(opts.get("reconfigure"))
    spec = root / "eval" / "spec.md"
    spec.parent.mkdir(exist_ok=True)
    if not (reconfigure and spec.exists()):
        spec.write_text(spec_draft(answers))
    mem = root / "memory"
    (mem / "sessions").mkdir(parents=True, exist_ok=True)
    if brief is not None:
        (mem / "brief.md").write_text(brief)
    elif not (reconfigure and (mem / "brief.md").exists()):
        (mem / "brief.md").write_text(brief_placeholder(task, answers))
    (mem / "state.md").write_text(initial_state(task))
    for name, question, title in (("_template.py", "{question}", "EDA"),
                                  ("00-overview.py", "What does the data look like? (schema-only before freeze)",
                                   "00 Overview")):
        if not (root / "eda" / name).exists():
            write_notebook(root / "eda" / name, question, title)
    return {"suggestions": sugg, "profile": prof,
            "summary": f"Task {task_type}, target {target}, source {source}. "
                       "Split/holdout/metric drafted as suggestions for the modeler to confirm."}


# ====================================================================== freeze
def load_holdout(root: Path, passphrase: str):
    """Decrypt the holdout in memory: (features+meta, row_id+target)."""
    import io

    import pandas as pd

    from supermodel.modeler import decrypt
    sp = Path(root) / "eval" / "splits"
    X = pd.read_parquet(io.BytesIO(decrypt((sp / "holdout.X.age").read_bytes(), passphrase)))
    y = pd.read_parquet(io.BytesIO(decrypt((sp / "holdout.y.age").read_bytes(), passphrase)))
    return X, y


def _build_checked(root: Path, cfg: dict):
    """Build and check the splits in memory and print their summary (None if refused)."""
    from supermodel.modeler import _import_project
    bs = _import_project(root, "eval.build_splits")
    src = Path(cfg["data"]["source"])
    src = src if src.is_absolute() else root / src
    df = bs.load_source(src)
    try:
        res = bs.build(df, cfg)
        bs.check(res, cfg)
    except (bs.SplitError, ValueError) as exc:  # ValueError: e.g. sklearn rejects more folds than rows
        print(f"freeze refused: {exc}", file=sys.stderr)
        return None
    print(bs.format_table(res.summary) if hasattr(bs, "format_table") else json.dumps(res.summary, indent=2, default=str))
    problems = runner_fold_mismatches(root, res)
    if problems:
        print("freeze refused: the runner would not train on these folds:\n  " + "\n  ".join(problems), file=sys.stderr)
        return None
    return res


def runner_fold_mismatches(root: Path, res) -> list[str]:
    """Write the folds to a scratch copy and read them back through the project's own runner/data.py,
    the code path every run uses. Its per-fold counts and ranges must match the summary."""
    import shutil
    import tempfile

    from supermodel.modeler import _import_project
    bs = _import_project(root, "eval.build_splits")
    if not hasattr(bs, "save_plan"):
        return []
    try:
        D = _import_project(root, "runner.data")
    except Exception as exc:  # noqa: BLE001
        return [f"runner/data.py does not import: {type(exc).__name__}: {exc}"]
    tmp = Path(tempfile.mkdtemp(prefix="supermodel-folds-"))
    try:
        splits = tmp / "eval" / "splits"
        splits.mkdir(parents=True)
        res.dev.to_parquet(splits / "dev.parquet", index=False)
        bs.save_plan(dict(res.fold_plan), splits)
        import pandas as pd
        dev = pd.read_parquet(splits / "dev.parquet")
        plan = D.load_fold_plan(tmp)
        got = list(D.folds(dev, plan))
        out = []
        if len(got) != len(res.summary["folds"]):
            return [f"runner/data.py yields {len(got)} folds; the plan has {len(res.summary['folds'])}"]
        for (k, tr, va), want in zip(got, res.summary["folds"]):
            seen = bs.fold_ranges(dev, plan, tr, va)
            for key in ("n_train", "n_val", "train_range", "val_range"):
                if key in want and seen.get(key) != want[key]:
                    out.append(f"fold {k}: runner {key}={seen.get(key)}, plan {key}={want[key]}")
            try:
                bs.check_fold_before_fit(dev, plan, k, tr, va)
            except bs.SplitError as exc:
                out.append(str(exc))
        return out
    except Exception as exc:  # noqa: BLE001 - a runner that can't read the folds is a mismatch
        return [f"runner/data.py could not read the frozen folds: {type(exc).__name__}: {exc}"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def freeze_check(root: Path, cfg: dict) -> int:
    return 0 if _build_checked(root, cfg) is not None else 2


def freeze(root: Path, cfg: dict) -> int:
    from supermodel.modeler import _ask_passphrase
    res = _build_checked(root, cfg)
    if res is None:
        return 2
    ans = input("Review the summary above. Type 'freeze' to freeze the evaluation design: ").strip()
    if ans != "freeze":
        print("Not frozen.")
        return 1
    passphrase = _ask_passphrase(confirm=True)
    write_frozen(root, cfg, res, passphrase)
    return 0


def _source_fingerprint(root: Path, cfg: dict, res) -> dict:
    """Rows, columns and order range of data.source at freeze, for drift warnings later."""
    from supermodel import splits
    from supermodel.modeler import _import_project
    try:
        df = splits._source(root, cfg, _import_project(root, "eval.build_splits"))
    except Exception:  # no readable source (tests, moved files): no drift tracking, never a failed freeze
        return None
    return splits.fingerprint(df, res.fold_plan.get("order_by") or cfg["task"].get("time_col"))


def write_frozen(root: Path, cfg: dict, res, passphrase: str) -> dict:
    """Write splits, the encrypted holdout and the manifest (after the modeler confirmed)."""
    import pandas as pd

    from supermodel import integrity
    from supermodel.modeler import _encrypt, _parquet_bytes
    manifest_path = root / "eval" / "manifest.json"
    target = cfg["task"]["target"]
    splits = root / "eval" / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    res.dev.to_parquet(splits / "dev.parquet", index=False)
    from supermodel.modeler import _import_project
    bs = _import_project(root, "eval.build_splits")
    if hasattr(bs, "save_plan"):
        bs.save_plan(res.fold_plan, splits)
    else:
        (splits / "folds.json").write_text(json.dumps(res.fold_plan, indent=2, default=str))
    hold_X = res.holdout.drop(columns=[target])
    hold_y = res.holdout[["row_id", target]]
    # Encrypted straight from memory: the plaintext holdout never touches disk.
    (splits / "holdout.X.age").write_bytes(_encrypt(_parquet_bytes(hold_X), passphrase))
    (splits / "holdout.y.age").write_bytes(_encrypt(_parquet_bytes(hold_y), passphrase))

    version_file = root / "eval" / ".next_version"
    version = int(version_file.read_text().strip()) if version_file.exists() else 1
    if version_file.exists():
        version_file.unlink()
    classes = None
    if cfg["task"]["type"] == "classification":
        vals = pd.unique(pd.concat([res.dev[target], res.holdout[target]]))
        classes = [v.item() if hasattr(v, "item") else v for v in sorted(vals, key=lambda v: (str(type(v)), v))]
    hashed = ["eval/splits/dev.parquet", "eval/splits/folds.json", "eval/splits/holdout.X.age",
              "eval/splits/holdout.y.age", "eval/metrics.py", "eval/evaluate.py", "eval/build_splits.py"]
    hashed += [rel for rel in ("eval/splits/folds.parquet",) if (root / rel).exists()]
    manifest = {
        "eval_version": version,
        "frozen_at": now_iso(),
        "git_commit": git_head(root),
        "files": {rel: integrity.sha256_file(root / rel) for rel in hashed},
        "row_counts": {"dev": len(res.dev), "holdout": len(res.holdout),
                       "dev_with_validation_fold": int((res.dev["fold"] >= 0).sum())},
        "config": {s: cfg.get(s) for s in C.PINNED_SECTIONS},
        "config_section_hashes": C.section_hashes(cfg),
        "meta_columns": C.meta_columns(cfg),
        "feature_columns": C.feature_columns([c for c in res.dev.columns if c != "fold"], cfg),
        "classes": classes,
        "summary": res.summary,
        "source": _source_fingerprint(root, cfg, res),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    spec = root / "eval" / "spec.md"
    with spec.open("a") as f:
        f.write(f"\n## Frozen split (eval v{version}, {manifest['frozen_at']})\n"
                f"- split: `{C.canonical(cfg['split'])}`\n- holdout: `{C.canonical(cfg['holdout'])}`\n"
                f"- metric: `{C.canonical(cfg['metric'])}`\n"
                f"- dev rows {len(res.dev)}, holdout rows {len(res.holdout)} (holdout encrypted with age)\n")
    log_decision(root, f"Froze eval v{version}",
                 f"Policy {cfg['split']['policy']}, holdout {cfg['holdout']['method']}, metric {cfg['metric']['primary']}. "
                 f"Dev {len(res.dev)} rows, holdout {len(res.holdout)} rows.")
    git_commit_paths(root, f"freeze: eval v{version}", ["eval", "supermodel.yaml", "memory/decisions.md"])
    print(f"Frozen eval v{version}.")
    return manifest


def unfreeze(root: Path) -> None:
    for p in (Path(root) / "eval" / "splits").glob("*"):
        p.unlink()


# ====================================================================== crown
def crown(root: Path, exp_dir: Path, results: dict, manifest: dict, staging: Path) -> dict:
    """Refit on all dev rows into staging/model with the scaled median best iteration."""
    folds = results["folds"]
    n_dev = int(manifest["row_counts"]["dev"])
    fold_best = [f.get("best_iteration") for f in folds]
    fold_n_train = [f["n_train"] for f in folds]
    n_iter = champion_iterations(fold_best, fold_n_train, n_dev)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "runner.train", "--config", exp_dir.name, "--all", "--out", str(staging / "model")]
    if n_iter is not None:
        cmd += ["--n-iterations", str(n_iter)]
    r = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise CrownError(r.stdout + r.stderr)
    return {"fold_best_iteration": fold_best, "fold_n_train": fold_n_train, "n_dev": n_dev,
            "n_iterations": n_iter, "_note": f"n_iterations={n_iter}"}


def model_card(ch: dict, exp_dir: Path, cfg: dict) -> str:
    exp_cfg = (exp_dir / "config.yaml").read_text()
    return f"""# Model card: {ch['experiment']}

Draft written by `supermodel crown`; Claude fills in the narrative sections and the modeler reviews.

## What it is
- Task: {cfg['task']['type']}, target `{cfg['task']['target']}`
- CV {ch['cv_metric']['name']}: {ch['cv_metric']['mean']:.4f} ± {ch['cv_metric']['sd']:.4f} (eval v{ch['eval_version']})
- Refit on all {ch['n_dev']} dev rows with n_iterations={ch['n_iterations']}
- Crowned {ch['crowned_at']}: {ch['reason']}

## Config
```yaml
{exp_cfg.rstrip()}
```

## Features
TODO

## Known weaknesses
TODO

## Calibration notes
TODO
"""


# ====================================================================== promote
def promote_score(root: Path, champion: dict, manifest: dict, passphrase: str) -> dict:
    import io

    import pandas as pd

    from supermodel.modeler import _import_project, _parquet_bytes
    from supermodel.util import stray_changes, worktree_changes
    try:
        hold_X, hold_y = load_holdout(root, passphrase)
    except Exception:  # noqa: BLE001
        raise PromoteUnavailable("promote refused: wrong passphrase or corrupt holdout.") from None
    # The scorer is imported through the restricted project finder before the champion's code runs, so
    # nothing that code writes (a root-level module, an edited eval file) reaches this process.
    ev = _import_project(root, "eval.evaluate")
    split = manifest["config"].get("split") or {}
    horizon = split.get("horizon") if split.get("policy") == "time" else None
    bs = _import_project(root, "eval.build_splits") if horizon is not None else None
    before = worktree_changes(root)
    meta_cols = [c for c in manifest["meta_columns"] if c in hold_X.columns]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "runner.predict", "--model", "champion/model", "--meta-cols", ",".join(meta_cols)]
    if horizon is None:
        # The child process sees only the holdout features; the target stays in this process.
        cmd.append("--stdin")
    else:
        # Rolling origins: the child gets each holdout target only after forecasting the rows it precedes.
        cmd += ["--stream", "--target", manifest["config"]["task"]["target"]]
    with subprocess.Popen(cmd, cwd=root, env=env, start_new_session=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as worker:
        try:
            if horizon is None:
                output, error = worker.communicate(_parquet_bytes(hold_X))
                preds = pd.read_parquet(io.BytesIO(output)) if worker.returncode == 0 else None
            else:
                preds, error = _stream_holdout(worker, root, manifest, hold_X, hold_y, bs, horizon)
        finally:
            try:
                os.killpg(worker.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if worker.returncode != 0 or preds is None:
            raise RuntimeError("champion prediction failed:\n" + error.decode(errors="replace"))
    stray = stray_changes(root, before)
    if stray:
        raise RuntimeError("promote refused, no holdout read counted: the champion's code wrote into the "
                           "project while predicting: " + ", ".join(stray[:10]))
    truth = hold_y.merge(hold_X[["row_id"] + [c for c in meta_cols if c != "row_id"]], on="row_id")
    result = ev.evaluate(preds, split="holdout", y_true=truth, root=root)
    preds.to_parquet(Path(root) / "champion" / "holdout_predictions.parquet", index=False)
    return result


def _stream_holdout(worker, root: Path, manifest: dict, hold_X, hold_y, bs, horizon):
    """Drive runner.predict --stream over the holdout's rolling origins. Each request carries
    only actuals strictly before its origin (dev rows first, then holdout rows already
    forecast), and the next request is sent only after the reply arrives."""
    import io
    import threading

    import numpy as np
    import pandas as pd

    from supermodel.modeler import _parquet_bytes
    errors = []
    reader = threading.Thread(target=lambda: errors.append(worker.stderr.read()), daemon=True)
    reader.start()

    def finish(preds):
        worker.stdin.close()
        worker.wait()
        reader.join()
        return preds, b"".join(errors)

    target = manifest["config"]["task"]["target"]
    dev = pd.read_parquet(Path(root) / "eval" / "splits" / "dev.parquet").drop(columns=["fold"])
    hold = hold_X.merge(hold_y, on="row_id", validate="one_to_one")
    frame = pd.concat([dev, hold[list(dev.columns)]], ignore_index=True)
    t = frame[manifest["config"]["split"]["time_col"]]
    sent = np.zeros(len(frame), bool)
    parts = []
    try:
        for _, block, hist in bs.rolling_origins(t, frame["row_id"].isin(hold["row_id"]).to_numpy(), horizon):
            new = hist & ~sent
            for df in (frame[new], frame[block].drop(columns=[target])):
                data = _parquet_bytes(df)
                worker.stdin.write(len(data).to_bytes(8, "big") + data)
            worker.stdin.flush()
            sent |= hist
            head = worker.stdout.read(8)
            if len(head) < 8:
                return finish(None)
            parts.append(pd.read_parquet(io.BytesIO(worker.stdout.read(int.from_bytes(head, "big")))))
    except BrokenPipeError:
        return finish(None)
    return finish(pd.concat(parts, ignore_index=True) if parts else None)


# ====================================================================== memory / experiments
def split_desc(cfg: dict) -> str:
    s = cfg.get("split") or {}
    pol = s.get("policy", "?")
    extra = f" by {s['group_col']}" if s.get("group_col") else (f" on {s['time_col']}" if s.get("time_col") else "")
    n = f"{s['n_folds']}-fold " if s.get("n_folds") else ""
    return f"{n}{pol.replace('_', ' ')}{extra} CV"


def describe(cfg: dict, frozen: str) -> list[str]:
    task = cfg["task"]
    met = cfg.get("metric") or {}
    lines = [f"Task: {task['type']}, target {task['target']}; {frozen}"]
    if met:
        lines.append(f"Primary metric: {met.get('primary')} ({met.get('direction')} better), {split_desc(cfg)}")
    return lines


def experiment_desc(exp_cfg: dict) -> str:
    steps = "+".join(s["name"] for s in exp_cfg.get("steps") or [])
    return exp_cfg["estimator"]["name"] + (f" + {steps}" if steps else "")


def baseline_experiment(cfg: dict) -> dict:
    return {"model_class": "tabular", **baseline_config(cfg["task"]["type"]), "seed": 42}
