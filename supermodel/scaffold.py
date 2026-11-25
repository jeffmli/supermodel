"""/init-project scaffolding: copy the project template, write supermodel.yaml with
marked suggestions, the brief, the spec draft, memory files, ledger and notebooks."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import uuid
from pathlib import Path

import yaml

from supermodel import paths
from supermodel.eda import write_notebook
from supermodel.profile import schema_profile, suggest
from supermodel.util import log_decision, today

LEDGER_HEADER = ("id\tparent\tcommit\teval_version\tmodel\tmetric\tmetric_sd\tdelta_vs_best\t"
                 "delta_vs_champion\tstatus\truntime_s\tdescription\ttracking_url\n")


_SKIP_NAMES = {"__pycache__", ".DS_Store"}


def _copy_tree(src: Path, root: Path) -> dict[str, str]:
    written: dict[str, str] = {}
    for item in sorted(src.rglob("*")):
        if _SKIP_NAMES & set(item.parts):
            continue
        rel = item.relative_to(src)
        dest = root / rel
        if item.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dest)
            written[rel.as_posix()] = hashlib.sha256(dest.read_bytes()).hexdigest()
    return written


def copy_core(root: Path) -> None:
    """Copy the kind-neutral core template into root."""
    Path(root).mkdir(parents=True, exist_ok=True)
    _copy_tree(paths.TEMPLATE_DIR, Path(root))


def apply_overlay(root: Path, kind: str) -> dict[str, str]:
    """Copy the kind's overlay over root; returns {relpath: sha256} of every file written."""
    from supermodel import kinds
    return _copy_tree(kinds.get(kind).template_dir, Path(root))


def copy_template(root: Path, kind: str) -> None:
    copy_core(root)
    apply_overlay(root, kind)


class AlreadyInitialized(RuntimeError):
    pass


def _dump_section(name: str, value: dict, reason: str | None) -> str:
    body = yaml.safe_dump({name: value}, sort_keys=False, default_flow_style=None).rstrip().splitlines()
    if reason:
        body[0] += f"  # suggested: confirm before freeze — {reason}"
    return "\n".join(body) + "\n"


def render_config(*, project_id: str, task: dict, source: str, suggestions: dict, timeout_s: int = 3600,
                  confirmed: bool = False) -> str:
    parts = [
        "# Supermodel project config. The modeler owns split, holdout and metric: Claude suggests, you decide.\n"
        "# Values marked 'suggested' need your review: delete each marker comment once you accept the value; freeze refuses while any remain.\n"
        "# Write numbers with a decimal point (0.15, 1.0e-3).\n",
        _dump_section("project", {"id": project_id}, None),
        _dump_section("task", task, None),
        _dump_section("data", {"source": source}, None),
    ]
    for sec in ("split", "holdout", "metric"):
        val, reason = suggestions[sec]
        parts.append(_dump_section(sec, val, None if confirmed else reason))
    parts.append(_dump_section("keep_rule", {"k": 1.0, "min_sd": 0.0001}, None))
    parts.append(_dump_section("promote", {"tolerance": 0.01, "max_holdout_reads": 5}, None))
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
- Modeler: review supermodel.yaml, `supermodel freeze`, `sudo supermodel pin --reason "initial freeze"`
- Then: run the baseline (E001)
"""


def init_project(root: Path, *, source: str, task_type: str, target: str, id_cols=None, entity_col=None,
                 time_col=None, query_col=None, series_col=None, brief: str | None = None,
                 answers: dict | None = None, project_id: str | None = None, git_init: bool = True) -> dict:
    root = Path(root).resolve()
    if (root / "supermodel.yaml").exists():
        raise AlreadyInitialized("This folder already has a Supermodel project. Use /brief to update the brief.")
    answers = answers or {}
    src_path = Path(source) if Path(source).is_absolute() else root / source
    prof = schema_profile(src_path, target)
    if target not in [c["name"] for c in prof["columns"]]:
        raise ValueError(f"target column '{target}' is not in {source}")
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
    pid = project_id or f"{root.name.lower().replace(' ', '-')[:30]}-{uuid.uuid4().hex[:8]}"

    copy_template(root, "supervised")
    (root / "data").mkdir(exist_ok=True)
    (root / "supermodel.yaml").write_text(render_config(project_id=pid, task=task, source=source, suggestions=sugg))
    (root / "eval" / "spec.md").write_text(spec_draft(answers))
    mem = root / "memory"
    (mem / "sessions").mkdir(parents=True, exist_ok=True)
    (mem / "brief.md").write_text(brief if brief is not None else brief_placeholder(task, answers))
    (mem / "state.md").write_text(initial_state(task))
    (mem / "decisions.md").write_text("# Decisions\n")
    log_decision(root, "Project initialized", f"Task {task_type}, target {target}, source {source}. "
                 "Split/holdout/metric drafted as suggestions for the modeler to confirm.")
    (root / "experiments" / "ledger.tsv").write_text(LEDGER_HEADER)
    write_notebook(root / "eda" / "_template.ipynb", "{question}", "EDA")
    write_notebook(root / "eda" / "00-overview.ipynb", "What does the data look like? (schema-only before freeze)",
                   "00 Overview")
    if git_init and not (root / ".git").exists():
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    if (root / ".git").exists():
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init: supermodel scaffold"], cwd=root, check=False)
    return {"project_id": pid, "profile": prof, "suggestions": sugg}


INSTALL_STEPS = """Next steps for the modeler (in your own terminal):
  1. Install the guards once per machine:   sudo supermodel install --project "{root}"
  2. Review supermodel.yaml: accept or edit each suggested split/holdout/metric and delete its '# suggested:' marker.
  3. Freeze and pin:                        supermodel freeze && sudo supermodel pin --reason "initial freeze"
"""
