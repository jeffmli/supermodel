# Project Kinds Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Supermodel work for any kind of problem by splitting it into a shared core (runner, ledger, keep rule, champion, pinning, guards, memory) plus kind packs selected by `kind:` in `supermodel.yaml`. Ship `supervised` (today's behavior) and `custom` (a modeler-written method and frozen evaluator).

**Architecture:** `supermodel init` makes a blank core project (`kind: unset`). Later, `supermodel configure` (driven by `/setup` from the modeler's context) applies a kind's overlay and config. A `supermodel/kinds/` package holds one `Kind` object per pack. Each kind owns its config validation, template overlay, scaffold, freeze, crown/promote specifics, and experiment/state descriptions. The project-side seam is a pinned `runner/kind.py` that each pack supplies, exposing `produce` (make outputs, in the timed subprocess) and `score` (frozen evaluator → normalized result). The core `runner/run.py`, `modeler.py`, `scaffold.py`, `memory.py` and `experiments.py` call these hooks and no longer contain supervised knowledge.

**Tech Stack:** Python ≥ 3.10, pandas, pyyaml, pyrage (age encryption), stdlib `tarfile`, pytest + pexpect. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-25-project-kinds-design.md`

## Global Constraints

- A `supermodel.yaml` with no `kind:` key is `supervised`. `C.section_hashes` of such a config must equal today's output exactly, so existing pins stay valid.
- `kind` and `evaluation` are added to the section hashes **only when present** in the config.
- The existing test suite passes. The only test-side edits allowed are fixture plumbing (`conftest.template_project`, `testing/project.py` paths). The four ledger snapshots under `supermodel/tests/snapshots/` must reproduce **without** `SUPERMODEL_UPDATE_SNAPSHOTS`.
- No `if kind == ...` checks in core modules (`runner/run.py`, `modeler.py`, `scaffold.py`, `memory.py`, `experiments.py`, `integrity.py`). Dispatch goes through `kinds.for_config(cfg)` or the project's `runner/kind.py`.
- A failed evaluator check is a `crash` row whose `results.json["error"]` starts with `check failed: <name>`. `ledger.STATUSES` stays unchanged.
- The custom evaluator's result is frozen and pinned like today's `eval/`. Every file under `eval/` except `manifest.json` and `spec.md` is hashed in the manifest.
- The plaintext custom holdout (`eval/cases/holdout/`) is deleted at freeze. Only `eval/cases/holdout.tar.age` remains.
- Keep the folder name `modeling/` for every kind, and the ledger column name `model`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **A custom evaluator returns `std: None`.** Every place that formats a metric must render it without crashing: `run.py`'s summary print, `memory.render_facts`, the model card, crown's `history.tsv`, and `/status`. Pinned by `test_custom_flow_without_std_renders_everywhere` (Task 7).
2. **A malformed evaluator result** (missing `primary`, NaN value, a primary name that differs from `evaluation.primary`, a negative or NaN `std`, a malformed `checks` entry) produces a crash row with a message naming the problem, never a score. Pinned by `test_normalize_rejects_malformed` (Task 5).
3. **A method that writes nothing, raises or times out** produces a crash row and leaves no `artifacts/`. Pinned by `test_custom_crashes_leave_no_artifacts` (Task 7).
4. **After freeze, the agent can't read the sealed custom holdout.** The plaintext is gone, and the Bash/Read guards block `holdout.tar.age` and `eval/cases/holdout`. Pinned by `test_custom_holdout_sealed_and_guarded` (Task 6).
5. **A project scaffolded and pinned before this change** (no `kind:` key, no `runner/kind.py`) still passes `integrity.verify`. Pinned by `test_legacy_pin_without_kind_file_verifies` (Task 3).

---

### Task 1: Kind registry and config dispatch

**Files:**
- Create: `supermodel/kinds/__init__.py`, `supermodel/kinds/base.py`, `supermodel/kinds/supervised/__init__.py`, `supermodel/kinds/supervised/config.py`, `supermodel/kinds/custom/__init__.py`, `supermodel/kinds/custom/config.py`
- Modify: `supermodel/config.py`
- Test: `supermodel/tests/test_kinds_config.py`

**Interfaces:**
- Produces:
  - `supermodel.kinds.base.Kind`: a base class with attributes `name: str`, `template_dir: Path`, `pinned_sections: tuple[str, ...]` and method `validate(cfg: dict, complete: bool) -> None`. Later tasks add the methods listed in Tasks 4 and 6, and the base raises `NotImplementedError` for each.
  - `supermodel.kinds.get(name: str) -> Kind`, `supermodel.kinds.for_config(cfg: dict) -> Kind` (raises `kinds.KindNotSet` for `kind: unset`), `supermodel.kinds.NAMES: tuple[str, ...] == ("supervised", "custom")`. Construction is lazy, so `config.py` can import `kinds` inside functions without a cycle.
  - `supermodel.config.kind_name(cfg: dict) -> str` returns `cfg.get("kind", "supervised")`.
  - `supermodel.config.primary_name(cfg) -> str` and `supermodel.config.direction(cfg) -> str` read `metric.*` for supervised and `evaluation.*` for custom, delegating via the kind (`Kind.primary_name(cfg)` / `Kind.direction(cfg)`).
  - `supermodel.kinds.supervised.config.validate_sections(cfg, complete)` holds the task/split/holdout/metric checks moved verbatim out of `config.validate`. `config.meta_columns` and `config.feature_columns` stay importable from `supermodel.config`. Move them if convenient and re-export them.
  - Supervised `pinned_sections = ("task", "split", "holdout", "metric")`. Custom `pinned_sections = ("evaluation",)`. Core always pins `("keep_rule", "promote")`.

- [ ] **Step 1: Write the failing tests**

```python
from supermodel import config as C, kinds
from test_config import cfg as supervised_cfg  # existing valid-config builder (tests dir is on sys.path under pytest's prepend mode)

def custom_cfg(**patch):
    c = {"project": {"id": "p"}, "kind": "custom",
         "evaluation": {"primary": "goal_error", "direction": "lower", "secondary": []},
         "keep_rule": {"k": 1.0, "min_sd": 0.001}, "run": {"timeout_s": 60}}
    c.update(patch); return c

def test_missing_kind_is_supervised():
    c = supervised_cfg()
    assert "kind" not in c and C.kind_name(c) == "supervised"
    assert kinds.for_config(c).name == "supervised"

def test_section_hashes_unchanged_without_kind():
    c = supervised_cfg()
    assert set(C.section_hashes(c)) == {"task", "split", "holdout", "metric", "keep_rule", "promote"}

def test_kind_and_evaluation_hashed_when_present():
    assert {"kind", "evaluation"} <= set(C.section_hashes(custom_cfg()))

def test_custom_config_valid_without_task_or_data():
    C.validate(custom_cfg(), complete=True)

@pytest.mark.parametrize("extra", ["task", "split", "holdout", "metric"])
def test_custom_rejects_supervised_sections(extra):
    with pytest.raises(C.ConfigError, match=rf"^{extra}: not used by kind 'custom'"):
        C.validate(custom_cfg(**{extra: {}}), complete=False)

def test_supervised_rejects_evaluation():
    with pytest.raises(C.ConfigError, match=r"^evaluation: not used by kind 'supervised'"):
        C.validate({**supervised_cfg(), "evaluation": {}}, complete=False)

def test_unset_kind_blank_config():
    blank = {"project": {"id": "p"}, "kind": "unset", "keep_rule": {"k": 1.0}, "run": {"timeout_s": 60}}
    C.validate(blank, complete=False)
    with pytest.raises(C.ConfigError, match=r"^kind: not set; describe what you want to build"):
        C.validate(blank, complete=True)
    with pytest.raises(kinds.KindNotSet):
        kinds.for_config(blank)

def test_unknown_kind_named():
    with pytest.raises(C.ConfigError, match=r"^kind: must be one of"):
        C.validate(custom_cfg(kind="bayes"), complete=False)

@pytest.mark.parametrize("patch,field", [
    ({"evaluation": {"direction": "lower"}}, "evaluation.primary"),
    ({"evaluation": {"primary": "x", "direction": "up"}}, "evaluation.direction"),
    ({"evaluation": {"primary": "x", "direction": "lower", "secondary": "y"}}, "evaluation.secondary"),
])
def test_custom_evaluation_fields_named(patch, field):
    with pytest.raises(C.ConfigError, match=rf"^{field}:"):
        C.validate(custom_cfg(**patch), complete=True)

def test_primary_and_direction_helpers():
    assert (C.primary_name(custom_cfg()), C.direction(custom_cfg())) == ("goal_error", "lower")
    s = supervised_cfg()
    assert (C.primary_name(s), C.direction(s)) == (s["metric"]["primary"], s["metric"]["direction"])
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `.venv/bin/pytest supermodel/tests/test_kinds_config.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'supermodel.kinds'`

- [ ] **Step 3: Implement**

- `TOP_LEVEL` gains `"kind"` and `"evaluation"`.
- `validate()` checks the core sections (`project`, `kind`, `data`, `keep_rule`, `promote`, `run`). `kind: unset` is valid only with `complete=False` and allows no kind sections. With `complete=True` it raises `"kind: not set; describe what you want to build and Claude will run /setup"`. `data` is required only for supervised, so move that check into supervised validation. Then it calls `kinds.for_config(cfg).validate(cfg, complete)`.
- Each kind rejects the other kind's sections with `"<section>: not used by kind '<name>'"`.
- `section_hashes` hashes `PINNED_SECTIONS` as today, plus `kind`/`evaluation` only when the key is present.
- Custom `evaluation` validation: `primary` must be a non-empty string; `direction` must be in `("higher", "lower")`; `secondary` is an optional list of strings. Only `primary` and `direction` are required when `complete`.

- [ ] **Step 4: Run the new tests and the existing config tests**

Run: `.venv/bin/pytest supermodel/tests/test_kinds_config.py supermodel/tests/test_config.py -q`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add supermodel/kinds supermodel/config.py supermodel/tests/test_kinds_config.py
git commit -m "feat: kind registry and per-kind config validation"
```

---

### Task 2: Split the template into core plus supervised overlay

**Files:**
- Move (`git mv`) from `supermodel/template/` to `supermodel/kinds/supervised/template/`: `CLAUDE.md`, `eda/CLAUDE.md`, `eval/CLAUDE.md`, `eval/build_splits.py`, `eval/evaluate.py`, `eval/metrics.py`, `experiments/CLAUDE.md`, `modeling/` (whole tree), `runner/CLAUDE.md`, `runner/data.py`, `runner/train.py`, `runner/predict.py`
- These stay in the core `supermodel/template/`: `.claude/`, `.gitignore`, `memory/CLAUDE.md`, `runner/__init__.py`, `runner/run.py`, `runner/ledger.py`, `eval/__init__.py`
- Create: `supermodel/template/CLAUDE.md` (generic core rules from today's root file, plus "If supermodel.yaml says `kind: unset`, the project isn't configured. When the modeler describes what they want, run /setup. Don't ask setup questions."), and `supermodel/template/.claude/commands/setup.md` (content in Task 8; a placeholder line is fine here)
- Modify: `supermodel/paths.py`, `supermodel/scaffold.py`, `supermodel/kinds/supervised/__init__.py`, `supermodel/tests/conftest.py`, `supermodel/template/.gitignore` (add `eval/cases/holdout/`)
- Test: `supermodel/tests/test_scaffold_and_pin.py` (one new test)

**Interfaces:**
- Consumes: `kinds.get(name).template_dir` (Task 1).
- Produces:
  - `supermodel.paths.KINDS_DIR = PACKAGE_DIR / "kinds"`.
  - `supermodel.scaffold.copy_core(root: Path) -> None` and `supermodel.scaffold.apply_overlay(root: Path, kind: str) -> dict[str, str]` (copies the overlay over the tree and returns `{relpath: sha256}` of every file it wrote). `copy_template(root, kind)` = `copy_core` + `apply_overlay`. All of them skip `__pycache__` and `.DS_Store`.
  - The `conftest.template_project` fixture builds its tree with `copy_template(root, "supervised")`.

- [ ] **Step 1: Write the failing test**

```python
def test_copy_template_overlays_kind(tmp_path):
    scaffold.copy_template(tmp_path, "supervised")
    assert (tmp_path / "runner" / "run.py").exists()          # core
    assert (tmp_path / "modeling" / "base.py").exists()       # overlay
    assert "model class" in (tmp_path / "CLAUDE.md").read_text()
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `.venv/bin/pytest supermodel/tests/test_scaffold_and_pin.py::test_copy_template_overlays_kind -q`
Expected: FAIL with `AttributeError: module 'supermodel.scaffold' has no attribute 'copy_template'`

- [ ] **Step 3: Move the files, add `copy_template`, and point `init_project` and `conftest.template_project` at it**

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/supermodel selftest`
Expected: all PASS, and the snapshots reproduce with no update.

- [ ] **Step 5: Commit**

```bash
git add -A supermodel/template supermodel/kinds supermodel/paths.py supermodel/scaffold.py supermodel/tests
git commit -m "refactor: split project template into core and supervised overlay"
```

---

### Task 3: The runner seam (`runner/kind.py`) for supervised

**Files:**
- Create: `supermodel/kinds/supervised/template/runner/kind.py`
- Modify: `supermodel/template/runner/run.py`, `supermodel/integrity.py`, `supermodel/kinds/supervised/template/runner/CLAUDE.md` (add `kind.py` to the pinned list)
- Test: `supermodel/tests/test_runner_seam.py`, `supermodel/tests/test_enforcement.py` (one new test)

**Interfaces:**
- Consumes: `runner.train.train_folds(exp_id, out_dir)`, `eval.evaluate.evaluate(oof, split="dev")`, `C.primary_name`, `C.direction` (Task 1).
- Produces (project-local module `runner.kind`, the same three names in every pack):
  - `produce(exp_id: str, out_dir: Path, config_file: Path | None = None, inputs: Path | None = None) -> dict` writes outputs to `out_dir`, writes `out_dir/"info.json"`, and returns the info. Supervised ignores `config_file` and `inputs` and wraps `train_folds`. Its info is the existing fold-info dict, which includes `"folds"`.
  - `score(out_dir: Path, split: str = "dev", cases: Path | None = None) -> dict` returns the **normalized result**: `{"eval_version", "split", "primary": {"name", "value", "std", "per_unit"}, "direction", "secondary": {name: {"value", "std"}}, "checks": [{"name", "passed", "detail"}]}`. Supervised passes through every key `evaluate` returns, adds `primary.per_unit = primary.per_fold`, and sets `checks = []`.
  - `model_name(exp_cfg: dict) -> str`. Supervised returns `exp_cfg["estimator"]["name"]`.
  - CLI: `python -m runner.kind produce --config E### --out DIR [--config-file PATH] [--inputs PATH]` exits 0, or exits 1 after writing `DIR/error.json` as `{"error", "traceback"}`, the same shape `train.py` uses today.
- `run.py` changes:
  - the worker becomes `-m runner.kind produce`;
  - it reads `info.json`, scores via `runner.kind.score`, and takes the model via `runner.kind.model_name`;
  - it uses `C.primary_name/C.direction` instead of `cfg["metric"][...]`;
  - `paired_vs_best` reads `per_unit`, falling back to `per_fold` for old `results.json`;
  - `results.json["folds"]` is `info.get("folds")`;
  - any check with `passed: False` makes the row a crash, with error `check failed: <name>: <detail>` (first failing check);
  - the summary print renders `± n/a` when `std is None`.
- `integrity.PINNED_RUNNER` stays `("runner/run.py", "runner/ledger.py")`. A new `OPTIONAL_PINNED = ("runner/kind.py", "runner/data.py")` is hashed when the file exists **or** when the pinned hash set already lists it. `compute_hashes(root, pinned: dict | None = None)` receives the pinned hashes from `verify`.

- [ ] **Step 1: Write the failing tests**

```python
# test_runner_seam.py  (uses the e2e fixture's synth_regression project)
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

# test_enforcement.py
def test_legacy_pin_without_kind_file_verifies(tampered):
    """A project pinned before runner/kind.py existed still verifies."""
    root = tampered.root
    pin = json.loads(integrity.pin_path(root).read_text())
    kind_file = root / "runner" / "kind.py"
    kind_file.chmod(0o644); kind_file.unlink()
    pin["hashes"]["files"].pop("runner/kind.py")
    write_pin(root, pin)                               # helper: chmod 644, write, chmod 444
    assert integrity.verify(root) == []
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `.venv/bin/pytest supermodel/tests/test_runner_seam.py supermodel/tests/test_enforcement.py::test_legacy_pin_without_kind_file_verifies -q`
Expected: FAIL (`KeyError: 'per_unit'`, and no `runner/kind.py`)

- [ ] **Step 3: Implement `runner/kind.py` (supervised), the `run.py` changes and `integrity` optional pinning as specified above**

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/supermodel selftest`
Expected: all PASS, and the snapshots reproduce unchanged.

- [ ] **Step 5: Commit**

```bash
git add supermodel/kinds/supervised/template/runner supermodel/template/runner supermodel/integrity.py supermodel/tests
git commit -m "refactor: runner calls a pinned per-kind runner/kind.py"
```

---

### Task 4: Engine-side kind hooks, with supervised moved behind them

**Files:**
- Create: `supermodel/kinds/supervised/kind.py`
- Modify: `supermodel/kinds/base.py`, `supermodel/modeler.py`, `supermodel/scaffold.py`, `supermodel/experiments.py`, `supermodel/memory.py`, `supermodel/cli.py`
- Test: `supermodel/tests/test_kind_contract.py`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces (methods added to `Kind`; supervised implements all of them by moving today's code):

| Method | Supervised body comes from |
|---|---|
| `scaffold(root: Path, opts: dict) -> dict` returns `{"suggestions": {section: (value, reason)}}`. Writes `supermodel.yaml`, `eval/spec.md`, `memory/brief.md`, `memory/state.md` and the two EDA notebooks. | `init_project` body after the template copy (`render_config`, `spec_draft`, `brief_placeholder`, `initial_state`, notebooks) |
| `freeze(root: Path, cfg: dict) -> int`, interactive | `modeler.freeze` after `validate_for_freeze`/`require_terminal`/already-frozen checks, plus `write_frozen` |
| `unfreeze(root: Path) -> None` deletes this kind's sealed artifacts | the `eval/splits/*` deletion in `modeler.unfreeze` |
| `crown(root, exp_dir, results, manifest, staging: Path) -> dict` builds artifacts into `staging`, returns extra `champion.json` fields, raises `CrownError(msg)` on failure | the `runner.train --all` refit plus `champion_iterations` |
| `model_card(champion, exp_dir, cfg) -> str` | `_model_card` |
| `promote_score(root, champion, manifest, passphrase) -> dict` returns the normalized holdout result, raises `PromoteUnavailable(msg)` | holdout decrypt, `runner.predict` subprocess, `evaluate(split="holdout")`, saving `holdout_predictions.parquet` |
| `baseline_experiment(cfg) -> dict` | `{"model_class": "tabular", **baseline_config(task type), "seed": 42}` |
| `experiment_desc(exp_cfg) -> str` | `memory._exp_desc` |
| `describe(cfg, frozen: str) -> list[str]` returns the state-header lines after the title | the "Task:" and "Primary metric:" lines in `render_facts` |
| `primary_name(cfg)`, `direction(cfg)` | Task 1 |

- `CrownError` and `PromoteUnavailable` live in `kinds/base.py`.
- What stays in the core:
  - `modeler.freeze`: config validation, the terminal check, the already-frozen refusal, then `kind.freeze`.
  - `crown`: the integrity check, the ledger candidate check, staging, moving every child of `staging` into `champion/`, deleting any `champion/holdout_*` entry, `history.tsv` (format `cv_metric` sd-agnostic), `champion.json` (core fields + kind extras), decisions, commit, re-pin.
  - `promote`: champion and staleness checks, the passphrase, `kind.promote_score`, tolerance against `C.direction(cfg)`, reads, decisions, commit, re-pin. On `PromoteUnavailable` it prints the message and returns 2 **before** asking for the passphrase. `Kind.has_holdout(manifest) -> bool` is checked first, and supervised always returns True.
  - `unfreeze`: everything except the split deletion.
  - `memory.render_facts` formats the champion's `cv_metric.sd` as `n/a` when it is `None`.
- Re-exports the existing tests import: `supermodel.modeler.champion_iterations` and `supermodel.experiments.baseline_config` stay importable, as one-line imports from `supermodel.kinds.supervised.kind`.
- `scaffold.init_blank(root: Path, *, project_id: str | None = None, git_init: bool = True) -> dict` raises `AlreadyInitialized` if `supermodel.yaml` exists. It runs `copy_core`, writes `supermodel.yaml` (`project`, `kind: unset`, `keep_rule {k: 1.0, min_sd: 0.0001}`, `run {timeout_s: 3600}`), a blank brief, a state saying "Kind: not set — describe what you want to build", `decisions.md`, the ledger header, and a git commit. It returns `{"project_id"}`.
- `scaffold.configure(root: Path, kind: str, *, brief: str | None = None, answers: dict | None = None, force: bool = False, **opts) -> dict`:
  - refuses (`ConfigureRefused(msg)`) if `eval/manifest.json` exists;
  - when switching from another kind, refuses if any file recorded in `.supermodel/overlay.json` differs from its recorded hash, or if the ledger has rows, unless `force`. Otherwise it deletes the previous overlay's files;
  - then runs `apply_overlay`, writes `.supermodel/overlay.json` = `{"kind", "files": {rel: sha}}` (committed; added to the write guard's protected paths), sets `kind` in `supermodel.yaml`, calls `kind.scaffold(root, opts)`, logs a decision, and commits.
  - It returns the scaffold result.
- `scaffold.init_project(root, *, kind=None, project_id=None, brief=None, answers=None, git_init=True, **opts)` is the one-step shortcut: `init_blank`, then `configure` if `kind` or `opts` were given (`kind` defaults to `"supervised"` when supervised opts like `task_type` are present). Existing callers stay unchanged.
- CLI: `supermodel init` takes no required args. `--kind/--task/--target/--data/...` trigger the shortcut. A new `supermodel configure --kind {supervised,custom} [--force] [kind flags] [--brief] [--answers]` calls `scaffold.configure`. Supervised scaffold raises `ValueError` naming a missing `--task`, `--target` or `--data`.
- `memory.render_facts` and `/status` render a blank project as "Kind: not set" without crashing. `runner/run.py` refuses (exit 3) with the `kind: not set` message.

- [ ] **Step 1: Write the failing tests**

```python
from pathlib import Path
from supermodel import kinds
from supermodel.kinds.base import Kind
import ast

HOOKS = ["validate", "scaffold", "freeze", "unfreeze", "crown", "model_card", "promote_score", "has_holdout",
         "baseline_experiment", "experiment_desc", "describe", "primary_name", "direction"]

@pytest.mark.parametrize("name", ["supervised"])
def test_kind_implements_every_hook(name):
    k = kinds.get(name)
    for h in HOOKS:
        assert getattr(type(k), h) is not getattr(Kind, h), f"{name} does not implement {h}"
    assert k.template_dir.is_dir()

def test_blank_then_configure(tmp_path, anchor_env):
    from supermodel import scaffold
    root = tmp_path / "proj"; root.mkdir()
    scaffold.init_blank(root, project_id="blank")
    assert "kind: unset" in (root / "supermodel.yaml").read_text()
    assert not (root / "modeling").exists() and (root / "runner" / "run.py").exists()
    assert "Kind: not set" in memory.render_facts(root)
    (root / "data").mkdir(); frame("synth_regression").to_parquet(root / "data" / "d.parquet")
    scaffold.configure(root, "supervised", source="data/d.parquet", task_type="regression", target="y")
    assert (root / "modeling" / "base.py").exists() and "kind: supervised" in (root / "supermodel.yaml").read_text()

def test_switch_kind_refuses_edited_overlay(tmp_path, anchor_env):
    ...  # configure supervised, append a line to modeling/base.py, configure custom ->
         # ConfigureRefused naming modeling/base.py; with force=True -> modeling/base.py is the custom one

def test_configure_refuses_after_freeze(e2e):
    with pytest.raises(scaffold.ConfigureRefused, match="frozen"):
        scaffold.configure(e2e["synth_regression"].root, "custom", primary="x", direction="lower")

CORE = ["modeler.py", "scaffold.py", "memory.py", "experiments.py", "integrity.py", "template/runner/run.py"]

@pytest.mark.parametrize("rel", CORE)
def test_core_has_no_supervised_knowledge(rel):
    src = (Path(__file__).parents[1] / rel).read_text()
    for word in ("\"task\"", "'task'", "[\"metric\"]", "estimator", "build_splits", "fold_best"):
        assert word not in src, f"{rel} mentions {word}"
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `.venv/bin/pytest supermodel/tests/test_kind_contract.py -q`
Expected: FAIL (hooks not implemented; core files mention `"task"`)

- [ ] **Step 3: Move the code behind the hooks as tabled above**

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/supermodel selftest`
Expected: all PASS, and the snapshots reproduce unchanged.

- [ ] **Step 5: Commit**

```bash
git add supermodel
git commit -m "refactor: move supervised behavior behind Kind hooks"
```

---

### Task 5: Custom pack, project side (method, evaluator, runner)

**Files:**
- Create under `supermodel/kinds/custom/template/`:
  - `CLAUDE.md` (root rules plus a custom routing table)
  - `eda/CLAUDE.md`, `experiments/CLAUDE.md`
  - `eval/CLAUDE.md`, `eval/evaluate.py` (skeleton), `eval/helpers.py`
  - `modeling/__init__.py`, `modeling/CLAUDE.md`, `modeling/base.py`, `modeling/registry.py`, `modeling/methods/__init__.py`
  - `runner/CLAUDE.md`, `runner/kind.py`
- Test: `supermodel/tests/test_custom_runner.py`

**Interfaces:**
- Produces:
  - `modeling.base.Method`: `run(self, inputs: Path, out_dir: Path, params: dict, seed: int) -> None`.
  - `modeling.registry`: `register_method(name: str)` (class decorator; the class must subclass `Method`; a duplicate name raises `ValueError`), `METHODS: dict[str, type]`, `load_all()` (imports every module under `modeling.methods`), and `get_method(name: str) -> Method` (instance; unknown name raises `KeyError("method '<name>' is not registered")`).
  - `eval.helpers`: `check(name: str, passed: bool, detail: str = "") -> dict` and `result(primary: str, value: float, std: float | None = None, per_unit: list[float] | None = None, secondary: dict[str, float] | None = None, checks: list[dict] = ()) -> dict`. The second returns the raw shape `evaluate` must produce: `{"primary": {"name", "value", "std", "per_unit"}, "secondary": {name: {"value": v, "std": None}}, "checks": [...]}`.
  - `eval/evaluate.py` skeleton: `evaluate(out_dir: Path, split: str = "dev", cases: Path | None = None) -> dict`. Its body raises `NotImplementedError`, it carries the line `# SUPERMODEL_TODO: write the evaluator with the modeler before freeze`, and a docstring shows a filled example built with `helpers.result`/`helpers.check`.
  - `runner.kind` (custom), with the same three names as Task 3:
    - `produce` takes the experiment config from `config_file` if given, otherwise `experiments/<exp>/config.yaml`. The method is `exp_cfg["method"]["name"]`, with `params` and `seed`. `inputs` defaults to `eval/cases/dev` if it exists, else the resolved `data.source`, else `None`. It writes to `out_dir/"outputs"`, and raises `RuntimeError("method wrote no outputs")` if that directory is empty afterwards. Info is `{"method": name, "inputs": str(inputs)}`.
    - `score` calls `eval.evaluate.evaluate(out_dir/"outputs", split, cases or <default dev cases>)` and then `normalize(raw, cfg, manifest)`.
    - `model_name(exp_cfg)` returns `exp_cfg["method"]["name"]`.
  - `runner.kind.normalize(raw: dict, cfg: dict, manifest: dict) -> dict` adds `eval_version`, `split` and `direction` (from config), and raises `ResultError` (a subclass of `ValueError`) for any rule in Review Focus #2.

- [ ] **Step 1: Write the failing tests** (in-process, on a `copy_template(tmp, "custom")` tree put on `sys.path` in a fresh subprocess via a small `run_py(root, code)` helper, because `modeling`/`runner` names clash with the supervised `template_project` already imported)

```python
GOOD = {"primary": {"name": "goal_error", "value": 0.1, "std": None, "per_unit": [0.1, 0.1]},
        "secondary": {}, "checks": [{"name": "sums", "passed": True, "detail": ""}]}

def test_normalize_accepts_good(custom_tree):
    out = run_py(custom_tree, f"from runner.kind import normalize; print(json.dumps(normalize({GOOD!r}, CFG, MAN)))")
    assert out["direction"] == "lower" and out["eval_version"] == 1 and out["primary"]["std"] is None

@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.pop("primary"), "primary"),
    (lambda r: r["primary"].update(value=float("nan")), "finite"),
    (lambda r: r["primary"].update(name="other"), "evaluation.primary"),
    (lambda r: r["primary"].update(std=-1.0), "std"),
    (lambda r: r["checks"].append({"name": "x"}), "checks"),
])
def test_normalize_rejects_malformed(custom_tree, mutate, match):
    raw = copy.deepcopy(GOOD); mutate(raw)
    err = run_py_err(custom_tree, f"from runner.kind import normalize; normalize({raw!r}, CFG, MAN)")
    assert "ResultError" in err and match in err

def test_registry_duplicate_and_unknown(custom_tree):
    err = run_py_err(custom_tree, "from modeling.registry import get_method; get_method('nope')")
    assert "method 'nope' is not registered" in err

def test_skeleton_has_todo_marker(custom_tree):
    assert "SUPERMODEL_TODO" in (custom_tree / "eval" / "evaluate.py").read_text()

def test_produce_refuses_empty_outputs(custom_tree):
    # registers a method that writes nothing, then calls produce
    ...  # assert "method wrote no outputs" in error.json["error"]
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `.venv/bin/pytest supermodel/tests/test_custom_runner.py -q`
Expected: FAIL (`KeyError: 'custom'` from `copy_template`, because there's no overlay yet)

- [ ] **Step 3: Write the overlay files to the interfaces above.** The `CLAUDE.md` files restate the core rules in kind-neutral words: never compute scores yourself; experiments hold config only; within noise is inconclusive. The routing table covers: new method → `modeling/methods/` plus a registered class; the evaluator is the modeler's and frozen; `/new-experiment` changes `method.params` or `method.name`.

- [ ] **Step 4: Run them and confirm they pass**

Run: `.venv/bin/pytest supermodel/tests/test_custom_runner.py -q`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add supermodel/kinds/custom supermodel/tests/test_custom_runner.py
git commit -m "feat: custom kind project template (Method, frozen evaluator, runner seam)"
```

---

### Task 6: Custom pack, engine side (scaffold, freeze, crown, promote, guards)

**Files:**
- Create: `supermodel/kinds/custom/kind.py`
- Modify: `supermodel/kinds/__init__.py` (register), `supermodel/guards.py`, `supermodel/eda.py` (add `write_generic_notebook`), `supermodel/tests/test_kind_contract.py` (add `"custom"` to the parametrize)
- Test: `supermodel/tests/test_custom_engine.py`

**Interfaces:**
- Consumes: the `Kind` hooks (Task 4), the custom overlay (Task 5), `modeler._encrypt/decrypt/_ask_passphrase` (move them to `supermodel/crypto.py` if importing `modeler` from a kind would create a cycle).
- Custom hook behavior:
  - `scaffold(root, opts)` (called from `scaffold.configure`). `opts` keys: `primary: str`, `direction: str`, optional `source: str`, optional `answers: dict` (free-form context; every key optional; recognised keys `purpose, inputs, outputs, how_judged, constraints, current_approach, context`). It writes:
    - `supermodel.yaml`: `project`, `kind: custom`, `data` (only if `source`), `evaluation {primary, direction, secondary: []}` carrying `# suggested: confirm before freeze — <reason>`, `keep_rule {k: 1.0, min_sd: 0.0001}`, `promote {tolerance: 0.01, max_holdout_reads: 5}`, `run {timeout_s: 3600}`;
    - `eval/spec.md` (how attempts are judged, from `how_judged`/`constraints`);
    - `eval/cases/dev/.gitkeep`;
    - the brief and initial state;
    - the EDA `_template.ipynb` and `00-overview.ipynb` via `eda.write_generic_notebook(path, question, title)` (cells: title/question markdown, then a code cell listing `eval/cases/dev` and loading `data.source` if set).
  - `freeze(root, cfg)` steps, in order:
    1. Refuse (return 2) if any `eval/*.py` contains `SUPERMODEL_TODO`, naming the file.
    2. Refuse if `eval.evaluate.evaluate` isn't callable.
    3. Refuse if `eval/cases/holdout/` exists (or `holdout.tar.age` exists) and the `promote` section is missing.
    4. Print a summary (dev case count, holdout case count, evaluation section) and require typing `freeze`.
    5. If `eval/cases/holdout/` exists: ask for the passphrase (confirm), build an in-memory `tar.gz` of it, encrypt it to `eval/cases/holdout.tar.age`, then `shutil.rmtree` the plaintext. If only `holdout.tar.age` exists (a re-freeze), keep it.
    6. Write the manifest: `eval_version` (honoring `.next_version`), `frozen_at`, `git_commit`, `kind: "custom"`, `has_holdout`, `files` (sha256 of every file under `eval/` except `manifest.json`, `spec.md` and `__pycache__`), `config` (core plus custom pinned sections), `config_section_hashes`, `case_counts {dev, holdout}`.
    7. Append to `spec.md`, log a decision, and commit `eval`, `supermodel.yaml`, `memory/decisions.md`.
  - `unfreeze(root)` is a no-op. The sealed tarball survives for re-freeze.
  - `crown(...)` copies `exp_dir/artifacts/outputs` to `staging/outputs` and returns `{}`.
  - `has_holdout(manifest)` returns `manifest.get("has_holdout", False)`.
  - `promote_score(...)`:
    1. Decrypt the tarball into a `tempfile.TemporaryDirectory()` outside the project.
    2. Run `python -m runner.kind produce --config champion --config-file champion/config.yaml --inputs <tmp>/cases --out <tmp>/out` in a subprocess. A nonzero exit raises `RuntimeError` with the error.json message. Core `promote` catches any exception from `promote_score` other than `PromoteUnavailable`, prints it and returns 1, without counting a holdout read.
    3. Score in process via the project's `runner.kind.score(<tmp>/out, split="holdout", cases=<tmp>/cases)`.
    4. Copy `<tmp>/out/outputs` to `champion/holdout_outputs/`.
  - `baseline_experiment(cfg)` returns `{"method": {"name": "TODO", "params": {}}, "seed": 42}`.
  - `experiment_desc(exp_cfg)` returns `name` plus `params` as `k=v` pairs.
  - `describe(cfg, frozen)` returns `[f"Kind: custom; {frozen}", f"Primary metric: {primary} ({direction} better)"]`.
  - `model_card` has sections "What it is" (method, CV value ± sd-or-n/a), "Config", "Known weaknesses: TODO".
- Guards: `HOLDOUT` regex also matches `holdout\.tar\.age` and `cases/holdout`. The Read/Bash guard uses the same reason text as today's holdout block.

- [ ] **Step 1: Write the failing tests** (an in-process scaffold under `anchor_env`, with `pexpect` for freeze via the existing `Project.tty` pattern)

```python
def test_custom_init_writes_tree_and_markers(custom_fresh):
    root = custom_fresh
    assert (root / "eval" / "evaluate.py").exists() and (root / "modeling" / "registry.py").exists()
    cfg_text = (root / "supermodel.yaml").read_text()
    assert "kind: custom" in cfg_text and len(C.suggested_markers(cfg_text)) == 1
    assert not (root / "eval" / "build_splits.py").exists()

def test_freeze_refuses_todo_evaluator(custom_confirmed):
    rc, out = custom_confirmed.freeze_custom()
    assert rc == 2 and "SUPERMODEL_TODO" in out and "eval/evaluate.py" in out

def test_custom_holdout_sealed_and_guarded(custom_frozen_with_holdout):
    p = custom_frozen_with_holdout
    assert not (p.root / "eval" / "cases" / "holdout").exists()
    assert (p.root / "eval" / "cases" / "holdout.tar.age").exists()
    m = json.loads((p.root / "eval" / "manifest.json").read_text())
    assert m["kind"] == "custom" and m["has_holdout"] and "eval/cases/holdout.tar.age" in m["files"]
    for cmd in ["cat eval/cases/holdout.tar.age", "ls eval/cases/holdout"]:
        with pytest.raises(guards.Block, match="holdout"):
            guards.check_bash(cmd, p.root)

def test_tampered_evaluator_blocks_run(custom_frozen_with_holdout):
    ...  # chmod +w eval/evaluate.py, append a comment; `python runner/run.py E001` exits 3 with "manifest"

def test_unfreeze_keeps_sealed_holdout(custom_frozen_with_holdout):
    ...  # unfreeze -> holdout.tar.age still present, manifest gone, .next_version == "2"
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `.venv/bin/pytest supermodel/tests/test_custom_engine.py supermodel/tests/test_kind_contract.py -q`
Expected: FAIL (`kinds.get('custom')` lacks the hooks)

- [ ] **Step 3: Implement `kinds/custom/kind.py`, the guard regex and `write_generic_notebook` to the behavior above**

- [ ] **Step 4: Run them and confirm they pass**

Run: `.venv/bin/pytest supermodel/tests/test_custom_engine.py supermodel/tests/test_kind_contract.py supermodel/tests/test_enforcement.py -q`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add supermodel/kinds supermodel/guards.py supermodel/eda.py supermodel/tests
git commit -m "feat: custom kind scaffold, freeze, crown, promote and holdout guards"
```

---

### Task 7: End-to-end custom flow on a revenue-breakdown toy

**Files:**
- Create: `supermodel/testing/revenue.py`, `supermodel/testing/custom_project.py`, `supermodel/tests/test_custom_e2e.py`
- Modify: `supermodel/tests/conftest.py` (session fixture `custom_e2e`)

**Interfaces:**
- Produces:
  - `supermodel.testing.revenue.make_cases(dest: Path, n: int, seed: int) -> None` writes `case_###.json` files as `{"goal": float, "history": {segment: [8 quarterly values]}, "actual": {segment: float}}`. Use segments `a`, `b`, `c`, each with linear growth and different slopes, plus small noise in history. `actual` is the next-quarter linear-trend extrapolation per segment, rescaled so it sums exactly to `goal`.
  - `REVENUE_METHODS` (module source string) registers:
    - `proportional`: last-quarter shares × goal;
    - `trend`: linear-fit next-quarter values, rescaled to goal;
    - `broken_sum`: proportional × 1.1, which violates the sum;
    - `crashing`: raises `RuntimeError("boom")`;
    - `silent`: writes nothing.
    Each writes `outputs/<case>.json` as `{segment: value}`.
  - `REVENUE_EVALUATOR` (source string for `eval/evaluate.py`) computes primary `goal_error` = mean over cases of the mean absolute percentage error vs `actual`, with `std=None` and `per_unit` = per-case errors. Checks are `sums_to_goal` (`abs(sum - goal) <= 1e-6 * goal` for every case) and `non_negative`.
  - `CustomProject` (subclasses `testing.project.Project`, reusing `run_cmd/cli/tty/git/run/ledger/row/results/exp_dir/new_experiment`):
    - `create(base, name, with_holdout: bool)` runs the two-step path: `supermodel init --project-id test-<name>`, then `supermodel configure --kind custom --primary goal_error --direction lower`, writes 12 dev cases (seed 0), plus 4 holdout cases (seed 1) when `with_holdout`, writes the methods module to `modeling/methods/testing_methods.py` and the evaluator to `eval/evaluate.py`, strips the `# suggested:` marker, commits, and installs hooks.
    - `freeze_custom()` answers `Type 'freeze'`, then the passphrase prompts only when `with_holdout`.
  - `custom_flow(base, name, with_holdout) -> CustomProject` runs: freeze → pin → E001 proportional → E002 trend → E003 broken_sum → E004 crashing → E005 silent → E006 trend with seed 7 (parent E002) → crown E002 → promote → `wrap-up --next "try seasonality"`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.fixture(params=["with_holdout", "no_holdout"])
def cp(custom_e2e, request):
    return custom_e2e[request.param]

def test_custom_statuses(cp):
    got = {r["id"]: r["status"] for r in cp.ledger()}
    assert got == {"E001": "keep", "E002": "keep", "E003": "crash", "E004": "crash",
                   "E005": "crash", "E006": "inconclusive"}
    assert cp.ledger()[1]["model"] == "trend"
    assert cp.results_by_id("E003")["error"].startswith("check failed: sums_to_goal")

def test_custom_crashes_leave_no_artifacts(cp):
    for eid in ("E003", "E004", "E005"):
        assert not (cp.exp_dir_by_id(eid) / "artifacts").exists()
    assert "method wrote no outputs" in cp.results_by_id("E005")["error"]
    assert "boom" in cp.results_by_id("E004")["error"]

def test_custom_flow_without_std_renders_everywhere(cp):
    assert cp.ledger()[0]["metric_sd"] == ""
    state = (cp.root / "memory" / "state.md").read_text()
    assert "Kind: custom" in state and "E002" in state
    assert "± n/a" in (cp.root / "champion" / "model_card.md").read_text()
    assert cp.cli("status").returncode == 0

def test_custom_paired_comparison(cp):
    assert cp.results_by_id("E006")["paired_vs_best"]["against"] == "E002"

def test_custom_promote(custom_e2e):
    yes, no = custom_e2e["with_holdout"], custom_e2e["no_holdout"]
    assert yes.promote_rc == 0, yes.promote_output
    ch = json.loads((yes.root / "champion" / "champion.json").read_text())
    assert ch["promoted"] and ch["holdout_reads"] == 1
    assert (yes.root / "champion" / "holdout_outputs").is_dir()
    assert no.promote_rc == 2 and "no sealed holdout" in no.promote_output
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `.venv/bin/pytest supermodel/tests/test_custom_e2e.py -q`
Expected: FAIL with `fixture 'custom_e2e' not found`

- [ ] **Step 3: Implement `revenue.py`, `custom_project.py` and the `custom_e2e` fixture (both projects in parallel with `ThreadPoolExecutor`, as `e2e` does). Add `results_by_id` and `exp_dir_by_id` helpers.**

- [ ] **Step 4: Run them, then the full suite**

Run: `.venv/bin/pytest supermodel/tests/test_custom_e2e.py -q && .venv/bin/supermodel selftest`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add supermodel/testing supermodel/tests
git commit -m "test: end-to-end custom kind flow on a revenue-breakdown toy"
```

---

### Task 8: Docs, setup-from-context command and skill

**Files:**
- Modify: `commands/init-project.md`, `supermodel/template/.claude/commands/setup.md`, `supermodel/template/.claude/commands/brief.md`, `SKILL.md`, `README.md`, `docs/spec.md`
- Test: `supermodel/tests/test_docs.py`

**Interfaces:**
- `commands/init-project.md` (user-level) becomes short. It runs `supermodel init`, prints the `sudo supermodel install --project "$PWD"` step, and ends with "Tell me what you want to build: a sentence, a doc or a data path is enough." It asks no questions.
- `supermodel/template/.claude/commands/setup.md` (project-level `/setup`) implements spec §6 step 2:
  1. Read the context and profile any data with `supermodel profile`.
  2. Infer the kind and the values.
  3. Run `supermodel configure --kind ...` with `--brief` (open questions listed) and `--answers`.
  4. For custom, draft `eval/evaluate.py` and leave `SUPERMODEL_TODO` on any uncertain part.
  5. Reply with one summary: kind, guesses with reasons, open questions, and the freeze/pin commands.
  It asks a question only if no runnable configuration is possible, and then only one. Re-running it updates the guesses or switches the kind, following `configure`'s refusals.
- `docs/spec.md` "First run: project intake" is replaced by "First run: setup from context", matching the above. The `/brief` command wording changes from "re-runs the relevant questions" to "updates the brief from new context".
- `SKILL.md` description no longer says "ML models" only. It names both kinds in one line each.
- `docs/spec.md` gains a "Project kinds" section that links the design doc and states the core/pack split table (spec §1). Its "Task-agnostic" goal line is updated to mention kinds.

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path
ROOT = Path(__file__).parents[2]

def test_docs_mention_kinds():
    init = (ROOT / "commands" / "init-project.md").read_text()
    setup = (ROOT / "supermodel" / "template" / ".claude" / "commands" / "setup.md").read_text()
    assert "supermodel init" in init and "Intake interview" not in init
    assert "supermodel configure --kind" in setup and "one question at a time" not in setup.lower()
    assert "custom" in (ROOT / "SKILL.md").read_text().split("---")[1]
    assert "## Project kinds" in (ROOT / "docs" / "spec.md").read_text()
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `.venv/bin/pytest supermodel/tests/test_docs.py -q`
Expected: FAIL

- [ ] **Step 3: Edit the four docs as specified**

- [ ] **Step 4: Run it and confirm it passes, then the full suite**

Run: `.venv/bin/pytest supermodel/tests/test_docs.py -q && .venv/bin/supermodel selftest`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add commands SKILL.md README.md docs/spec.md supermodel/tests/test_docs.py
git commit -m "docs: describe project kinds in intake, skill, README and spec"
```
