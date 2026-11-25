# Project kinds: a shared core plus pluggable packs

Nov 25, 2026 · Design · Status: draft for review

## Intent

Supermodel should be useful for any model the modeler wants to build: supervised, unsupervised, optimization, simulation, or anything else. Today it only fits supervised learning, because the `fit(X, y, meta)` / `predict` contract, the split and fold policies, the task list and the intake interview are built into the engine and the template.

What makes Supermodel worth using is not ML-specific. The modeler can trust results without checking each step because:

- a frozen, pinned evaluator scores every attempt;
- a ledger is written by the runner, never by the agent;
- experiments are config only, and each maps to a git commit;
- one champion is chosen by the modeler;
- guards are root-owned and outside the agent's reach;
- memory carries over between sessions.

This change keeps that layer for every kind of problem, and makes the supervised machinery one pack you opt into from `supermodel.yaml`.

**Motivating example.** A revenue scenario engine takes a revenue goal and breaks it down into components (segments, channels, price × volume, and so on). It could be framed as supervised (backtest the breakdown against past actuals), as optimization (find a breakdown that meets the goal under constraints), or as simulation. Supermodel should not force one framing.

## Goals

- **The config picks the kind.** A new top-level `kind:` in `supermodel.yaml` (`supervised` or `custom` in this version) decides which pack is active. Supervised-only behavior runs only when `kind: supervised`.
- **Supervised stays exactly as strict as today**: splits, folds, sealed holdout, leakage rules, preprocessing and early stopping on training rows only, and built-in metrics.
- **`custom` covers everything else.** The modeler writes the method (what an attempt does) and the evaluator (how attempts are judged). Supermodel freezes and pins the evaluator, runs attempts, writes the ledger, applies the keep rule, and manages the champion.
- **The core never changes when a kind is added.** Later packs (optimization, simulation, unsupervised) plug in the same way `custom` does.
- **Blank project first, context later.** `supermodel init` makes an empty project. Later, `/setup` turns the modeler's context into a configured project with every guess marked for review. There's no interview (see §6).
- **Existing projects keep working.** A `supermodel.yaml` without `kind:` is treated as `supervised`, and existing pins stay valid.

## Non-goals

- Built-in evaluation for anything except supervised. Non-supervised kinds use a user-defined evaluator.
- Dedicated `optimization`, `simulation` or `unsupervised` packs. The design makes room for them, and `custom` covers them for now.
- Human-judgment scoring, such as a reviewer rating outputs. It's left for later and has no hooks in this version.
- Any change to the guard model, the trust anchor, sudo pinning, or the passphrase-held holdout.

## Anti-goals (a failure even if it works)

- **The agent can change how attempts are judged in a `custom` project.** The user-defined evaluator must be frozen and pinned exactly like `eval/` is today.
- **Supervised guarantees get weaker.** Example: a supervised project could route around the fold/holdout machinery by declaring itself `custom`. Allowing this is fine because it's an explicit, pinned modeler choice. Weakening the `supervised` pack itself is not.
- **`if kind == "supervised"` checks spread through the core.** Any kind-specific behavior belongs in the pack.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Add `type: supervised \| custom` and wrap supervised code in `if` branches | Fastest. Checks spread through runner, eval and config, and every new kind adds more. |
| **B** | **Shared core plus kind packs selected by `kind:`** | **More up-front restructuring. Adding a kind never touches the core, and supervised keeps its strictness.** |
| C | Fully generic: everything goes through a custom evaluator, and supervised becomes helpers | Smallest core. Loses the structural guarantee that preprocessing and early stopping never see held-out rows, which is the main reason to use Supermodel for supervised work. |

**Chosen: B** (modeler's pick, Nov 25 2026).

## Design

### 1. What's core and what's a pack

| Core (every kind) | Supervised pack | Custom pack |
|---|---|---|
| `runner/run.py`: pin check, dirty-tree check, commit, subprocess plus timeout, ledger write, keep rule | X/y/meta contract, `ModelClass`, steps, estimators, registry | `Method` interface plus registry |
| `runner/ledger.py`, keep rule, statuses | `eval/build_splits.py`, folds, sealed holdout | `eval/evaluate.py` written by the modeler, plus optional sealed holdout cases |
| Champion lifecycle (`crown`, `promote`, `history.tsv`, staleness) | `eval/metrics.py`, built-in metric names and directions | Evaluator result contract (below) |
| Pin and manifest hashing, guards, hooks, managed settings | Config sections `task`, `split`, `holdout`, `metric` | Config section `evaluation` |
| Memory: brief, state, decisions, sessions, `/wrap-up`, `/status` | Best-guess suggestions for split, holdout and metric, plus leakage rules | Best-guess evaluation section and evaluator draft |
| Experiments folder, `/new-experiment`, config-only rule | Leakage-aware EDA helpers | Generic EDA notebook |
| Config sections `project`, `kind`, `data`, `keep_rule`, `promote`, `run` | Baseline estimators per task type | Baseline is whatever method the modeler names first |

### 2. Config

```yaml
project: {id: revenue-engine-1a2b3c4d}
kind: custom                 # supervised (default when absent) | custom
data: {source: data/}        # optional for custom
evaluation:                  # custom only; pinned
  primary: goal_error        # name the evaluator reports as primary
  direction: lower           # higher | lower
  secondary: [constraint_slack, max_component_shift]
keep_rule: {k: 1.0, min_sd: 0.001}
promote: {tolerance: 0.02, max_holdout_reads: 5}   # optional for custom; only if holdout cases exist
run: {timeout_s: 3600}
```

- `kind: supervised` uses exactly today's schema (`task`, `split`, `holdout`, `metric`, ...).
- Each pack owns validation for its own sections and declares which sections are pinned. Core pins `kind`, `keep_rule` and `promote`. Supervised adds `task`, `split`, `holdout` and `metric`. Custom adds `evaluation`.
- **Back-compat:** with no `kind:` key, the kind is `supervised` and `kind` is left out of the section hashes, so existing pins verify unchanged.
- The `# suggested:` marker rule applies to every pinned section, for every kind.

### 3. The runner seam

`runner/run.py` stays the single entry point and loses all supervised knowledge. It calls a pack-provided, pinned `runner/kind.py` with two functions:

```python
def produce(exp_id: str, out_dir: Path) -> dict:
    """Run in the timed subprocess. Write the attempt's outputs to out_dir; return info for run.log/results.json."""

def score(out_dir: Path, split: str = "dev") -> dict:
    """Score outputs with the frozen evaluator. Return the normalized result below. Raise to signal crash."""
```

The normalized result is the same for every kind:

```python
{
  "eval_version": 1,
  "primary":   {"name": "goal_error", "value": 0.031, "std": 0.004 | None, "per_unit": [..] | None},
  "direction": "lower",
  "secondary": {"constraint_slack": {"value": ..., "std": ...}, ...},
  "checks":    [{"name": "components_sum_to_goal", "passed": True, "detail": ""}],
}
```

- The **supervised** `kind.py` wraps today's `train_folds` plus `eval/evaluate.py`. "Units" are folds, so `per_unit` is per-fold scores and the paired comparison works as today.
- The **custom** `kind.py` builds the method from the experiment config, runs it, and calls the modeler's frozen `eval/evaluate.py`.
- **Checks:** any failed check makes the run a `crash` row whose error names the check. A failed check never produces a score. This is the optimization "feasibility" guard. (Builder may choose a separate `invalid` status instead; see Left to the builder.)
- **Keep rule:** unchanged. When `std` is `None`, the noise band is `k × min_sd`, which is effectively an absolute minimum improvement. Paired comparison runs only when both results have `per_unit` lists of equal length.
- `runner/kind.py` joins `run.py`, `ledger.py` and `data.py` in the pinned runner files. (`data.py` moves into the supervised pack.)

### 4. Custom pack: method and evaluator

**Method** (`modeling/`, agent-editable, same folder name for every kind):

```python
@register_method("proportional_split")
class ProportionalSplit(Method):
    def run(self, inputs: Path, out_dir: Path, params: dict, seed: int) -> None: ...
```

- **Case layout (amended at final review, ruling R9).** Each split is a folder with two subfolders: `eval/cases/<split>/inputs/` holds what a method may see, and `eval/cases/<split>/answers/` holds what only the evaluator sees, one file per case in each, with the same name. Dev and holdout use the same layout.
- `inputs` is `eval/cases/dev/inputs/` when it exists, otherwise `data.source`. A method never receives `answers/`.
- The method writes files to `out_dir` and must not read `eval/` beyond `inputs`. A run that writes anywhere outside its experiment folder and `modeling/` is a crash row, never a score. The existing guards and import direction already enforce most of this. The rule is stated in `modeling/CLAUDE.md`.
- Experiment `config.yaml` is `{method: {name, params}, seed, hypothesis, parent}`. It contains no Python, as today.

**Evaluator** (`eval/evaluate.py`, written with the modeler before freeze, then frozen):

```python
def evaluate(out_dir: Path, split: str = "dev", cases: Path | None = None) -> dict: ...  # returns the normalized result
```

- `cases` is the split's folder (`eval/cases/<split>/`, holding `inputs/` and `answers/`). For dev without cases, it falls back to `data.source`.
- Check `detail` strings are persisted to the ledger, `champion.json` and `memory/decisions.md`, so they describe a failure and never carry case data.
- The template ships a commented skeleton plus a `checks` helper. `/init-project` drafts it from the modeler's context, and the modeler confirms it before freeze, just as split, holdout and metric are confirmed today.
- **Optional holdout cases.** If the modeler supplies them, `supermodel freeze` encrypts the whole `eval/cases/holdout/` folder (`inputs/` and `answers/`) with the passphrase, exactly like today's holdout. Freeze refuses a holdout folder whose `inputs/` is empty (and a dev folder that has files but an empty `inputs/`). `promote` decrypts in memory, unpacks only `inputs/` for the champion's method (run in a subprocess, outside the project), and unpacks the answers into a fresh folder only after the method has exited, then scores with `split="holdout"`. The answers never sit on disk while agent code runs, as supervised keeps the holdout target in the parent process. With no holdout cases, `promote` reports that it's unavailable for this project, and crowning still works.
- **Promote scores the crowned code (ruling R10).** Promote refuses, before asking for the passphrase, unless `modeling/` matches the champion's commit (`git diff --quiet <commit> -- modeling/` and no untracked files there). After changing methods, the modeler re-runs and re-crowns.

**Champion for custom.** `crown` copies the experiment's config, commit, result and outputs into `champion/`. There's no refit step, since that concept is supervised-only and lives in the supervised pack's crown hook.

### 5. Engine-side pack interface

```
supermodel/
  kinds/
    __init__.py          # registry: kind name -> Kind
    base.py              # Kind protocol
    supervised/
      kind.py            # today's supervised logic, moved
      template/          # overlay: eval/build_splits.py, metrics.py, modeling/{steps,estimators,model_classes}, runner/{kind,data,train,predict}.py, CLAUDE.md files
    custom/
      kind.py
      template/          # overlay: eval/evaluate.py skeleton, modeling/{base,registry}.py for Method, runner/kind.py, CLAUDE.md files
  template/              # core template only: runner/run.py, runner/ledger.py, experiments/, memory/, champion/, .claude/, root CLAUDE.md
```

The `Kind` protocol covers everything the core currently does in a supervised-specific way:

| Hook | Replaces today's |
|---|---|
| `validate(cfg, complete)` and `pinned_sections` | Supervised parts of `config.validate`, `PINNED_SECTIONS` |
| `scaffold(root, opts)` (from inferred values plus free-form context) | `scaffold.init_project`, `profile.suggest`, `spec_draft` |
| `freeze(root, passphrase)` returning manifest | `modeler.freeze` / `write_frozen` |
| `crown(root, exp_dir)` and `promote(root, passphrase)` | Refit/holdout parts of `modeler.crown` / `promote` |
| `baseline_experiment(cfg)` | `experiments.baseline_config` |
| `eda_helpers` | Target/leak helpers in `eda.py` |

Scaffolding copies the core template, then the kind's overlay. The root `CLAUDE.md` routing table and `/init-project` branch on kind in one place: Claude infers the kind from the modeler's context.

### 6. Setup in two steps: blank project first, context later (both kinds)

There's no setup interview. Setup happens in two separate steps.

**Step 1: `supermodel init` creates a blank project.** It takes no arguments and needs no data. It writes:
- the core template: `runner/run.py`, `runner/ledger.py`, `.claude/`, `memory/`, `experiments/ledger.tsv`, `.gitignore`;
- a generic root `CLAUDE.md` that says "kind not set: when the modeler describes what they want, run `/setup`";
- `supermodel.yaml` containing only `project: {id}`, `kind: unset`, `keep_rule`, `run`;
- a blank brief and state, and a git commit.

The modeler can run `sudo supermodel install` right after this.

With `kind: unset`, `supermodel check`, `freeze` and `runner/run.py` refuse with "kind not set; describe what you want to build and Claude will run /setup". A config with **no** `kind:` key still means supervised, for existing projects.

**Step 2: `/setup <context>` configures it.** The modeler gives whatever context they have: a sentence, a doc, a data path. Claude:
1. reads it, plus a schema-only profile of any data;
2. infers the kind and every config value (supervised: task, target, ID/time columns, split, holdout, metric; custom: inputs, outputs, the primary score and direction, likely checks, whether holdout cases make sense);
3. runs `supermodel configure --kind <kind> ...`. This applies the kind's template overlay (replacing the generic root `CLAUDE.md`) and writes the kind's config sections. Every guessed pinned value gets `# suggested: <reason>`;
4. for custom, drafts `eval/evaluate.py`, leaving `SUPERMODEL_TODO` on any uncertain part;
5. puts what it couldn't infer into `memory/brief.md` as open questions, not prompts;
6. replies with one summary: the kind, its guesses with reasons, and the open questions.

Claude asks a question only when it can't produce any runnable configuration, and then just one.

**Reconfiguring.** `/setup` can run again until freeze. It can update the guesses or switch the kind. Switching removes the previous kind's overlay files. It refuses if any of them was edited since it was copied (compared by hash against the overlay), or if the ledger has rows, unless the modeler passes `--force`. After freeze, `configure` refuses, and the modeler has to unfreeze first.

**One-step shortcut.** `supermodel init` with kind flags (today's `--task/--target/--data`, or `--kind custom ...`) runs init and then configure. Existing scripts and tests keep working.

The trust guarantee doesn't depend on any interview. It depends on freeze refusing while any `# suggested:` marker or `SUPERMODEL_TODO` remains.

For the revenue engine: `supermodel init`, then "here's last year's revenue by segment in data/rev.parquet; I want to break a quarterly goal into segment targets." Claude configures `kind: custom` with a suggested `goal_error` (backtest error, lower is better), a `sums_to_goal` check, and the most recent quarter as holdout cases: each case's goal and segment history in `eval/cases/holdout/inputs/case_###.json`, and the realised split in `eval/cases/holdout/answers/case_###.json`.

### 7. Testing

- The whole existing suite passes unchanged against `kind: supervised`, including the ledger snapshots under `supermodel/tests/snapshots/`. This is the regression bar for the refactor.
- One test covers a config with no `kind:` key, and verifies that an existing pin still verifies.
- A new end-to-end custom-kind test uses a small revenue-disaggregation toy: two methods, an evaluator with one failing check case. It covers scaffold, freeze, pin (sandboxed), run, the ledger row, keep/discard/inconclusive with and without `std`, a crash on a failed check, crown, and promote with and without holdout cases.
- Pack contract tests: every registered kind passes the same `Kind` protocol tests.

## Calls I made (please check)

1. **The folder name stays `modeling/`** for every kind, which avoids churn. "Model" covers a revenue model or a solver fine.
2. **A failed evaluator check is a `crash` row**, not a new status. This keeps the ledger schema and statuses unchanged.
3. **Holdout and `promote` are optional for `custom`**, and on by default for supervised as today.
4. **A missing `kind:` means `supervised`**, with no migration step for existing projects.
5. **The ledger's `model` column keeps its name** and holds the estimator name (supervised) or method name (custom).
6. **The revenue-disaggregation toy is the custom-kind example and test fixture.**
7. **Setup has no interview for either kind.** Claude asks only when it can't produce a runnable configuration. (Your call, added after review.)
8. **Two-step setup** (your call): a blank `init`, then `/setup` → `supermodel configure`. A blank project says `kind: unset`, while a missing `kind:` key still means supervised. The kind can change until freeze, guarded against overwriting edited files or existing ledger rows unless `--force`.

## Left to the builder

- Exact module boundaries when moving supervised code into `kinds/supervised/`, as long as the existing tests and snapshots pass.
- Whether a distinct `invalid` status is clearer than reusing `crash` for failed checks. If changed, update `ledger.STATUSES`, `/status` and the spec.
- The custom evaluator skeleton's helper API (`check(name, cond, detail)`, and so on).
- How `/init-project` (a markdown command) branches by kind, whether through one file with sections or one include per kind.
- Updating `docs/spec.md`, `SKILL.md` and the template `CLAUDE.md` files to describe kinds.
