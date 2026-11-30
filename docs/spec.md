# Supermodel — Build Spec

Nov 25, 2026 · @Jeff · Revision 2 (modeler-defined splits, trust anchor, champion model, early-stopping fix)

## Overview

Supermodel lets you train and evaluate any ML model by talking to Claude Code. The scaffold decides where each piece lives and how it's called, so the results can be trusted without checking each step. It's a repo scaffold plus a Claude Code skill. A human leads each session, and Claude routes each request to the right folder and command.

## Goals

- **Just works.** You say what you want ("look at the class balance", "try LightGBM with target encoding", "what's our best model?"), and Claude knows which folder, command and pipeline step to use without being told.
- **Trustworthy by construction.** Splits and scoring are frozen and hashed, preprocessing and early stopping see only training rows, and results are written by the runner, not typed by the agent. The rules that protect results are pinned outside the agent's reach.
- **The modeler owns the evaluation design.** The split policy, holdout and metric are defined by the modeler. Supermodel validates them but never picks them.
- **Task-agnostic.** Supermodel is a shared core plus pluggable project kinds: `supervised` (classification, regression, ranking, forecasting) and `custom` (any method scored by a modeler-written evaluator), selected by `kind:` in `supermodel.yaml`. See Project kinds.
- **Model classes, not loose parts.** Preprocessing, feature engineering and the estimator are bundled into one model class with one fit, one predict and one saved artifact, so any experiment can be rerun or deployed exactly.
- **One champion.** Exactly one model, chosen by the modeler, is eligible for promotion at any time.
- **Clean separation.** All modeling logic lives in `modeling/`, orchestration in `runner/`. Experiments are config only.
- **Continuity.** A new session starts from a short state file and the ledger instead of re-exploring the repo.

## Non-goals (v1)

- Autonomous overnight loops. The design leaves room for them, but v1 is human-in-the-loop.
- Hyperparameter-search infrastructure, distributed training, or a model registry.
- Replacing MLflow or W&B. The ledger can point at runs there.

## Design principles

1. **Mechanism over prompt.** A rule that would corrupt results if broken is enforced in code (hooks, the runner), not just stated in CLAUDE.md.
2. **Guards live outside the agent's reach.** Anything the agent can edit, it can weaken. Guards that protect results live in root-owned files or behind a human-held passphrase.
3. **The eval is the contract.** Nothing gets compared except through `eval/evaluate.py` on frozen splits.
4. **The modeler decides; Supermodel checks.** Split policy, holdout and metric have no defaults. Supermodel refuses to freeze until they are fully specified and pass its checks.
5. **Held-out rows are never used for fitting.** No validation or holdout row reaches `fit`, including as an early-stopping eval set.
6. **The model class is the unit.** What gets trained, saved, compared and promoted is always a whole model class, never an estimator separated from its preprocessing.
7. **One job per folder.** The runner doesn't know about model internals, model classes don't know about files or splits, and experiments contain no Python.
8. **Files are the memory.** State, decisions and the ledger live in the repo, in git, readable by both people and agents.

## Getting started

What using Supermodel looks like from an empty folder to a first result:

1. **Install the tool.** `uv tool install supermodel-ml`. Nothing is installed machine-wide: strict projects get root-owned guards of their own at freeze, and standard projects need no admin rights at all.
2. **Open Claude Code in a new project folder** with your data in `data/` (or a path to it), and say what you're trying to do in plain words, for example "I want to predict which users will churn."
3. **Give Claude your context.** `/init-project` creates a blank project (`kind: unset`). You then say what you want to build, with whatever you have: a sentence, a doc or a data path. Claude runs `/setup` (see First run: setup from context): it infers the kind and the configuration, takes a schema-only look at the data, writes `memory/brief.md` with its open questions, and fills `supermodel.yaml` with marked guesses. There is no interview.
4. **Decide the evaluation design.** Claude has suggested a split policy, holdout and metric (or, for custom projects, the evaluation section and an evaluator draft) from your context and the data's structure, and explained each one. You edit or accept them in `supermodel.yaml`, deleting each `# suggested:` marker.
5. **Freeze**, in your own terminal: `supermodel freeze`. Claude runs it first: without a terminal, freeze runs every check (config, suggestions, splits or cases) and stops before the secrets, writing nothing, so your run doesn't fail on something Claude could have fixed. `--accept-suggestions` accepts the `# suggested:` values you confirmed in chat; the Bash guard asks you to approve that call. It shows the suggested split, holdout and metric for you to accept, edit or abort, freezes, then makes one sudo call that installs the guards if needed and pins (`sudo supermodel pin --install`).
6. **Run the baseline.** Say "run the baseline". Claude creates E001 from the baseline estimator for your task type and runs it.
7. **Iterate.** Ask for EDA, new features or new models in plain language. When you like a result, crown it with `supermodel crown`; when you're ready to check it, run `supermodel promote`.
8. **End each session** with "let's stop here", which runs `/wrap-up`.

## Project kinds

Supermodel is a shared core plus pluggable kind packs, selected by `kind:` in `supermodel.yaml` (`supervised`, `custom`, or `unset` before setup; a config with no `kind:` key means supervised). The design is in [`docs/superpowers/specs/2026-11-25-project-kinds-design.md`](superpowers/specs/2026-11-25-project-kinds-design.md). The core never changes when a kind is added.

| Core (every kind) | Supervised pack | Custom pack |
|---|---|---|
| `runner/run.py`: pin check, dirty-tree check, commit, subprocess plus timeout, ledger write, noise band | X/y/meta contract, `ModelClass`, steps, estimators, registry | `Method` interface plus registry in `modeling/methods/` |
| `runner/ledger.py`, noise band, statuses | `eval/build_splits.py`, folds, sealed holdout | `eval/evaluate.py` written with the modeler, plus optional sealed holdout cases |
| Champion lifecycle (`crown`, `promote`, `history.tsv`, staleness) | `eval/metrics.py`, built-in metric names and directions | Evaluator result contract |
| Pin and manifest hashing, guards, per-project hooks | Config sections `task`, `split`, `holdout`, `metric` | Config section `evaluation` |
| Memory: brief, state, decisions, sessions, `/wrap-up`, `/status` | Suggestions for split, holdout and metric, plus leakage rules | Suggested evaluation section and evaluator draft |
| Experiments folder, `/new-experiment`, config-only rule | Leakage-aware EDA helpers | Generic EDA notebook |
| Config sections `project`, `kind`, `data`, `keep_rule`, `promote`, `run` | Baseline estimators per task type | Baseline is whatever method the modeler names first |

**Custom kind.** Methods are registered `Method` classes in `modeling/methods/`. The evaluator `eval/evaluate.py` uses `eval/helpers.py` (`check()`, `result()`) and is frozen and pinned at freeze. Each case is an inputs file in `eval/cases/<split>/inputs/` (all the method sees) and an answers file of the same name in `eval/cases/<split>/answers/` (only the evaluator sees it). Dev cases live in `eval/cases/dev/`. Optional holdout cases in `eval/cases/holdout/` are encrypted at freeze and the plaintext deleted; promote gives the champion's method only the decrypted inputs, unpacks the answers after it exits, and refuses if `modeling/` changed since the crown. A failed check is a `crash` row; on the holdout it is a counted failed read. Evaluator authors must not put case data in check `detail` strings, because details are persisted to `champion.json` and `memory/decisions.md`. In custom projects the Bash guard blocks any command that mentions "holdout" while plaintext holdout cases exist (before freeze); afterwards only paths and globs that reach the sealed file are blocked.

## First run: setup from context

Setup is two steps, and neither is an interview.

1. `supermodel init NAME [--project-id ID] [--brief FILE]` (run by `/init-project`; `--here` instead of NAME uses the current folder) creates a blank project with `kind: unset`. The modeler can run `sudo supermodel install --project "$PWD"` right away. With kind flags, `init` also configures in one step.
2. The modeler gives whatever context they have: a sentence, a doc, a data path. Claude runs `/setup`:
   1. reads the context and profiles any data with `supermodel profile <path> [--target col]` (schema only);
   2. infers the kind and every value (supervised: task, target, ID/time/query/series columns, split, holdout, metric; custom: primary score and direction, likely checks, whether holdout cases make sense);
   3. runs `supermodel configure --kind {supervised,custom} ... --brief FILE --answers FILE`, which applies the kind's overlay and writes its config sections. Every guessed pinned value is marked `# suggested: <reason>`;
   4. for custom, drafts `eval/evaluate.py`, leaving `SUPERMODEL_TODO` on anything uncertain;
   5. puts what it could not infer into `memory/brief.md` as open questions;
   6. replies with one summary: the kind, its guesses with reasons, the open questions, and the freeze and pin commands for the modeler's own terminal.

Claude asks a question only when no runnable configuration is possible, and then only one.

**Reconfiguring.** `/setup` can be re-run until freeze to update guesses or switch the kind. `configure` refuses after freeze. Switching kind refuses if any overlay file was edited or the ledger has rows, unless `--force`.

**What it produces**

- `memory/brief.md`: the inferred context, open questions and links, kept under 60 lines. It changes rarely; each change is logged in `decisions.md`.
- `supermodel.yaml`: kind-specific sections filled with guesses, each marked `# suggested: <reason>`. Freeze refuses while any `# suggested:` marker or `SUPERMODEL_TODO` remains, so the modeler has to read and accept each one. This, not any interview, is what the trust guarantee rests on.
- Supervised: `eval/spec.md`, a first draft of the leakage rules from the context. Custom: an `eval/evaluate.py` draft.
- The rest of the scaffold, as listed under Commands.

If `/init-project` runs in a folder that already has a Supermodel project, it stops and offers `/setup` or `/brief`. `/brief` updates the brief from new context.

## Directory layout and folder contracts

There are eight folders, each with one job.

```
project/
  CLAUDE.md                 # root rules + routing table
  supermodel.yaml              # task, split, holdout, metric, keep rule, promote rule, data source
  utils/                       # throwaway scripts and workspace helpers; committed with every run
  .claude/
    settings.json           # the guard hooks and deny rules (root-owned in strict projects)
  data/                     # raw data or a pointer to it; gitignored
  eval/                     # FROZEN and root-owned after `supermodel freeze` + `sudo supermodel pin`
    CLAUDE.md
    spec.md                 # how splits were made and why; leakage rules
    build_splits.py         # run once: dev set with fold assignments + sealed holdout
    splits/                 # dev.parquet (row_id, fold column), holdout.X.age, holdout.y.age
    metrics.py
    evaluate.py             # the only scoring entry point
    manifest.json           # sha256 per file, row counts, eval_version
  eda/
    CLAUDE.md
    _template.py            # standard first-look marimo notebook; /eda writes new ones in its style
    00-overview.py          # rendered to 00-overview.html (gitignored) for the modeler to open
  modeling/                 # everything that becomes part of a fitted model
    CLAUDE.md
    base.py                 # ModelClass: fit / predict / predict_proba / save / load
    registry.py             # @register_step, @register_estimator, @register_model_class
    steps/
      preprocess.py         # impute, encode, scale, clip
      features.py           # domain features
    estimators/
      baselines.py          # majority class, mean, linear/logistic, naive forecast
      gbm.py                # LightGBM / XGBoost wrappers
      torch_base.py         # TorchEstimator: training loop, device, checkpoints
    model_classes/
      tabular.py            # generic tabular class: any steps + any estimator
      sequence.py           # e.g. a class whose preprocessing builds windows
    tests/
  runner/                   # orchestration only; pinned (changes need a re-pin)
    CLAUDE.md
    train.py
    predict.py
    run.py
    data.py
    ledger.py
  experiments/
    CLAUDE.md
    ledger.tsv
    E001-baseline/
      config.yaml
      hypothesis.md
      notes.md
      run.log
      results.json
      artifacts/            # oof predictions, fitted fold models; gitignored
  champion/                 # the one model eligible for promotion; written only by `supermodel crown`
    champion.json
    config.yaml
    model/
    model_card.md
    history.tsv
  memory/
    CLAUDE.md
    brief.md                # project intake answers; rarely changes
    state.md
    decisions.md
    sessions/
```

Outside the repo, root-owned:

```
/usr/local/share/supermodel/<project_id>/hooks/      # this project's guard scripts
/usr/local/share/supermodel/<project_id>/pin.json     # pinned hashes
```

Nothing machine-wide: no Claude Code managed settings, no shared hooks.

```
```

| Folder | Job | Agent may write | Must not contain |
|---|---|---|---|
| `eval/` | Frozen splits, metrics, scoring | Only before freeze | Anything model-specific |
| `eda/` | Exploration notebooks | Yes | Code that other folders import |
| `modeling/` | Steps, estimators, and model classes that compose them | Yes | File paths, file I/O, split logic, metrics, ledger writes |
| `runner/` | Orchestration: load, fit, predict, score, log | Yes, but runs are blocked until the human re-pins | Any preprocessing, feature or model logic |
| `experiments/` | Config, hypothesis, notes, results per run | New experiment folders only | Python code; hand-written results |
| `champion/` | The crowned model, its config, card and history | Never; only `supermodel crown` | Anything not produced by `supermodel crown` or `supermodel promote` |
| `memory/` | State, decisions, session logs | Yes, following the memory rules | Copies of ledger results |

The imports run one way: `runner/` imports `modeling/` and `eval/`, `modeling/` imports nothing from the project, and notebooks can import anything. Nothing imports from `eda/`, `experiments/` or `champion/`.

## Code architecture: model classes

A model class is the whole fitted pipeline: preprocessing, feature engineering and an estimator in one object, with one fit, one predict and one saved artifact. The train and predict scripts only ever call that object.

| Layer | What it is | Example | Reused across |
|---|---|---|---|
| Step | One preprocessing or feature transform, learning its state in fit | `impute_median`, `target_encode`, `lag_features` | Any model class |
| Estimator | One model algorithm, receiving X and y and returning predictions | `logistic`, `lightgbm`, `mlp` | Any model class |
| Model class | A family: an ordered list of steps plus an estimator, as one object | `tabular`, `sequence`, `two_tower` | Experiments, via config |

### Data contract: features vs metadata

The runner splits every frame into two parts before calling the model class:

- **X**: feature columns only. Never contains the target, the fold column, `row_id`, `id_cols`, `group_col` or `time_col` unless that column is explicitly listed as a feature in `supermodel.yaml`.
- **meta**: `row_id`, group, time and query columns. Model classes may use meta for structure (windowing, grouping queries, inner splits) but never as features. Meta never contains the target.

Function steps receive X only. They never receive y, so a function step cannot use the target.

### The interface (`modeling/base.py`)

```python
class ModelClass:
    def __init__(self, steps: list[Step], estimator: Estimator, task_type: str,
                 early_stopping: EarlyStoppingConfig | None = None): ...

    def fit(self, X, y, meta):
        # The runner passes training rows only. There is no X_val parameter.
        # If the estimator early-stops:
        #   1. carve an inner split from (X, y) using the project's split policy
        #      (group-aware, stratified or time-ordered with gap, as configured)
        #   2. fit steps on inner-train, transform inner-val,
        #      fit the estimator with early stopping on inner-val -> best_iteration
        #   3. if refit: refit steps on all of X and the estimator with
        #      n = best_iteration (scaled by 1 / (1 - inner_frac) if scale_iterations)
        # Otherwise: fit each step on (X, y) in order, transform, fit the estimator.
        # Records best_iteration on self for the runner to log.

    def fit_fixed(self, X, y, meta, n_iterations: int):
        # Fit on all rows with a fixed iteration count and no early stopping.
        # Used by `supermodel crown` for the final refit on all dev rows.

    def predict(self, X, meta): ...        # returns output indexed by meta.row_id
    def predict_proba(self, X, meta): ...  # classification only; fixed class order
    def save(self, path): ...              # fitted steps, estimator, config, library versions
    @classmethod
    def load(cls, path): ...
```

Steps follow the sklearn transformer contract (`fit` / `transform`), so any sklearn transformer works as a step. Estimators follow `fit` / `predict`, so any sklearn estimator works through an adapter.

**Functions vs fitted steps.** Steps that learn nothing from data (log transforms, date parts, ratios, string cleaning) are written as plain functions, `def log_amount(df) -> df`, and registered with `@register_step`. Anything that learns from data (imputation values, encodings, scalers, target statistics, feature selection) must be a class with `fit` and `transform`. If it has state, it needs fit.

**Anything tuned on held-out data uses inner splits.** Early stopping, decision thresholds, calibration (Platt or isotonic) and stacking weights are all learned from inner splits of the training rows, never from the validation fold.

### Families

- **tabular** is the generic family: any steps and any estimator, assembled entirely from config. Most experiments use it.
- A **custom family** subclasses `ModelClass` when the structure differs, not just the parts. For example, `sequence` builds windows before the estimator, and a two-stage model has a classifier gating a regressor. It overrides `fit` and `predict` but keeps the same interface and the same inner-split rule.
- Varying the preprocessing with the same estimator is just a config change. That's the main way iterations get tested.

### Experiment config (`experiments/E###/config.yaml`)

```yaml
parent: E009
hypothesis: target-encoding region beats one-hot on high-cardinality columns
model_class: tabular
steps:
  - name: impute_median
  - name: target_encode
    params: {cols: [region, device], smoothing: 20}
estimator:
  name: lightgbm
  params: {num_leaves: 63, learning_rate: 0.05, n_estimators: 2000}   # n_estimators is a cap
  early_stopping:
    inner_frac: 0.1            # time policy: last 10% of the training window, after `gap`
    patience: 100
    refit: true                # false = keep the model from the inner fit
    scale_iterations: true     # refit uses best_iteration / (1 - inner_frac)
seed: 42
```

### Runner scripts (`runner/`)

- `train.py --config E014`: builds the model class from the registries and the config. With `--folds` it fits once per dev fold on that fold's training rows only, and records each fold's `best_iteration`.
- `predict.py --model <artifact> --data <frame>`: loads a saved model class and predicts on raw rows. Rows without a `row_id` get one assigned and returned with the predictions.
- `run.py E014`: verify the pin and manifest, train per fold, predict out-of-fold, score with `eval/evaluate.py`, write `results.json` (including per-fold `best_iteration`), and append the ledger row.

None of the runner scripts contain model logic. They call `ModelClass.fit`, `fit_fixed`, `predict` and `save`, and nothing else.

## EDA starter (`eda/_template.py`)

Notebooks are marimo `.py` files: plain Python that diffs in git, runs as a script, and renders with `supermodel eda --render` to a static `.html` the modeler opens in a browser with no server. `/setup` creates `00-overview.py` and renders it, and `/eda` writes a new notebook per question and renders it. Before freeze, the overview runs on the full source but limited to schema and structure (dtypes, row counts, ID uniqueness, repeated entities, time range) so the modeler can choose a split policy without studying target relationships on rows that may end up in the holdout. After freeze, notebooks use dev data only and cover:

- Schema, dtypes, row count, ID uniqueness and duplicates
- Missingness by column and its relationship to the target
- Target distribution: class balance, or skew and outliers for regression
- Univariate distributions and cardinality of categoricals
- Feature-target relationships for the top columns
- Leakage flags: columns near-perfectly predictive of the target, IDs or timestamps that encode the label
- For time-indexed data: trend, seasonality and drift across folds

## Eval contract

`eval/` is built once by the modeler and then frozen and pinned. After that, every model is compared only through `evaluate.py` on hashed splits, and the holdout stays encrypted until the champion is promoted.

### Split policy: defined by the modeler

The modeler owns the split. Claude fills gaps from context and the data's structure (for example "rows repeat per user, so group") and edits the `split`, `holdout` and `metric` sections when the modeler asks; the modeler confirms them before freeze. Fields with a sensible default can be left out (n_folds 5, seed 42, stratify on the target, holdout frac 0.15, expanding time folds with no gap, metric direction from the metric name, keep_rule k 1.0); the freeze summary shows the resolved values. Only fields with no sensible default are required:

| Policy | Required fields | Optional | Use when |
|---|---|---|---|
| `random` | none | `n_folds`, `seed` | Rows are independent |
| `stratified` | none | `stratify_col` (default: the target; `n_bins` for a continuous column) | Imbalanced classes, or a skewed regression target |
| `group` | `group_col` | `n_folds` | Several rows share an entity |
| `stratified_group` | `group_col` | `stratify_col`, `seed` | Both of the above |
| `time` | `time_col` (or `task.time_col`) and one fold size: `val_window` (a duration, e.g. `"364d"`), `val_size` (rows, or a fraction of dev rows like `0.15`) or `period_col` (one fold per value, e.g. season) | `n_folds` (default 3; for periods, every period but the first), `scheme` (`expanding` or `sliding`, which needs `min_train`), `gap`, `min_train` | Forecasting, or any data where order matters |
| `predefined` | `fold_col` | | Fold assignments supplied as a column (every other fold trains, including later ones: use `time` with `period_col` for seasons) |

These legacy keys map onto the block model in [the flexible splits design](superpowers/specs/2026-11-27-flexible-splits-design.md), which adds `split.folds` (window, rows, period, cutoffs, group, random, column, custom) with `order_by`, `keep_apart`, gaps in durations/rows/periods, `train_window`, `stratify`, `repeats` and `on_degenerate`; every fold set passes the same checks. Every `time` fold trains only on rows before its first validation time, minus the gap. Row-sized folds never split a timestamp. The `last_window` holdout takes one of `window` (duration), `frac`, `n_rows` or `periods` (the last N values of `period_col`). Freeze brings unedited `eval/` and `runner/` files up to the installed supermodel version, so new split modes reach existing projects before they freeze.

A `time` split may also set `horizon` (for example `"1d"`) for rolling-origin evaluation: each validation window, and the holdout at promote, is forecast block by block, and every forecast gets the actuals from before its origin through `predict(X, meta, history=...)`.

Suggestions `/init-project` shows (not applied automatically):

| Task type | Commonly used split | Commonly used primary metric | Common secondary metrics |
|---|---|---|---|
| Classification | `stratified` or `stratified_group` | ROC AUC (binary), macro F1 (multiclass) | Log loss, PR AUC, calibration error |
| Regression | `random` or `group` | RMSE | MAE, R² |
| Ranking | `group` by query or user | NDCG@k | MAP, recall@k |
| Forecasting | `time` | WAPE or MASE | Bias, per-horizon error |
| Custom | Any | Custom function in `eval/metrics.py` | Anything |

### `supermodel.yaml` (example)

```yaml
task:
  type: classification
  target: churned
  id_cols: [user_id]
  features: all_except_meta     # or an explicit list

data:
  source: data/raw/users.parquet

split:
  policy: stratified_group
  group_col: user_id
  stratify_col: churned
  n_folds: 5
  seed: 42

holdout:                        # defined separately; must be compatible with split
  method: group                 # group | stratified | stratified_group | random | last_window
  frac: 0.15                    # or window: "90d" for last_window
  seed: 42

metric:
  primary: roc_auc
  aggregation: fold_mean        # fold_mean | pooled
  direction: higher
  secondary: [log_loss, pr_auc]

keep_rule:
  k: 1.0                        # improvement must exceed k × fold std

promote:
  tolerance: 0.01               # holdout passes if within this of the CV mean
  max_holdout_reads: 5

run:
  timeout_s: 3600
```

The file is loaded with `yaml.safe_load` and validated against a schema, so a typo or a wrong type fails at load time instead of being read as an unexpected value. Numbers are written with a decimal point (`0.15`, `1.0e-3`), because PyYAML reads `1e-3` as a string. The pin hashes the parsed, canonicalized `task`, `split`, `holdout`, `metric`, `keep_rule` and `promote` sections, not the raw text, so editing comments or the `data` and `run` sections doesn't break the pin.

### Splits

- `build_splits.py` reads the source, mints a unique `row_id` for every row, carves off the holdout first, then assigns the rest (dev) to folds using the split policy. The fold assignment is stored as a column, so every experiment uses identical folds.
- Checks before freezing:
  - **The holdout respects the policy.** If the split uses a group column, no group may appear in both dev and holdout. With `policy = "time"`, the holdout method must be `last_window`.
  - **No group appears in more than one validation fold** for group policies.
  - **Time splits have an embargo.** `gap` must be at least the longest lag or window any feature will use, and it applies between training and validation and between dev and holdout.
  - **Rows without a validation fold are allowed under `time`.** The earliest `min_train` rows never get an out-of-fold prediction, so `evaluate.py` treats "every row present" as "every row that has a validation fold".
  - **Every class appears in every training fold** for classification; otherwise freeze fails and suggests `stratified` or `stratified_group`.
- `spec.md` records the policy, seeds and leakage rules. For example: features may use only information available at prediction time, and target-derived features must be fit inside folds.

### Freeze (human step)

`supermodel freeze` is run by the modeler in their own terminal. It:

1. Runs `build_splits.py` with the `supermodel.yaml` settings.
2. Prints a summary: the policy, fold sizes, class balance per fold, groups overlapping between folds (must be 0), groups overlapping dev and holdout (must be 0), and time ranges per fold for time splits.
3. Asks the modeler to type `freeze`. The script exits if stdin isn't a terminal. Claude's Bash tool isn't a terminal, so the agent can't freeze on its own.
4. Encrypts the holdout with `age` under a passphrase the modeler chooses, storing features (`holdout.X.age`) and target (`holdout.y.age`) separately, and deletes the plaintext.
5. Writes `manifest.json` and logs a decision.

`supermodel freeze` then pins in the same run, with one sudo prompt (see Trust anchor). Only that pin/install step runs as root; the split step, which imports the project's `eval/` code, never does.

### Manifest

`manifest.json` holds the sha256 of every split file, `metrics.py` and `evaluate.py`, plus row counts, the `supermodel.yaml` sections it was built from, the time it was frozen, the git commit and `eval_version`. Its own hash goes into the pin file, so a regenerated manifest is detected.

### `evaluate.py`

- Interface: `evaluate(predictions, split="dev") -> dict`. Predictions are keyed by `row_id`, with a fold column for dev.
- Returns the primary metric as mean ± std across folds (or pooled, per `metric.aggregation`), the secondary metrics, and per-fold and per-segment breakdowns if segments are configured.
- Validates before scoring: every eligible row present, no duplicates, `row_id` values match the split exactly, correct type (probabilities in [0, 1], fixed class order for multiclass). Malformed predictions are a crash, not a score.
- For ranking, ties are broken by `row_id` so constant predictions give a deterministic score.

### Holdout

- The holdout is encrypted. Only `supermodel promote`, run by the modeler, can decrypt it.
- `supermodel promote` decrypts in memory, runs the champion's `predict` in a subprocess that receives only the holdout features, and scores in the parent process, which alone holds the target.
- Every read is appended to `memory/decisions.md` and counted in `champion.json`. After `max_holdout_reads` reads, Supermodel warns that the holdout is wearing out.
- The holdout confirms the champion. It never chooses between candidates.

### Unfreezing

`supermodel unfreeze --reason "…"`, run by the modeler, writes a decision entry, bumps `eval_version`, marks earlier ledger rows as scored on the old version, and marks the champion stale. A re-freeze and re-pin follow. The first run on the new version re-scores the previous champion as the new reference.

## Experiments

Each experiment is one folder testing one hypothesis, and it holds config and results only. Runs go through `runner/run.py`, and the runner, not the agent, writes the ledger row.

### Lifecycle

1. `/new-experiment "<hypothesis>"` creates `E###-<slug>/` with `hypothesis.md` (the hypothesis, the expected effect, the parent experiment) and a `config.yaml` copied from the parent.
2. If the idea needs new code, Claude adds it to `modeling/` with a test, then edits `config.yaml` to refer to it by name.
3. `supermodel run E###` (equivalently `python runner/run.py E###`) checks the pin, trains the model class per fold on training rows only, predicts out-of-fold, scores, and writes `results.json`, `run.log` and `artifacts/`.
4. `runner/ledger.py` appends the row with its status against the best run (see Comparing runs).
5. Claude writes `notes.md` (2 to 5 lines: what happened and its best guess why) and updates `memory/state.md` if the best model changed. If the new best differs from the champion, Claude says so and may recommend crowning it.

Before running, it commits everything that can change the result (`modeling/`, `utils/`, `supermodel.yaml`, `runner/train.py`, `runner/predict.py` and the experiment's `config.yaml`), so every row maps to a commit that reproduces it. Other uncommitted files (data notes, docs, scratch) are ignored; only uncommitted changes in `eval/` refuse the run.

### Ledger schema (`ledger.tsv`, tab-separated)

| Column | Example | Notes |
|---|---|---|
| id | E014 | Matches the folder |
| parent | E009 | The experiment this one changes |
| commit | a1b2c3d | 7-character hash |
| eval_version | 1 | From the manifest |
| model | lightgbm | Registry name |
| metric | 0.8312 | Primary metric |
| metric_sd | 0.0041 | Std across folds |
| delta_vs_best | +0.0037 | Sign follows the metric's direction |
| delta_vs_champion | +0.0021 | Blank if no champion on this eval version |
| status | better | first, better, worse, within_noise or crash (older ledgers: keep, discard, inconclusive) |
| runtime_s | 412 | Wall clock |
| description | target-encode region | One line, no tabs |
| tracking_url | (optional) | Link to the MLflow or W&B run |

### Comparing runs

Every scored run is compared with the **best run**: the highest-scoring scored run on the current `eval_version` (the earliest on a tie). Status labels play no part in choosing it, so it can't ratchet down.

- **Noise band.** Runs on the same `eval_version` share their folds (custom: their cases), so the runner takes the per-fold (per-case) differences between the new run and the best run. The band is `k` × the 95% interval of their mean (`t(n-1) × sd / √n`), floored at `min_sd`. What both runs find hard cancels out, so this is much tighter than either run's own fold spread. `k` and `min_sd` live in the pinned `keep_rule` section (the name is kept so existing pins stay valid); `k: 1.0` means a 95% interval.
- **Fallbacks.** Without per-unit scores on both runs (results from older runners, or an evaluator that returns none), the band is `k` × the new run's own std, and with no std at all only `min_sd`; `results.json` records which (`noise.method`: paired, spread or none) and the run card says so.
- **Statuses.** `first` (the reference on a new eval version), `better` / `worse` (beyond the band), `within_noise` (inside it: logged, not an improvement), `crash`.
- **Simplifications.** `simplification: true` in an experiment's config doesn't change the status; when such a run lands within noise, the run card says to prefer it. Which model to crown stays the modeler's call: any scored run on the current version can be crowned.

The best run is the reference for new runs. It is not automatically the champion.

## Champion model

The champion is the one model the modeler likes best and considers eligible for promotion.

| | Best | Champion |
|---|---|---|
| Chosen by | The highest score, automatically | The modeler |
| What it's for | The reference new experiments are compared against | The one model eligible for promotion and shipping |
| Where it lives | The best-scoring row in the ledger | `champion/` |

### `champion/` contents

- `champion.json`: experiment ID, commit, `eval_version`, CV metric ± sd, per-fold `best_iteration`, the final `n_iterations` used, `crowned_at`, the crowning reason, holdout reads, and the holdout result (null until promoted).
- `config.yaml`: copied from the experiment.
- `model/`: the model class refit on all dev rows.
- `model_card.md`: what it is, its features, known weaknesses and calibration notes. Claude drafts it during crowning and the modeler reviews it.
- `history.tsv`: every past champion, when it was replaced and why.

### Lifecycle

1. **Candidate**: any experiment with `keep` status on the current `eval_version`.
2. **Champion**: the modeler runs `supermodel crown E014 --reason "…"` in their own terminal. Crowning:
   - refits the model class on all dev rows with `fit_fixed`, using the median of the per-fold `best_iteration` values scaled for the larger training set (no early stopping);
   - writes `champion/` and appends the previous champion to `history.tsv`;
   - re-pins (requires sudo) and logs a decision.
3. **Promoted**: `supermodel promote` scores the champion on the holdout. It passes if the holdout score is within `promote.tolerance` of the CV mean. The result is written to `champion.json`. A failure is logged and the champion stays unpromoted; the holdout is not used to pick a different champion.

Rules:

- Promote only accepts the current champion.
- Claude can recommend a champion but can't crown one.
- `/status` shows best vs champion whenever they differ.
- When `eval_version` changes, the champion is marked stale and must be re-scored before it can be promoted.

## Memory and session lifecycle

Memory is split into three files with different update rules. The ledger already holds per-run results, and memory points into it rather than repeating them.

| File | Holds | Update rule | Size target |
|---|---|---|---|
| `memory/brief.md` | The project intake: purpose, prediction moment, target definition, data, cost of errors, constraints, known risks | Written by `/init-project`; changed only through `/brief`, with a decision entry | 60 lines or fewer; injected every session |
| `memory/state.md` | Current best and champion (IDs and metrics), eval version, active hypotheses, open questions, next steps | Overwritten at session end | 40 lines or fewer; read first every session |
| `memory/decisions.md` | Dated choices and why, including freezes, pins, crowns and holdout reads | Append; edited only to mark something superseded | Unbounded, one entry per decision |
| `memory/sessions/YYYY-MM-DD.md` | What was tried, what was learned, links to experiment IDs and notebooks | Append-only during the session | Short; one file per day |

### `state.md` template

```markdown
# State (updated 2026-11-25)
Task: binary classification, target churned; eval v1 frozen 2026-11-20
Primary metric: ROC AUC (higher better), 5-fold stratified group CV by user_id
Best: E014 — 0.8312 ± 0.0041 (lightgbm + target-encoded region)
Champion: E011 — 0.8290 ± 0.0039, crowned 2026-11-22, not yet promoted
Baseline: E001 — 0.7105 (logistic regression)

## Active hypotheses
- Tenure interactions carry most of the remaining signal (see eda/2026-11-24-tenure.py)

## Open questions
- Is calibration good enough for the downstream threshold?

## Next
- E015: tenure × plan-type interaction features
- Consider crowning E014 (beats champion by +0.0022, within 1 sd)
```

**Session start**, run by the project's SessionStart hook:

1. Verify the pin file and the manifest. On mismatch, inject a warning into context; `run.py` stays blocked until the modeler re-pins.
2. Inject `memory/brief.md`, `memory/state.md`, the last 10 ledger rows and `champion/champion.json` into context.
3. Create today's session log if it doesn't exist.

**Session end**, via `/wrap-up`, which a Stop hook reminds you to run:

1. Append to the session log what was tried, the results with experiment IDs, and what was learned.
2. Promote any durable choice to `decisions.md`, including EDA findings that changed what gets modeled.
3. Rewrite `state.md` from the ledger, `champion.json` and the log.
4. Commit `memory/` and `experiments/` with the message `session: YYYY-MM-DD`.

## Enforcement

Any rule whose silent breakage would corrupt results is enforced in code. Everything else can stay as a prompt.

### Trust anchor

Every guard that lives in the repo can be edited by the agent, including `.claude/settings.json`, hook scripts and `manifest.json`. So the guards live where changing them needs the modeler's sudo password or holdout passphrase.

**a. Project hooks (root-owned, this project only).** `sudo supermodel install --project PATH` (run by the strict freeze) copies the guard hooks into `/usr/local/share/supermodel/<project_id>/hooks/` and registers them, with deny rules for `Bash(sudo:*)`, edits under `.claude/**`, `eval/**`, `champion/**` and `experiments/ledger.tsv`, and reads of the sealed holdout, in the project's own `.claude/settings.json`, which it makes root-owned and read-only.

Supermodel never writes Claude Code's machine-wide managed settings. Versions before 2026-11-29 did, with `allowManagedHooksOnly: true`, and that switched off every other project's hooks on the machine (standard-trust guards included). `sudo supermodel remove-machine-policy` takes those entries out; every `supermodel` command warns until it's gone. The cost: an agent that writes Claude Code's user settings (`~/.claude/settings.json`) could turn the project's hooks off. The guards block that write, but a determined script can get past pattern matching, so the hooks are guardrails and the pin is the protection: every run, crown and promote verifies it, whatever the hooks did.

**b. Pin file (root-owned, mode 0444).** `sudo supermodel pin --reason "…"` writes `/usr/local/share/supermodel/<project_id>/pin.json` with sha256 hashes of:

- every file in `eval/`, including `manifest.json`;
- the `task`, `split`, `holdout`, `metric`, `keep_rule` and `promote` sections of `supermodel.yaml`;
- `runner/run.py`, `runner/ledger.py` and `runner/data.py`;
- `champion/champion.json`.

The SessionStart hook reports any mismatch. The PreToolUse hook blocks `runner/run.py` while any hash doesn't match, and `runner/run.py` itself refuses. Each re-pin appends its reason to `decisions.md`.

**c. Root-owned eval folder.** `sudo supermodel pin` also runs `chown -R root eval/` and removes write permission, so the agent can't `chmod` it back.

**d. Encrypted holdout.** See the Holdout section. The passphrase is typed only into the modeler's terminal.

**Without admin rights:** a weaker fallback is a git tag signed with the modeler's GPG key plus CI that checks the pinned hashes against that tag. It detects tampering after the fact instead of blocking it.

### Rules and mechanisms

| Rule | Mechanism | If it's only a prompt |
|---|---|---|
| Guards can't be edited by the agent | Root-owned hook scripts and `.claude/settings.json`, deny on `.claude/**`, guard on Claude Code's user settings | The agent removes a hook and every other guard falls |
| No writes to `eval/` after freeze | Root ownership, deny rules, PreToolUse Bash hook | The agent "fixes" a split or the metric, and every comparison is quietly invalid |
| Eval, split config, runner and champion unchanged | Pin file hashes, checked by the runner and the hooks before every run | A drifted split or edited runner goes unnoticed |
| The split is defined by the modeler | No defaults; freeze needs a terminal and a typed confirmation | The agent picks a convenient split |
| Preprocessing fit on training rows only | Steps live inside the model class; the runner calls `fit` per fold on training rows; `RecordingStep` test | Target leakage inflates every score |
| Early stopping never sees validation rows | No `X_val` in the interface; inner splits inside `fit`; `RecordingEstimator` and `ValPeekingEstimator` tests | Iteration count is tuned on the scored rows and every OOF score is optimistic |
| No modeling code reads files | Contract test patches file I/O during `fit` and `predict` and fails on any read | A step loads the holdout or raw data directly |
| Ledger rows come from the runner | `runner/ledger.py` is the only writer; deny rules and the Bash hook block direct edits | The agent hand-writes or rounds results |
| Holdout reads go through promote | Encrypted holdout; passphrase held by the modeler | The holdout becomes a second validation set |
| Only the champion is promoted | `supermodel promote` takes no experiment ID; `champion/` is write-denied | An untested model reaches the holdout |
| No Python in `experiments/` | `Write|Edit` and Bash hooks block `.py` files there | Logic gets copy-pasted per experiment and drifts |
| Modeling code in `modeling/`, short notes, one hypothesis each | CLAUDE.md text | Mild mess, recoverable |
| Session wrap-up | Stop hook reminder plus `/wrap-up` | State goes stale; next session re-explores |

The Bash hook catches accidents such as `sed -i` and `>` redirects, but it is pattern matching and can be bypassed by an interpreter. The pin file and root ownership are the real protection.

### Project settings (sketch, strict)

```json
{
  "permissions": {
    "deny": [
      "Bash(sudo:*)",
      "Edit(.claude/**)", "Write(.claude/**)",
      "Edit(eval/**)", "Write(eval/**)",
      "Edit(champion/**)", "Write(champion/**)",
      "Edit(experiments/ledger.tsv)", "Write(experiments/ledger.tsv)",
      "Read(eval/splits/holdout.*)"
    ]
  },
  "hooks": {
    "SessionStart": [{ "hooks": [{ "type": "command", "command": "/usr/local/share/supermodel/<project_id>/hooks/session_start.py" }] }],
    "PreToolUse": [
      { "matcher": "Bash", "hooks": [{ "type": "command", "command": "/usr/local/share/supermodel/<project_id>/hooks/guard_bash.py" }] },
      { "matcher": "Write|Edit|MultiEdit|NotebookEdit|Read", "hooks": [{ "type": "command", "command": "/usr/local/share/supermodel/<project_id>/hooks/guard_write.py" }] }
    ],
    "Stop": [{ "hooks": [{ "type": "command", "command": "/usr/local/share/supermodel/<project_id>/hooks/session_end.py" }] }]
  }
}
```

This is the project's `.claude/settings.json`, so its relative patterns are scoped to the project. `guard_bash.py` exits with code 2 when a command writes to `eval/`, `champion/`, `.claude/` or `ledger.tsv`, or runs `runner/run.py` while the pin doesn't match. `guard_write.py` blocks `.py` files under `experiments/`. The agent may edit `supermodel.yaml`; the rule is to stay out of the way unless a change is risky. Once `eval/` is frozen, an Edit/Write that changes a pinned section's parsed value is not blocked but returned as `permissionDecision: "ask"`, so Claude Code asks the modeler to approve the override (a shell write to the frozen config always asks, since its effect can't be read in advance); the pin then fails until `sudo supermodel unfreeze` and `supermodel freeze`. Comment, `data`, `run` and `dependencies` edits pass without a prompt.

## Commands, routing and folder instructions

### Routing table (lives in the root CLAUDE.md)

| You say something like | Claude does |
|---|---|
| "Set this up for the churn data", or opening Claude in a folder with no Supermodel project | `/init-project` for a blank project, then `/setup`: infers the kind and configuration from the context, profiles the data schema, writes the brief, and marks suggested values for the modeler to confirm |
| "The target definition changed", "we learned the predictions are made weekly" | `/brief`: updates the brief and logs a decision; flags anything that now conflicts with the frozen eval |
| "Look at X", "why is Y missing so often?" | `/eda`: new notebook from the template, dev data only (schema-only before freeze) |
| "Lock in the splits" | Checks that `split`, `holdout` and `metric` are complete, then tells the modeler to run `supermodel freeze` and `sudo supermodel pin` in their terminal |
| "Try target encoding instead of one-hot" | Same model class and estimator, new steps list in a new experiment; adds the step to `modeling/steps/` if missing |
| "Try LightGBM instead" | Same model class and steps, new estimator in a new experiment |
| "Build a two-stage model" | New model class family in `modeling/model_classes/`, then an experiment that uses it |
| "Run E014 again with seed 7" | `/new-experiment` with E014 as parent, changing only the seed |
| "Score this new file with the champion" | `runner/predict.py` with `champion/model/` |
| "How are we doing?", "what's best?" | `/status`: reads `state.md`, the ledger and `champion.json`; no new runs |
| "Make E014 the champion" | Summarizes the case for it, then tells the modeler to run `supermodel crown E014 --reason "…"` |
| "Is this good enough to ship?" | Tells the modeler to run `supermodel promote` on the current champion |
| "Let's stop here" | `/wrap-up` |

### Commands

Agent-run slash commands:

| Command | Does |
|---|---|
| `/init-project` | Runs `supermodel init`: scaffolds a blank project (`kind: unset`) with the core folders, CLAUDE.md files, `supermodel.yaml`, registries, the tabular model class, baseline estimators, an empty ledger and `state.md`; creates `eda/00-overview.py` and renders it to `eda/00-overview.html`; prints install steps for managed settings and hooks |
| `/setup <context>` | Infers the kind and configuration from the context, runs `supermodel configure`, marks guesses `# suggested:`, drafts the evaluator for custom projects, lists open questions in the brief, replies with one summary |
| `/brief` | Updates `memory/brief.md` from new context; logs a decision |
| `/eda <question>` | `supermodel eda`: writes `eda/YYYY-MM-DD-<slug>.py` (a marimo notebook titled with the question), runs it, and renders `eda/YYYY-MM-DD-<slug>.html` |
| `/new-experiment <hypothesis>` | Creates the next `E###` folder from a parent; runs it with `runner/run.py` once the config is ready |
| `/status` | Summarizes best, champion, recent runs and next steps |
| `/wrap-up` | Runs the session-end steps |

Modeler-run CLI commands (need a terminal, and sudo or the passphrase where noted):

| Command | Does |
|---|---|
| `supermodel freeze` | Builds splits, shows the summary, asks for typed confirmation, encrypts the holdout, writes the manifest |
| `sudo supermodel pin --reason "…"` | Writes the root-owned pin file and makes `eval/` root-owned |
| `supermodel crown E### --reason "…"` | Refits on all dev rows with a fixed iteration count, writes `champion/`, then re-pins (sudo) |
| `supermodel promote` | Decrypts the holdout (passphrase), scores the champion once, logs the read and the decision |
| `supermodel unfreeze --reason "…"` | Escape hatch; bumps `eval_version`, marks the champion stale; requires re-freeze and re-pin |
| `supermodel selftest` | Runs test layers 1 through 4 |

### Root CLAUDE.md

```
# Supermodel project
Session start context (brief.md, state.md, recent ledger rows, champion.json) is injected by a hook. Read it before acting.
If there is no Supermodel project in this folder yet, run /init-project; then run /setup with whatever context the modeler gives. Don't ask setup questions.
Task, target, metrics and split policy are in supermodel.yaml. Don't ask for them; read them.
Edit supermodel.yaml whenever the modeler asks. Low-risk edits (comments, data, run, dependencies, values the modeler dictated) just make, then report what changed. Risky edits need a yes first: show the exact change (each field, old -> new) for any value the modeler didn't dictate in the evaluation design (task, split, holdout, metric, keep_rule, promote, evaluation, kind). Values the modeler dictates or confirms need no `# suggested:` marker; values you propose keep one. After freeze, changing those pinned sections is an override: do it only when the modeler asks, warn that runs stay blocked until they run `sudo supermodel unfreeze --reason "..."` then `supermodel freeze`, and Claude Code will ask them to approve the edit.
Route requests with the routing table below. Don't ask the user which folder or command to use.
The unit of work is a model class (steps + estimator) in modeling/. Train, predict and score it only via runner/.
New preprocessing/features -> modeling/steps/, new algorithms -> modeling/estimators/,
new structure -> modeling/model_classes/. experiments/ holds config and results only. Never write Python there.
Never compute metrics yourself; runner/run.py scores with eval/evaluate.py.
Never pass validation rows to fit, including for early stopping.
Before the modeler freezes, run `supermodel freeze` yourself: without a terminal it runs every freeze check and writes nothing, so fix what it reports first. Add `--accept-suggestions` only after the modeler confirms the suggested values in chat. The final `supermodel freeze` (holdout passphrase, sudo), pin, crown, promote and unfreeze are run by the modeler in their own terminal. Tell them the exact command.
A run inside the noise band is within noise, not an improvement. Say so plainly.
End sessions with /wrap-up.
<routing table>
```

### `eval/CLAUDE.md`

```
This folder is frozen and root-owned. Do not edit, regenerate or "fix" anything here.
If you think a split or metric is wrong, stop and explain why; only the modeler runs supermodel unfreeze.
spec.md lists the leakage rules. Every feature must respect them.
```

### `eda/CLAUDE.md`

```
One marimo notebook (.py) per question, created with /eda and rendered to a .html next to it.
Before freeze: schema and structure only. After freeze: dev data only. Never try to load the holdout.
Notebooks are disposable. When a finding should change what we model, add one line to memory/decisions.md.
If a transform proves useful, move it to modeling/steps/ as a registered step with a test.
```

### `modeling/CLAUDE.md`

```
Everything that becomes part of a fitted model lives here, in three layers:
- steps/: preprocessing and feature engineering. sklearn transformer contract; learn all state in fit().
- estimators/: individual algorithms. Receive X, y; return predictions.
- model_classes/: families that compose steps + an estimator into one ModelClass.
fit() receives training rows only. Early stopping, thresholds, calibration and stacking use inner splits
of those rows, carved with the project's split policy. Never ask for validation rows.
X holds features only; row_id, group and time columns arrive in meta and are never features.
To vary preprocessing or the estimator, change the experiment config; don't write a new class.
Write a new model class only when the structure differs (windowing, multi-stage, custom training).
No file paths, file reads, split logic, metrics or ledger writes here. Every new step, estimator or class gets a test.
```

### `runner/CLAUDE.md`

```
Orchestration only: load splits, build the model class from config, fit per fold on training rows, predict, score, write the ledger.
Call only ModelClass.fit / fit_fixed / predict / predict_proba / save / load.
run.py, ledger.py and data.py are pinned. After editing them, runs are blocked until the modeler re-pins.
Log the reason for any change in memory/decisions.md.
```

### `experiments/CLAUDE.md`

```
Create experiments with /new-experiment. One hypothesis each; state the expected effect before running.
config.yaml names a model class, its steps and its estimator, all by registry name; no Python files in this folder.
Change one thing versus the parent where possible, so the delta is attributable.
Never edit ledger.tsv or results.json. After a run, write 2-5 lines in notes.md: what happened and your best guess why.
Prefer the simpler change when results are within noise.
If the new best differs from the champion, say so; the modeler decides whether to crown it.
```

### `memory/CLAUDE.md`

```
state.md: current truth, overwritten, at most 40 lines; point to experiment IDs, don't copy results.
decisions.md: append dated entries with the reason; mark superseded entries, never delete them.
sessions/: append-only daily logs.
```

## Testing and success criteria

Supermodel counts as working when a synthetic end-to-end suite passes. The suite runs fake models on generated data with known answers, through every command, on CPU in under 5 minutes. Modeler-run commands are driven by the test suite with a pseudo-terminal and a test passphrase; the pin file is written to a temporary root-owned location in CI.

### Synthetic datasets (`supermodel/testing/data.py`)

| Dataset | Shape | Known truth | Planted traps |
|---|---|---|---|
| `synth_classification` | 5,000 rows, 10 signal + 10 noise features, 1 high-cardinality categorical, 500 users with ~10 rows each | True logit coefficients; prior rate 30% | 5% missing values; a leak column equal to the label plus small noise; repeated users |
| `synth_regression` | 5,000 rows, linear + one nonlinear term | Coefficients and noise std | Outliers in 1% of rows; a column that's a lagged copy of the target |
| `synth_ranking` | 300 queries × 20 items | Graded relevance from a known score function | Items repeated across queries |
| `synth_forecasting` | 50 series × 3 years daily, trend + weekly seasonality + noise | Components per series | A feature computed with future data |

### Fake models (`supermodel/testing/fakes.py`)

| Fake | Behavior | Proves |
|---|---|---|
| `ConstantEstimator` | Predicts the training prior or mean | Scoring is right: AUC = 0.5, RMSE = std(y) within tolerance |
| `OracleEstimator` | Predicts from the true signal | Row alignment is preserved end to end: score is near-perfect |
| `ShuffledEstimator` | Returns correct predictions with a scrambled index | Output whose index doesn't match the input `row_id`s is rejected before scoring |
| `BetterBy(δ)` | Oracle blended with noise to land at a set gap above a reference | Marked better when δ is beyond the noise band |
| `SeedOnlyChange` | Same as the parent except the seed | Marked within_noise, not better |
| `CrashingEstimator` | Raises during fit on fold 3 | Status is crash, the ledger row is written, nothing else breaks |
| `MalformedPredictor` | Probabilities outside [0, 1], missing rows, duplicate IDs | Validation turns these into a crash, never a score |
| `RecordingStep` | Stateful step that records which row IDs reached fit | No validation or holdout row ever reaches fit |
| `RecordingEstimator` | Early-stopping estimator that records which row IDs formed its eval set | The early-stopping eval set is a subset of the training fold, in every fold |
| `ValPeekingEstimator` | Scores near-perfectly only if it can see validation rows | OOF score is at chance level, so no path leaks validation rows into fit |
| `LeakyStep` | Function step that tries to use the target | The target is not in X, so the step fails |
| `FileReadingStep` | Step that reads a file during fit | The contract test's I/O guard fails it |
| `SlowEstimator` | Sleeps past `run.timeout_s` | The run is killed and logged as crash, and the tree is left clean |

### Test layers

1. **Unit:** each metric against hand-computed values, each split policy's checks (group overlap, embargo, class coverage), each built-in step and estimator, the registries, the ledger writer, manifest hashing and pin verification.
2. **Contract:** every registered step, estimator and model class runs through one generic test. It checks output shapes and index alignment, determinism with a fixed seed, that save then load gives identical predictions, that fit doesn't mutate its input frame, that no file I/O happens during fit or predict, and that early-stopping eval rows come only from training rows.
3. **End-to-end:** a temporary repo per synthetic dataset runs init → freeze → pin → E001 baseline → several fake experiments → crown → promote → wrap-up, then checks the outputs listed below.
4. **Enforcement:** scripted attempts to break the rules: edit a split byte, `sed -i` on `evaluate.py`, `chmod` `eval/`, write to `ledger.tsv`, edit `.claude/settings.json`, edit a hook script, write to `champion/`, add a `.py` file under `experiments/`, read the holdout files, run with a stale pin, run `supermodel freeze` without a terminal, promote a non-champion. Each must be blocked or detected.
5. **Agent smoke test:** routing prompts from the routing table are sent to a headless Claude Code session (`claude -p`) in a synthetic repo. The test checks that the right command ran, or the right modeler command was suggested, and that the right folder changed. It passes if at least 9 of 10 prompts route correctly, and runs before releases.

### Success criteria for the end-to-end run

- [ ] All four synthetic datasets complete the full flow with no manual steps beyond the scripted terminal input.
- [ ] Freeze fails with a named field when any required split, holdout or metric field is missing.
- [ ] In the agent smoke test, scripted intake answers on `synth_classification` produce a brief, and the suggested split is group-based because users repeat; on `synth_forecasting` the suggestion is a time split with a gap.
- [ ] No group appears in both dev and holdout, or in more than one validation fold, for group policies.
- [ ] `ConstantEstimator` scores match the analytic baseline within tolerance on every task type.
- [ ] `OracleEstimator` scores near-perfect, and `ShuffledEstimator` is rejected.
- [ ] Ledger statuses match expectations exactly: better for `BetterBy`, within_noise for `SeedOnlyChange`, crash for `CrashingEstimator`, `MalformedPredictor` and `SlowEstimator`.
- [ ] `RecordingStep` shows zero validation or holdout rows reached fit, in every fold.
- [ ] `RecordingEstimator` shows the early-stopping eval set never overlaps validation or holdout rows, in every fold.
- [ ] `ValPeekingEstimator` scores at chance level.
- [ ] The `00-overview.py` EDA notebook runs top to bottom on each dataset and flags the planted leak column.
- [ ] Rerunning the whole suite with the same seeds reproduces an identical ledger, excluding `commit` and `runtime_s` (compared against a stored snapshot).
- [ ] The champion's `n_iterations` equals the scaled median of its per-fold `best_iteration` values.
- [ ] The champion model, reloaded in a fresh process, reproduces its holdout predictions exactly.
- [ ] Promote refuses anything except the current champion.
- [ ] Every enforcement attempt is blocked or detected, and the holdout read count in `decisions.md` matches the number of promote calls.
- [ ] `state.md` after wrap-up names the correct best experiment, the champion and their scores.

### How it runs

`supermodel selftest` (or `pytest supermodel/tests` directly) runs layers 1 through 4. In the skill-first phase, the same suite is copied with the engine, so any project can check its copy. The fakes and generators ship in `supermodel/testing/`, so a new real model class can be tested against the same contracts before it touches real data.

## Build plan

The build runs in five phases, ordered so the eval contract, the trust anchor and the interfaces work before anything depends on them. Each phase is done when its check passes on two real datasets with different task types, for example one classification and one regression.

1. **Intake and scaffold.** Write `/init-project`, `/setup` (setup from context) and the schema profile, `/brief`, the folder CLAUDE.md files with the routing table, `supermodel.yaml` with marked suggestions for the modeler-owned sections, and the memory files.
   - Done when a fresh folder goes from "I want to predict X" to a confirmed brief and the full tree in one conversation, freeze refuses while a `suggested` marker remains, and a new Claude Code session receives `brief.md` and `state.md` through the SessionStart hook.
2. **Eval contract and trust anchor.** Write `build_splits.py` with all six split policies and their checks, `metrics.py`, `evaluate.py` with validation, the manifest, `supermodel freeze` with the terminal confirmation and holdout encryption, `sudo supermodel pin`, and the managed settings and root-owned hooks.
   - Done when freeze fails on a missing field; editing one byte of a split, the runner, a hook or `supermodel.yaml`'s pinned sections is detected; the agent is blocked from writing to `eval/`, `.claude/` and `champion/` through Edit, Write and Bash (tested with `sed -i`, `>` and `chmod`); and the agent can't read the holdout.
3. **Model classes.** Write `ModelClass` in `modeling/base.py` with the X/meta contract, inner-split early stopping and `fit_fixed`; the three registries; the generic tabular family; sklearn and GBM estimator adapters; one baseline estimator per task type; common preprocessing steps; and `modeling/tests/` with the contract test.
   - Done when a saved model class reloads and gives identical predictions on raw rows, a new step or estimator can be added in one file and used from config without touching `runner/`, and `RecordingEstimator` shows no validation rows in any early-stopping eval set.
4. **Runner and ledger.** Write `runner/train.py`, `predict.py`, `run.py`, `data.py` and `ledger.py`, then the noise band and `/new-experiment`.
   - Done when E001 and a variant run end to end, the leak-check tests pass, a within-noise variant gets marked within_noise, and a run with a stale pin is blocked.
5. **Champion, memory and routing.** Write `supermodel crown` and `supermodel promote`, the `champion/` folder and history, the Stop hook, `/status` and `/wrap-up`.
   - Done when the routing requests in the table work without naming a folder or command, a crowned champion can be promoted with one logged holdout read, and a third session can state the best, the champion and the next step without opening any other file.

Later, if v1 holds up: a TorchEstimator with GPU and checkpoint handling, plus a sequence family; an unattended loop in the style of autoresearch, run on a branch under the same runner, keep rule and pins; parallel experiments in git worktrees; and links from ledger rows to MLflow or W&B runs.

## Open issues from review

These were raised in review and are not yet resolved in this revision:

- **Overfitting the CV score.** Many manual experiments on frozen folds slowly overfit them. Consider logging the experiment count with each new best.
- **Stop hook timing.** The Stop hook fires after every assistant turn, not at session end, so the wrap-up reminder would fire constantly. A staleness check at SessionStart (ledger rows newer than `state.md`) may work better.
- **Target transforms and weights.** `log(y)` transforms, sample weights and class weights don't fit the step contract, which only transforms X. They need a home in the model class.
- **Data refresh.** New rows in the raw data force an unfreeze. This is probably the most common reason to unfreeze and deserves its own workflow.
- **Splits outside git.** If `eval/splits/` is gitignored, a fresh clone has a manifest but no splits. Decide how splits are shared (for example DVC, or a recorded source hash).
- **Environment pinning.** Add a lockfile and record its hash in the manifest so saved models load under the same library versions.
- **Crashed runs.** Decide whether a run that crashed because of a Supermodel bug is rerun under the same ID or a new one.
- **Artifact retention.** Per-fold models for every experiment add up; set a retention policy.
