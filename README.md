# Supermodel

**Run ML experiments by talking to Claude Code, and get results you can trust without checking every step.**

Supermodel is a project scaffold, a CLI and a Claude Code skill. You describe what you want in plain language ("predict which users churn", "try LightGBM with target encoding", "what's our best model?"). Claude puts each piece in the right folder and runs the right command. The evaluation is frozen and hashed. Preprocessing only ever sees training rows. A runner writes every score, and the agent never types one.

It supports two kinds of project:

- **supervised**: classification, regression, ranking and forecasting on tabular data.
- **custom**: any method (allocation, optimization, simulation) scored by an evaluator you write.

See [`docs/spec.md`](docs/spec.md) for the design and [`SKILL.md`](SKILL.md) for how Claude uses it.

---

## The problem

Coding agents are good at writing model code. Left alone, they also make it easy to produce numbers you can't trust:

- **Leakage nobody notices.** A scaler is fit on the full dataset, early stopping watches the validation fold, or a feature quietly encodes the target. The score looks great and means nothing.
- **A moving yardstick.** The split, metric or holdout gets changed between runs, sometimes "to fix a bug". Then E007 and E012 can't be compared.
- **Numbers typed, not measured.** The agent summarizes a result from memory or a truncated log, and the summary drifts from what actually ran.
- **Holdout erosion.** Every peek at the test set turns it into one more validation set.
- **Lost context.** Each new session re-explores the repo, forgets what was tried, and repeats dead ends.
- **Code you can't reproduce.** Preprocessing lives in a notebook, the estimator in a script, and nobody knows which combination produced the champion.

You end up re-checking the agent's work line by line, which defeats the point of using one.

## How Supermodel fixes it

| Friction | What Supermodel does |
|---|---|
| Leakage in preprocessing and early stopping | Model classes bundle steps and estimator into one `fit`/`predict`. The runner passes only training rows to `fit`, including the early-stopping eval set. Every fold set goes through the same leakage checks. |
| Split, metric or holdout changing under you | `supermodel freeze` builds the splits and hashes `eval/` into a manifest. Every run verifies the pin. After freeze, a change to a pinned section is blocked until you approve an unfreeze, which bumps `eval_version`. |
| Agent-reported scores | Only the runner writes `experiments/ledger.tsv` and `results.json`. Guard hooks stop the agent from editing them, `eval/` or `champion/`. |
| Holdout peeking | The holdout is encrypted at freeze. Only `supermodel promote` decrypts it, scores the crowned champion and records the read. |
| "Is +0.002 real?" | Each result is compared against `metric_sd`. A gain inside the noise band is reported as inconclusive, not as an improvement. |
| Lost context between sessions | `memory/state.md`, the brief, the decision log and the ledger are loaded at session start. `/wrap-up` updates them and commits. |
| Irreproducible results | Every run commits the tree, records its config and links the exact code. The champion is one saved model class you can reload with `supermodel predict`. |
| Setup questionnaires | No interview. Give a sentence, a doc or a data path. Claude infers the configuration, marks each guess `# suggested:`, and freeze refuses until you've accepted each one. |

## Benefits

- **Talk, don't wire.** Claude routes each request to the right folder and command. You don't need to learn the layout first.
- **Trustworthy by construction.** The rules that protect results are enforced by hooks and the runner, not just written in a prompt.
- **You own the evaluation design.** Claude suggests the split, holdout and metric. Nothing freezes until you confirm them.
- **Honest comparisons.** Every experiment is scored on the same frozen folds, with train scores next to validation scores and a noise band.
- **One champion, ready to use.** Crown a result, check it once on the holdout, then score new data from the command line.
- **Plain files, in git.** The ledger, decisions, plans and notes are Markdown and TSV that both people and agents can read.
- **Works beyond tabular ML.** The `custom` kind brings the same guarantees to any method you can score.

---

## Installation

Requires Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
# From a clone
uv tool install --editable /path/to/supermodel --with-executables-from marimo

# Or without cloning
uv tool install git+https://github.com/jeffmli/supermodel.git --with-executables-from marimo
```

This puts `supermodel` and `marimo` on your PATH. The first `supermodel init` also installs the `/init-project` command into Claude Code (`~/.claude/commands/`) if it's missing.

**Codex and other agents.** Any agent that reads `AGENTS.md` can drive a project. The generated `AGENTS.md` explains how to load session context and follow the setup workflow through the CLI. The managed hooks and tool permissions described below are specific to Claude Code.

---

## Quick start

```bash
supermodel init my-project      # or run `supermodel init` (or /init-project) inside an existing folder
cd my-project
claude
```

`init` creates the full skeleton (`data/`, `docs/`, `eda/`, `eval/`, `modeling/`, `experiments/`, `champion/`, `memory/`, `runner/`), a project `.venv`, and a `supermodel.yaml` with `kind: unset`. A `--data` path is read relative to where you run the command.

Then work through it in conversation:

1. **Say what you want to build.** For example: *"I want to predict which users churn. Data is in data/users.parquet."* Claude runs `/setup`. It profiles the data (schema only), infers the kind and configuration, marks each guess `# suggested:`, and replies with one summary and any open questions.
2. **Check the evaluation design.** Read the suggested split, holdout and metric in `supermodel.yaml`. Edit or accept them. `supermodel splits` previews the fold table; `supermodel freeze --check` runs every freeze check without writing anything.
3. **Say "freeze".** Claude runs `supermodel freeze` and Claude Code asks you to approve it. This builds the splits, encrypts the holdout and pins `eval/`.
4. **Say "run the baseline".** Claude creates E001 and runs it. After every run you get a run card: the result in plain language, compared to the best run and its noise band, with the fold table and links to the record, ledger row and exact code.
5. **Iterate.** Ask for EDA, features or models in plain language.
6. **Crown and promote.** "Make E004 the champion" runs `supermodel crown`. "Check it on the holdout" runs `supermodel promote`.
7. **Say "let's stop here".** `/wrap-up` logs the session, updates `memory/state.md` and commits.

### Things you can say

| You say | What happens |
|---|---|
| "look at the class balance" | `supermodel eda "<question>"` writes a marimo notebook and renders `eda/<name>.html` |
| "try LightGBM with target encoding" | A new E### with its hypothesis; the step and estimator are registered in `modeling/`, then run |
| "run a backtest with 3 folds" | `supermodel backtest`, an unofficial development check (works before freeze) |
| "what's our best model?" | `supermodel status`: best run vs champion, recent runs, next steps |
| "show me E003's code" | `supermodel review E003` prints the run card and links to the exact code |
| "make E004 the champion" | `supermodel crown E004 --reason "..."` after your approval |
| "check it on the holdout" | `supermodel promote` scores the champion once on the sealed holdout |
| "write up the comparison" | `supermodel report` saves a Markdown review and a versioned score snapshot |
| "let's stop here" | `/wrap-up` |

---

## Trust modes

Set with `trust:` in `supermodel.yaml`, or `supermodel init --trust strict`.

- **standard** (default for new projects): no sudo, chmod or passphrase, and it works the same on macOS, Linux and Windows. Guard hooks live in the project's `.claude/settings.json`. The pin and a generated holdout key live in `~/.supermodel`, and the guards keep the agent out of them. Claude runs freeze, crown, promote and unfreeze after you approve each one in Claude Code. This catches mistakes and leakage. It does not stop an agent set on cheating, since a script could reach the key.
- **strict** (also any project without a `trust:` key): root-owned hooks, pin and managed settings (`sudo supermodel install --project "$PWD"`). The modeler-only commands must run in your own terminal, and the holdout is encrypted with a passphrase you type. `supermodel freeze` shows each suggestion to accept or edit, freezes, asks for the passphrase, then asks for sudo once to install the guards and pin.

`supermodel freeze --check` runs every freeze check and writes nothing, in either mode.

---

## Using it in more detail

### Model experiments

Start a new model with `supermodel new-experiment "<hypothesis>" --expected "<effect>"`. Its folder records the hypothesis and a `protocol.yaml` snapshot of the dataset and planned evaluation. Register the implementation in `modeling/` (supervised: `steps/`, `estimators/`, `model_classes/`; custom: `methods/`) and reference it in the experiment's config. Experiments are config only. Run `supermodel backtest E###` for development or `supermodel run E###` for frozen evaluation.

### Splits

Supervised folds can be built many ways: window, rows, period, cutoffs, group, random, column or custom, with `order_by`, `keep_apart`, gaps, sliding windows, stratification and repeats. Every fold set goes through the same leakage checks. `supermodel splits` previews the fold table and `supermodel splits --suggest` proposes splits from the data's shape.

### Forecasting

For forecasts made after each period closes, set `split.horizon` (for example `"1d"`) on a time split. Each validation window is then scored with rolling origins: the runner cuts it into horizon-long blocks and forecasts each with `predict(X, meta, history=...)`, where `history` holds every actual from before that block's origin and nothing later. `supermodel promote` scores the holdout the same way. Without `horizon`, the whole window is forecast from the end of training. Projects frozen before this feature need a re-scaffolded `eval/` before freezing to use it.

### Backtests and evaluation reviews

`supermodel backtest` reuses the latest successful backtest strategy, starting from the project's inferred settings on the first run. It works before freeze. Each run saves its methodology, selected dev rows or cases, scores and a Markdown report under `experiments/backtests/`.

- `supermodel backtest --history` lists strategies.
- `supermodel backtest E002 --set '{"split":{"n_folds":3}}' --reason "Compare three validation windows"` changes the fold count.
- `supermodel backtest --strategy ID` restores an older methodology as the default.

Backtests are unofficial. Champion selection and holdout promotion keep the frozen evaluation contract, and `supermodel status` only compares backtests within the latest strategy.

To save a review: `supermodel report E002 --title "Baseline comparison" --decision "Keep the baseline" --interpretation "..." --next-step "..."`. Each review gets a folder under `memory/reports/` with `report.md` and a versioned `scores.json`, and includes the baseline and current champion automatically. Add `--promotion` to include the recorded holdout result. Regenerate the Markdown with `supermodel report --from-json path/to/scores.json`.

### Inference

After crowning a supervised experiment, score new rows:

```bash
supermodel predict --data new_rows.csv --out predictions.csv
```

It loads the fitted pipeline from `champion/model/` and accepts CSV or Parquet. Supply the features listed in `champion/model/meta.json`. For a rolling-origin forecaster, add `--history actuals.csv` with the rows whose target is known when the forecast is made.

### Notebooks

EDA notebooks are [marimo](https://marimo.io) `.py` files in `eda/`. `supermodel eda "<question>"` writes one, runs it, and renders `eda/<name>.html` next to it. Open that file in a browser; there's no server to start. After editing, `supermodel eda --render eda/<name>.py` refreshes the page, and `supermodel notebook eda/<name>.py` opens it interactively in the project's environment.

### Project dependencies

Each project has its own `.venv` with supermodel, marimo, ipykernel and your declared dependencies. Inside the project, `supermodel` switches to it by itself, so nothing needs activating; VS Code and Jupyter pick it up too. Declare extra packages in `supermodel.yaml`:

```yaml
dependencies:
  - torch>=2.3
```

`supermodel env` creates or repairs the environment; re-run it after adding dependencies. `run`, `backtest`, `crown` and `promote` refuse when a declared package is missing and print the install command. `supermodel deps` runs the same check on its own. Re-run it after reinstalling the tool.

### Project docs and memory

| Where | What |
|---|---|
| `docs/plans/` | Plans for upcoming work, one Markdown file per topic; the agent keeps their status current |
| `docs/notes/` | Data quirks, gotchas, how-tos and references worth keeping |
| `memory/brief.md` | What the project is for, and open questions |
| `memory/state.md` | Current best, champion, active hypotheses, next steps |
| `memory/decisions.md` | Every crown, promotion and design change, with reasons |
| `memory/sessions/` | Automatic daily session log |
| `experiments/` | The ledger and one folder per experiment |

---

## Command reference

| Command | Purpose |
|---|---|
| `supermodel init [NAME]` | Create a blank project (`--trust`, `--data`, `--no-venv`) |
| `supermodel configure --kind ...` | Set the kind and config (run by `/setup`; repeatable until freeze) |
| `supermodel profile PATH` | Schema-only profile of a data file |
| `supermodel check` | Is `supermodel.yaml` complete enough to freeze? |
| `supermodel splits [--suggest]` | Preview or propose folds |
| `supermodel freeze [--check]` | Build splits, encrypt the holdout, pin `eval/` |
| `supermodel verify` | Verify the pin and manifest |
| `supermodel new-experiment` | Create the next E### folder |
| `supermodel run E###` | Run one experiment on the frozen evaluation |
| `supermodel backtest` | Development backtest with a versioned strategy |
| `supermodel review E###` | Run card and links to an experiment's code |
| `supermodel status` | Best vs champion, recent runs, next steps |
| `supermodel crown E### --reason` | Make an experiment the champion |
| `supermodel promote` | Score the champion on the holdout |
| `supermodel unfreeze --reason` | Escape hatch: bump `eval_version` |
| `supermodel predict` | Score new rows with the supervised champion |
| `supermodel report` | Save a Markdown review and JSON score snapshot |
| `supermodel eda` / `notebook` | Write, render or open EDA notebooks |
| `supermodel env` / `deps` | Create the project venv / check declared dependencies |
| `supermodel wrap-up` | End the session: log, `state.md`, commit |
| `supermodel selftest` | Run test layers 1–4 |

Run `supermodel <command> --help` for the full options.

---

## Examples

[`examples/`](examples/README.md) has three runnable projects (churn classification, diabetes regression, store-sales forecasting), each with planted pitfalls. Watch one run end to end, or drive it yourself in Claude Code:

```bash
.venv/bin/python examples/run_demo.py churn              # scripted end-to-end run, ~30 s
.venv/bin/python examples/setup_project.py churn ~/sm-churn
```

## Develop

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e .
.venv/bin/supermodel selftest                                  # test layers 1-4, ~3 min on CPU
SUPERMODEL_UPDATE_SNAPSHOTS=1 .venv/bin/supermodel selftest    # re-record ledger snapshots after an intended change
```

For a worked ablation study, run `.venv/bin/python -m pytest -q supermodel/tests/test_ablation_workflow.py`. It trains a linear baseline on synthetic data, adds one squared feature, then removes it while keeping the estimator and folds fixed. The test recomputes RMSE from saved predictions and checks that removing the feature recovers baseline performance.

`supermodel/testing/` ships the data generators, fake estimators and contract checks, so a new model class can be tested against the same contracts.
