---
name: supermodel
description: Run trustworthy experiments by talking to Claude Code inside a Supermodel project, with a frozen, pinned evaluator, a runner-written ledger and one modeler-crowned champion. Two kinds. supervised: ML models on tabular data, with hashed splits and model classes (steps + estimator). custom: any method scored by an evaluator the modeler writes (allocation, optimization, simulation), with registered Methods and optional sealed holdout cases. Use when the user wants to start a project ("I want to predict which users churn", "break this goal into segment targets"), explore data, try features, models or methods, check what's best, crown or promote a result, or wrap up a session, or when supermodel.yaml exists in the working directory.
---

# Supermodel
For new model requests, follow the model-development checklist in AGENTS.md: log the hypothesis, dataset and evaluation design in an E### experiment first, register the implementation under modeling/, then run that experiment through the runner and link its evidence.
For a backtest, use `supermodel backtest`. Follow the project's backtest command guide when present. Apply the modeler's request, otherwise reuse the latest strategy or infer the first one from project configuration. No pin is needed for a development backtest.

A repo scaffold plus engine (`uv tool install supermodel-ml --with-executables-from marimo` gives the `supermodel` and `marimo` commands). The human leads; Claude routes each request to the right folder and command. Results are trustworthy by construction: splits and scoring are frozen and pinned outside the agent's reach, preprocessing and early stopping only ever see training rows, and the runner — never the agent — writes results.

## Install (once per machine, by the modeler)
1. `uv tool install supermodel-ml --with-executables-from marimo` (Python ≥ 3.10; from a clone: `uv tool install --editable /path/to/supermodel --with-executables-from marimo`).
2. The first `supermodel init` installs `/init-project` into `~/.claude/commands/` when it is missing (source: `supermodel/user_commands/init-project.md`).
3. In a new project, after `/init-project`: strict projects only: `sudo supermodel install --project "$PWD"` writes root-owned hooks next to the project's pin and registers them in the project's own `.claude/settings.json` (root-owned). Nothing is installed machine-wide.

## No project yet: `/init-project`, then `/setup`
Setup is two steps and never an interview.
1. `/init-project` runs `supermodel init <name>`, which creates `./<name>` with the full project skeleton (every folder, each with its `CLAUDE.md`) and `kind: unset` (`--here` uses the current folder). A strict project also prints its `sudo supermodel install --project` step.
2. The modeler gives whatever context they have: a sentence, a doc, a data path. Claude runs the project's `/setup`: it reads the context, profiles any data with `supermodel profile`, infers the kind and every value, runs `supermodel configure --kind supervised|custom ...`, marks each guessed pinned value `# suggested: <reason>`, drafts `eval/evaluate.py` for custom projects (leaving `SUPERMODEL_TODO` where unsure), puts open questions in `memory/brief.md`, and replies with one summary. It asks a question only when no runnable configuration is possible, and then only one.
Freeze refuses while any `# suggested:` marker or `SUPERMODEL_TODO` remains, so the modeler reads and accepts each guess. `/setup` can be re-run until freeze to update guesses or switch the kind.

## Kinds
- **supervised**: tabular ML. Frozen hashed splits, sealed holdout, model classes (steps + estimator) in `modeling/`. Folds can be made many ways (window, rows, period, cutoffs, group, random, column, custom; with order_by, keep_apart, gaps, sliding windows, stratify, repeats); every fold set passes the same leakage checks. `supermodel splits` previews the fold table, `--suggest` proposes splits from the data's shape.
- **custom**: any method scored by `eval/evaluate.py` (uses `eval/helpers.py` `check()` and `result()`), frozen and pinned at freeze. Methods are registered `Method` classes in `modeling/methods/`. Cases live in `eval/cases/<split>/inputs/` (all a method ever sees) and `eval/cases/<split>/answers/` (evaluator only); dev in `eval/cases/dev/`, optional holdout in `eval/cases/holdout/`, encrypted at freeze. Promote runs only the crowned code: re-crown after changing methods. A failed check is a crash row. Never put case data in check `detail` strings; they are persisted. Until freeze encrypts the holdout cases, the Bash guard blocks any command that mentions "holdout".

## Inside a project
The project's own `CLAUDE.md` holds the rules and the routing table; per-folder `CLAUDE.md` files hold folder contracts; `.claude/commands/` holds `/setup`, `/brief`, `/eda`, `/new-experiment`, `/status`, `/wrap-up`. Key rules:
- Edit `supermodel.yaml` when the modeler asks. Low-risk edits just happen and get reported; evaluation-design values the modeler didn't dictate need a yes first. After freeze, a change to a pinned section (task, split, holdout, metric, keep_rule, promote, evaluation, kind) is an override that the guard sends to Claude Code's permission prompt for the modeler to approve; runs stay blocked until `sudo supermodel unfreeze` and `supermodel freeze`. Never edit `eval/`, `champion/`, `experiments/ledger.tsv`, or `results.json`.
- Supervised: new preprocessing → `modeling/steps/`, algorithms → `modeling/estimators/`, structure → `modeling/model_classes/`, each registered and tested (`python -m pytest modeling/tests -q`). Custom: new methods go in `modeling/methods/`. Experiments are config only.
- EDA notebooks are marimo `.py` files: `supermodel eda "<question>"` writes one and renders `eda/<name>.html` for the modeler to open in a browser; `supermodel eda --render eda/<name>.py` refreshes it after edits.
- Run with `supermodel run E###`. Inside the run card's noise band is within noise, not an improvement — say so.
- Trust modes (`trust:` in supermodel.yaml). **standard** (default for new projects, any OS): no sudo, chown or passphrase; when the modeler says "freeze" (or crown, promote, unfreeze) the agent runs it and Claude Code asks the modeler to approve; the pin and the holdout key live in `~/.supermodel` (the guards keep the agent out of the keys), the guard hooks in the project's `.claude/settings.json`. Catches mistakes and leakage, not an agent set on cheating. **strict** (projects without `trust:`): root-owned pin, managed hooks and settings via sudo, modeler-only commands in their own terminal (`supermodel freeze`, `sudo supermodel pin --reason "..."`, `supermodel crown E### --reason "..."`, `supermodel promote`, `sudo supermodel unfreeze --reason "..."`, `sudo supermodel install --project "$PWD"`), holdout passphrase; the agent runs `supermodel freeze --check`.

## Self-test
`supermodel selftest` (or `pytest supermodel/tests`) runs test layers 1–4 — unit, contract, end-to-end on four synthetic datasets with fake models, and enforcement — on CPU in a few minutes. `supermodel/testing/` ships the generators, fakes (`ConstantEstimator`, `OracleEstimator`, `ValPeekingEstimator`, …) and the generic contract checks so a new model class can be tested against the same contracts. Layer 5 (agent routing smoke test via `claude -p`) is run separately before releases.

Engineering notes: `docs/spec.md` is the build spec.
