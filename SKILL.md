---
name: supermodel
description: Train and evaluate ML models by talking to Claude Code inside a Supermodel project — frozen, hashed splits and scoring; model classes (steps + estimator) in modeling/; orchestration in runner/; config-only experiments with a runner-written ledger; one modeler-crowned champion. Use when the user wants to start a modeling project ("I want to predict which users churn"), explore data, try features or models, check what's best, crown or promote a model, or wrap up a modeling session, or when supermodel.yaml exists in the working directory.
---

# Supermodel

A repo scaffold plus engine (`pip install -e <this folder>` gives the `supermodel` command). The human leads; Claude routes each request to the right folder and command. Results are trustworthy by construction: splits and scoring are frozen and pinned outside the agent's reach, preprocessing and early stopping only ever see training rows, and the runner — never the agent — writes results.

## Install (once per machine, by the modeler)
1. `pip install -e /path/to/claude/skills/supermodel` (Python ≥ 3.10).
2. Copy `commands/init-project.md` to `~/.claude/commands/`.
3. In a new project, after `/init-project`: `sudo supermodel install --project "$PWD"` writes the managed settings (`allowManagedHooksOnly`, deny rules) and root-owned hooks.

## No project yet → `/init-project`
Follow `commands/init-project.md`: intake interview one question at a time, schema-only `supermodel profile`, confirm the brief, then `supermodel init ...`. Claude suggests split, holdout and metric (marked `# suggested:`); the modeler confirms them. Freeze refuses while any marker remains.

## Inside a project
The project's own `CLAUDE.md` holds the rules and the routing table; per-folder `CLAUDE.md` files hold folder contracts; `.claude/commands/` holds `/brief`, `/eda`, `/new-experiment`, `/status`, `/wrap-up`. Key rules:
- Never write the split, holdout or metric sections; never edit `eval/`, `champion/`, `experiments/ledger.tsv`, or `results.json`.
- New preprocessing → `modeling/steps/`, algorithms → `modeling/estimators/`, structure → `modeling/model_classes/`, each registered and tested (`python -m pytest modeling/tests -q`). Experiments are config only.
- Run with `python runner/run.py E###`. Within `metric_sd` is inconclusive — say so.
- Modeler-only, in their own terminal: `supermodel freeze`, `sudo supermodel pin --reason "..."`, `supermodel crown E### --reason "..."`, `supermodel promote`, `sudo supermodel unfreeze --reason "..."`. Tell them the exact command.

## Self-test
`supermodel selftest` (or `pytest supermodel/tests`) runs test layers 1–4 — unit, contract, end-to-end on four synthetic datasets with fake models, and enforcement — on CPU in a few minutes. `supermodel/testing/` ships the generators, fakes (`ConstantEstimator`, `OracleEstimator`, `ValPeekingEstimator`, …) and the generic contract checks so a new model class can be tested against the same contracts. Layer 5 (agent routing smoke test via `claude -p`) is run separately before releases.

Engineering notes: `docs/spec.md` is the build spec.
