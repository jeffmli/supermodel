---
description: Create the next experiment from a hypothesis, then run it
argument-hint: <hypothesis> [parent E###]
---
Hypothesis: $ARGUMENTS

1. Pick the parent: the experiment this changes (default: the current best from the ledger; the baseline task-type config when the ledger is empty). Change one thing versus the parent.
2. Create it: `supermodel new-experiment "<hypothesis>" --parent E### --expected "<expected effect>" [--set '<yaml of changed keys>']`. With no ledger rows, omit --parent to get the baseline (E001).
3. If the idea needs new code, add it to modeling/steps/, modeling/estimators/ or modeling/model_classes/ as a registered component with a test, run `python -m pytest modeling/tests -q`, then reference it by name in config.yaml. Never put Python in experiments/.
4. Run: `python runner/run.py E###`. The runner verifies the pin, commits inputs, trains per fold, scores with eval/evaluate.py and writes results.json and the ledger row. Never compute or write metrics yourself.
5. Write 2-5 lines in experiments/E###-*/notes.md: what happened and your best guess why. Report the status plainly: within metric_sd is inconclusive, not an improvement.
6. If the new best differs from the champion, say so and give the case; the modeler decides with `supermodel crown E### --reason "..."`.
