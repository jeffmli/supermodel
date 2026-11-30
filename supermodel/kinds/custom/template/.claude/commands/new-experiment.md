---
description: Create the next experiment from a hypothesis, then run it
argument-hint: <hypothesis> [parent E###]
---
Hypothesis: $ARGUMENTS

1. Pick the parent: the experiment this changes (default: the current best from the ledger; the baseline method when the ledger is empty). Change one thing versus the parent.
2. Create it: `supermodel new-experiment "<hypothesis>" --parent E### --expected "<expected effect>" [--set '<yaml of changed keys>']`. Change `method.params`, `method.name` or `seed`. With no ledger rows, omit --parent to get the baseline (E001).
3. If the idea needs new code, add a class to modeling/methods/ with `@register_method("name")`, subclassing `Method`, plus a test, then reference it by `method.name` in config.yaml. Never put Python in experiments/.
4. Run: `supermodel run E###`. The runner verifies the pin, runs the method, scores with eval/evaluate.py and writes results.json and the ledger row. Never compute or write scores yourself.
5. Show the modeler the run card Supermodel printed, unchanged: the status in plain words, the score against the best run and its noise band, the folds it trained on, and "Where everything lives", clickable links to the record, the results, the ledger row and the exact code that ran, with line numbers. If it is missing, run `supermodel review E###` and show that. Add only what the card does not say.
6. Write 2-5 lines in experiments/E###-*/notes.md: what happened and your best guess why. Report the status plainly: better, worse or within noise against the best run; within noise is not an improvement. A failed evaluator check is a crash, not a result.
7. If the new best differs from the champion, say so and give the case; the modeler decides with `supermodel crown E### --reason "..."`.
