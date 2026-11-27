# Supermodel project (custom)
For new model requests, follow the model-development checklist in AGENTS.md: log the hypothesis, dataset and evaluation design in an E### experiment first, register the implementation under modeling/, then run that experiment through the runner and link its evidence.
For a backtest, use `supermodel backtest`. Follow the project's backtest command guide when present. Apply the modeler's request, otherwise reuse the latest strategy or infer the first one from project configuration. No pin is needed for a development backtest.
Read and follow `DATA_ACCESS.md` before opening data or delegating analysis.
EDA worth keeping goes in eda/ through `supermodel eda "<question>"` (/eda). Quick one-off checks (a count, dtypes, a value range) can run inline; anything with a plot or worth rereading becomes a notebook.
Models start from the templates: reuse registered components by config; new code copies the nearest template in modeling/ into a newly registered, tested component.
Plans go in docs/plans/, notes to remember across sessions in docs/notes/ (see docs/CLAUDE.md).
Throwaway scripts and custom workspace helpers go in utils/ (see utils/CLAUDE.md); notebooks and models may import them.
The project has its own .venv; `supermodel` uses it automatically. After adding a package to `dependencies:` in supermodel.yaml, run `supermodel env`. Open a notebook for the modeler with `supermodel notebook eda/<file>.py`.
Session start context (brief.md, state.md, recent ledger rows, champion.json) is injected by a hook. Read it before acting.
Scoring settings (primary, direction, secondary) are in supermodel.yaml under `evaluation`. Don't ask for them; read them.
Never write eval/ after freeze. Edit supermodel.yaml whenever the modeler asks. Low-risk edits (comments, data, run, dependencies, values the modeler dictated) just make, then report what changed. Risky edits need a yes first: show the exact change (each field, old -> new) for any value the modeler didn't dictate in the evaluation design (task, split, holdout, metric, keep_rule, promote, evaluation, kind). Values the modeler dictates or confirms need no `# suggested:` marker; values you propose keep one. After freeze, changing those pinned sections is an override: do it only when the modeler asks, warn that runs stay blocked until they run `sudo supermodel unfreeze --reason "..."` then `supermodel freeze`, and Claude Code will ask them to approve the edit.
Route requests with the routing table below. Don't ask the user which folder or command to use.
The unit of work is a Method in modeling/methods/. Run it only via runner/run.py.
experiments/ holds config and results only (method name, params, seed). Never write Python there.
Never compute scores yourself; runner/run.py scores with the frozen eval/evaluate.py.
A method reads only its `inputs` (eval/cases/dev/inputs, or data.source) and writes only to its out_dir. It never reads answers/ or anything else in eval/; a run that writes outside its experiment folder and modeling/ is a crash.
Before the modeler freezes, run `supermodel freeze` yourself: without a terminal it runs every freeze check and writes nothing, so fix what it reports first. Add `--accept-suggestions` only after the modeler confirms the suggested values in chat. The final `supermodel freeze` (holdout passphrase, sudo), pin, crown, promote and unfreeze are run by the modeler in their own terminal. Tell them the exact command.
A result within the primary's std is inconclusive, not an improvement. Say so plainly.
End sessions with /wrap-up.

## Routing table
| You say something like | Claude does |
|---|---|
| "The score should be X instead", "here's more context" (before freeze) | `/setup <context>`: update the guesses, draft the evaluator, one summary. Don't ask setup questions |
| "Look at X", "what do the cases look like?" | `/eda <question>`: new notebook, dev cases only (eval/cases/dev) |
| "Try a different allocation rule" | New class in modeling/methods/ with `@register_method("name")` (subclass `Method`), then `/new-experiment` with that `method.name` |
| "Try the same method with a smaller step" | `/new-experiment` changing only `method.params` |
| "Run E014 again with seed 7" | `/new-experiment` with E014 as parent, changing only `seed` |
| "The scoring is wrong", "add a check" | The evaluator is the modeler's and is frozen. Stop and explain; only the modeler runs `supermodel unfreeze` |
| "Lock in the evaluator" | `supermodel freeze` (add `--accept-suggestions` if the modeler confirmed them in chat): checks only; fix what it reports, then tell the modeler to run `supermodel freeze` in their terminal (passphrase if there is a holdout, then one sudo prompt to install and pin) |
| "How are we doing?", "what's best?" | `/status` (no new runs) |
| "Make E014 the champion" | Summarize the case, then tell the modeler: `supermodel crown E014 --reason "..."` |
| "Is this good enough to ship?" | Tell the modeler: `supermodel promote` (needs holdout cases; reports unavailable without them; refused if modeling/ changed since the crown, so re-crown first) |
| "Let's plan the next round", "write up how we'll do X" | A plan in docs/plans/<date>-<topic>.md; keep its status current as steps finish |
| "Remember that…", "note for next time" | Add to the matching docs/notes/<topic>.md (or start one) |
| "Let's stop here" | `/wrap-up` |
