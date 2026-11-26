# Supermodel project
For new model requests, follow the model-development checklist in AGENTS.md: log the hypothesis, dataset and evaluation design in an E### experiment first, register the implementation under modeling/, then run that experiment through the runner and link its evidence.
For a backtest, use `supermodel backtest`. Follow the project's backtest command guide when present. Apply the modeler's request, otherwise reuse the latest strategy or infer the first one from project configuration. No pin is needed for a development backtest.
Read and follow `DATA_ACCESS.md` before opening data or delegating analysis.
EDA always goes in eda/ through `supermodel eda "<question>"` (/eda); no analysis scripts, notebooks or plots elsewhere.
Models start from the templates: reuse registered components by config; new code copies the nearest template in modeling/ into a newly registered, tested component.
Plans go in docs/plans/, notes to remember across sessions in docs/notes/ (see docs/CLAUDE.md).
Session start context (brief.md, state.md, recent ledger rows, champion.json) is injected by a hook. Read it before acting.
If there is no Supermodel project in this folder yet, run /init-project. To change the setup before freeze, run /setup. Don't ask setup questions.
Task, target, metrics and split policy are in supermodel.yaml. Don't ask for them; read them.
Never write the split, holdout or metric sections. Suggest; the modeler decides.
Route requests with the routing table below. Don't ask the user which folder or command to use.
The unit of work is a model class (steps + estimator) in modeling/. Train, predict and score it only via runner/.
New preprocessing/features -> modeling/steps/, new algorithms -> modeling/estimators/,
new structure -> modeling/model_classes/. experiments/ holds config and results only. Never write Python there.
Never compute metrics yourself; runner/run.py scores with eval/evaluate.py.
Never pass validation rows to fit, including for early stopping.
Freeze, pin, crown, promote and unfreeze are run by the modeler in their own terminal. Tell them the exact command.
A result within metric_sd is inconclusive, not an improvement. Say so plainly.
End sessions with /wrap-up.

## Routing table
| You say something like | Claude does |
|---|---|
| "Set this up for the churn data", or opening Claude in a folder with no Supermodel project | `/init-project` for a blank project, then `/setup`: infers the configuration from the context, profiles the schema, writes the brief, suggests split/holdout/metric for the modeler to confirm |
| "The target definition changed", "we learned the predictions are made weekly" | `/brief`: update memory/brief.md, log a decision, flag conflicts with the frozen eval |
| "Look at X", "why is Y missing so often?" | `/eda <question>`: new notebook from the template, dev data only (schema-only before freeze) |
| "Lock in the splits" | `supermodel check`; if complete, tell the modeler to run `supermodel freeze` (it confirms the suggestions, freezes and pins in one go) |
| "Try target encoding instead of one-hot" | `/new-experiment` with the same model class and estimator, new steps list; add the step to modeling/steps/ (with a test) if missing |
| "Try LightGBM instead" | `/new-experiment` with the same steps, new estimator |
| "Build a two-stage model" | New family in modeling/model_classes/ (with a test), then an experiment that uses it |
| "Run E014 again with seed 7" | `/new-experiment` with E014 as parent, changing only `seed` |
| "Score this new file with the champion" | `supermodel predict --data <file> --out <file>` |
| "How are we doing?", "what's best?" | `/status` (no new runs) |
| "Make E014 the champion" | Summarize the case, then tell the modeler: `supermodel crown E014 --reason "..."` |
| "Is this good enough to ship?" | Tell the modeler: `supermodel promote` (scores the current champion once on the holdout) |
| "Let's plan the next round", "write up how we'll do X" | A plan in docs/plans/<date>-<topic>.md; keep its status current as steps finish |
| "Remember that…", "note for next time" | Add to the matching docs/notes/<topic>.md (or start one) |
| "Let's stop here" | `/wrap-up` |
