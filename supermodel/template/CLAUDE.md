# Supermodel project
For new model requests, follow the model-development checklist in AGENTS.md: log the hypothesis, dataset and evaluation design in an E### experiment first, register the implementation under modeling/, then run that experiment through the runner and link its evidence.
For a backtest, use `supermodel backtest`. Follow the project's backtest command guide when present. Apply the modeler's request, otherwise reuse the latest strategy or infer the first one from project configuration. No pin is needed for a development backtest.
Read and follow `DATA_ACCESS.md` before opening data or delegating analysis.
EDA always goes in eda/ through `supermodel eda "<question>"` (/eda); no analysis scripts, notebooks or plots elsewhere.
Models start from the templates: reuse registered components by config; new code copies the nearest template in modeling/ into a newly registered, tested component.
Plans go in docs/plans/, notes to remember across sessions in docs/notes/ (see docs/CLAUDE.md).
Session start context (brief.md, state.md, recent ledger rows, champion.json) is injected by a hook. Read it before acting.
If supermodel.yaml says `kind: unset`, the project isn't configured. When the modeler describes what they want, run /setup. Don't ask setup questions.
Task and metric settings are in supermodel.yaml. Don't ask for them; read them.
Route requests with the routing table of the project's kind. Don't ask the user which folder or command to use.
Never compute metrics yourself; the runner scores experiments.
Freeze, pin, crown, promote and unfreeze are run by the modeler in their own terminal. Tell them the exact command.
A result within metric_sd is inconclusive, not an improvement. Say so plainly.
End sessions with /wrap-up.
