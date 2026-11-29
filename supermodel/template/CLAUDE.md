# Supermodel project
For new model requests, follow the model-development checklist in AGENTS.md: log the hypothesis, dataset and evaluation design in an E### experiment first, register the implementation under modeling/, then run that experiment through the runner and link its evidence.
For a backtest, use `supermodel backtest`. Follow the project's backtest command guide when present. Apply the modeler's request, otherwise reuse the latest strategy or infer the first one from project configuration. No pin is needed for a development backtest.
Read and follow `DATA_ACCESS.md` before opening data or delegating analysis.
EDA worth keeping goes in eda/ through `supermodel eda "<question>"` (/eda). Quick one-off checks (a count, dtypes, a value range) can run inline; anything with a plot or worth rereading becomes a notebook.
Models start from the templates: reuse registered components by config; new code copies the nearest template in modeling/ into a newly registered, tested component.
Plans go in docs/plans/, notes to remember across sessions in docs/notes/ (see docs/CLAUDE.md).
Throwaway scripts and custom workspace helpers go in utils/ (see utils/CLAUDE.md); notebooks and models may import them.
The project has its own .venv; `supermodel` uses it automatically. After adding a package to `dependencies:` in supermodel.yaml, run `supermodel env`. Open a notebook for the modeler with `supermodel notebook eda/<file>.py`.
Session start context (brief.md, state.md, recent ledger rows, champion.json) is injected by a hook. Read it before acting.
If supermodel.yaml says `kind: unset`, the project isn't configured. When the modeler describes what they want, run /setup. Don't ask setup questions.
Task and metric settings are in supermodel.yaml. Don't ask for them; read them.
Edit supermodel.yaml whenever the modeler asks. Low-risk edits (comments, data, run, dependencies, values the modeler dictated) just make, then report what changed. Risky edits need a yes first: show the exact change (each field, old -> new) for any value the modeler didn't dictate in the evaluation design (task, split, holdout, metric, keep_rule, promote, evaluation, kind). Values the modeler dictates or confirms need no `# suggested:` marker; values you propose keep one. After freeze, changing those pinned sections is an override: do it only when the modeler asks, warn that runs stay blocked until they run `sudo supermodel unfreeze --reason "..."` then `supermodel freeze`, and Claude Code will ask them to approve the edit.
Route requests with the routing table of the project's kind. Don't ask the user which folder or command to use.
Never compute metrics yourself; the runner scores experiments.
Freeze, crown, promote and unfreeze depend on `trust:` in supermodel.yaml. `trust: standard`: when the modeler says to ("freeze", "crown E014", "promote"), run it yourself (`supermodel freeze [--accept-suggestions]`, `supermodel crown E### --reason "..."`, `supermodel promote`, `supermodel unfreeze --reason "..."`); Claude Code asks them to approve each one, no sudo or passphrase. Add `--accept-suggestions` only after the modeler confirms the suggested values in chat. `trust: strict` (or no `trust:` key): run `supermodel freeze --check` yourself and fix what it reports; the final freeze, pin, crown, promote and unfreeze are the modeler's, in their own terminal; tell them the exact command. Either way `supermodel freeze --check` runs every check and writes nothing.
A result within metric_sd is inconclusive, not an improvement. Say so plainly.
End sessions with /wrap-up.
