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
If there is no Supermodel project in this folder yet, run /init-project. To change the setup before freeze, run /setup. Don't ask setup questions.
Task, target, metrics and split policy are in supermodel.yaml. Don't ask for them; read them.
Folds can be made many ways; every fold set passes the same leakage checks before freeze. `split.folds`: window (`size: 364d`), rows (`size: 5000` or `0.15`), period (`column: season`), cutoffs (explicit dates), group, random, column (external folds) or custom (`function: eval.<module>:<fn>`, frozen with eval/). Combine with `order_by` (train only on the past), `keep_apart` (no entity in train and validation), `gap` (`7d`, `{rows: n}`, `{periods: n}`), `train_window` (sliding), `stratify`, `repeats`, `on_degenerate` (error, drop, merge). `holdout.by` takes the same blocks. Legacy `split.policy` keys still work. Preview with `supermodel splits [--set '<yaml>']` (fold table, nothing frozen); `supermodel splits --suggest` proposes splits from the data's shape, each already built and checked. Leave out what has a sensible default.
Edit supermodel.yaml whenever the modeler asks. Low-risk edits (comments, data, run, dependencies, values the modeler dictated) just make, then report what changed. Risky edits need a yes first: show the exact change (each field, old -> new) for any value the modeler didn't dictate in the evaluation design (task, split, holdout, metric, keep_rule, promote, evaluation, kind). Values the modeler dictates or confirms need no `# suggested:` marker; values you propose keep one. After freeze, changing those pinned sections is an override: do it only when the modeler asks, warn that runs stay blocked until it is unfrozen (`trust: standard`: you run `supermodel unfreeze --reason "..."` after they approve it; `trust: strict`: they run `sudo supermodel unfreeze --reason "..."` in their terminal) and then frozen again with `supermodel freeze`, and Claude Code will ask them to approve the edit.
Route requests with the routing table below. Don't ask the user which folder or command to use.
The unit of work is a model class (steps + estimator) in modeling/. Train, predict and score it only via runner/.
New preprocessing/features -> modeling/steps/, new algorithms -> modeling/estimators/,
new structure -> modeling/model_classes/. experiments/ holds config and results only. Never write Python there.
Never compute metrics yourself; runner/run.py scores with eval/evaluate.py.
After any eval or split change, before the first experiment: print the runner's actual per-fold training ranges and row counts (`supermodel splits`, then the first run's fold lines), and check that expanding folds grow. `supermodel status` shows training rows per fold for the latest run.
Never pass validation rows to fit, including for early stopping.
Freeze, crown, promote and unfreeze depend on `trust:` in supermodel.yaml. `trust: standard`: when the modeler says to ("freeze", "crown E014", "promote"), run it yourself (`supermodel freeze [--accept-suggestions]`, `supermodel crown E### --reason "..."`, `supermodel promote`, `supermodel unfreeze --reason "..."`); Claude Code asks them to approve each one, no sudo or passphrase. Add `--accept-suggestions` only after the modeler confirms the suggested values in chat. `trust: strict` (or no `trust:` key): run `supermodel freeze --check` yourself and fix what it reports; the final freeze, pin, crown, promote and unfreeze are the modeler's, in their own terminal; tell them the exact command. Either way `supermodel freeze --check` runs every check and writes nothing.
A result within metric_sd is inconclusive, not an improvement. Say so plainly.
End sessions with /wrap-up.

## Routing table
| You say something like | Claude does |
|---|---|
| "Set this up for the churn data", or opening Claude in a folder with no Supermodel project | `/init-project` for a blank project, then `/setup`: infers the configuration from the context, profiles the schema, writes the brief, suggests split/holdout/metric for the modeler to confirm |
| "The target definition changed", "we learned the predictions are made weekly" | `/brief`: update memory/brief.md, log a decision, flag conflicts with the frozen eval |
| "Look at X", "why is Y missing so often?" | `/eda <question>`: new notebook from the template, dev data only (schema-only before freeze) |
| "Lock in the splits", "freeze" | standard trust: `supermodel freeze` (`--accept-suggestions` if the modeler confirmed them), approved in Claude Code. strict: `supermodel freeze --check`, fix what it reports, then the modeler runs `supermodel freeze` in their terminal |
| "Try target encoding instead of one-hot" | `/new-experiment` with the same model class and estimator, new steps list; add the step to modeling/steps/ (with a test) if missing |
| "Try LightGBM instead" | `/new-experiment` with the same steps, new estimator |
| "Build a two-stage model" | New family in modeling/model_classes/ (with a test), then an experiment that uses it |
| "Run E014 again with seed 7" | `/new-experiment` with E014 as parent, changing only `seed` |
| "Score this new file with the champion" | `supermodel predict --data <file> --out <file>` |
| "How are we doing?", "what's best?" | `/status` (no new runs) |
| "Make E014 the champion" | Summarize the case; standard trust: run `supermodel crown E014 --reason "..."` (approved in Claude Code); strict: tell the modeler the command |
| "Is this good enough to ship?" | `supermodel promote` scores the current champion once on the holdout; standard trust: run it when the modeler says so; strict: tell them the command |
| "Let's plan the next round", "write up how we'll do X" | A plan in docs/plans/<date>-<topic>.md; keep its status current as steps finish |
| "Remember that…", "note for next time" | Add to the matching docs/notes/<topic>.md (or start one) |
| "Let's stop here" | `/wrap-up` |
