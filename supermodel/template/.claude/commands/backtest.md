---
description: Run a development backtest using the requested or most recent evaluation methodology
---
Use the modeler's request ($ARGUMENTS), including any dates, windows, gaps, grouping, metrics or case criteria. Run `supermodel backtest --history` to inspect earlier strategies. Translate explicit changes into the supported settings shown below and record the request and assumptions with `--reason`. If asked to restore an earlier methodology, use its `--strategy ID`; combine with `--set` to refine it.

If the request introduces a new model or changes its configuration, follow the AGENTS.md model-development checklist first: create a new experiment with its hypothesis, register the implementation under modeling/, and pass the new E### explicitly to the backtest. Reuse the evaluation strategy independently of which model is tested.

When the request simply says “run a backtest”, run `supermodel backtest`. It reuses the most recent successful methodology for this project kind, or starts from the inferred project configuration. Use a named experiment when requested. If the project is blank, follow setup from the supplied context first. Ask one focused question only if the request cannot be mapped to a meaningful runnable evaluation. Never silently substitute an easier window or metric.

Supported overrides: supervised `split` (e.g. policy, folds, group, time windows and gap), `metric`, and `through` (inclusive time cutoff). For an exact date interval set a time split, `validation_from` (inclusive), and `through`; training uses earlier dev rows with the configured gap. Set `validation_from` back to null to resume rolling folds. Custom projects accept `case_pattern` on dev input filenames and `evaluation` settings compatible with the project's evaluator. Pass nested changes as YAML/JSON, e.g. `--set '{"split":{"n_folds":3}}'`.

Report the score, strategy ID, actual dates or folds/cases used, assumptions and the saved report path. Compare models under the same strategy and data. Backtests use development data and save their own evidence. Freeze, pin, unfreeze and promotion are separate workflows and do not belong in a routine backtest request.
