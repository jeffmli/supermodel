# Supermodel

Run trustworthy experiments by talking to Claude Code (supervised ML models, or custom methods scored by your own evaluator), with results you can trust without checking each step: frozen, hashed splits and scoring; preprocessing and early stopping that only ever see training rows; a ledger written by the runner, not the agent; and guards pinned outside the agent's reach.

It's a repo scaffold plus a Claude Code skill. See [`docs/spec.md`](docs/spec.md) for the design and [`SKILL.md`](SKILL.md) for how Claude uses it.

## Install
```bash
uv tool install --editable /path/to/supermodel --with-executables-from marimo   # puts `supermodel` and `marimo` on your PATH
# or, without a clone: uv tool install git+https://github.com/jeffmli/supermodel.git --with-executables-from marimo
```
The first `supermodel init` also installs the `/init-project` command into Claude Code (`~/.claude/commands/`) if you don't have it.

For Codex or another agent that reads `AGENTS.md`, run `supermodel init` in a new project folder, start the agent there, and describe what you want to build. The generated `AGENTS.md` explains how to load session context and follow the setup workflow using the CLI. The managed session hooks and tool permissions below apply specifically to Claude Code.

Then run `supermodel init my-project`: it creates the folder `my-project/` with the whole project skeleton inside (`data/`, `docs/`, `eda/`, `eval/`, `modeling/`, `experiments/`, `champion/`, `memory/`, `runner/`). Without a name, `supermodel init` (or `/init-project` in Claude Code) sets up the current folder. A `--data` path is read relative to where you run the command. The project starts with `kind: unset`. Then tell Claude what you want to build: a sentence, a doc or a data path is enough. Claude runs `/setup`, infers the kind (`supervised` or `custom`) and the configuration, marks every guess `# suggested:`, and replies with one summary. There is no interview. When the split, holdout and metric look right, say "freeze": Claude runs `supermodel freeze` and Claude Code asks you to approve it. No sudo, chmod or passphrase; it works the same on macOS, Linux and Windows.

Trust modes (`trust:` in `supermodel.yaml`):

- **standard** (default): the guard hooks live in the project's `.claude/settings.json`, the pin and the generated holdout key in `~/.supermodel` (the guards keep the agent out of the keys). Freeze, crown, promote and unfreeze are run by Claude after your approval in Claude Code. This catches mistakes and leakage; it does not stop an agent determined to cheat (a script could reach the key).
- **strict** (`supermodel init --trust strict`; also any project without a `trust:` key): root-owned hooks, pin and managed settings (`sudo supermodel install --project "$PWD"`), the modeler-only commands need your own terminal, and the holdout is encrypted with a passphrase you type. `supermodel freeze` in your terminal shows each suggestion to accept or edit, freezes, asks for the passphrase and asks for sudo once to install the guards and pin.

`supermodel freeze --check` runs every freeze check and writes nothing, in either mode.

## Project docs

`docs/plans/` holds plans for upcoming work, one Markdown file per topic. `docs/notes/` holds notes worth keeping across sessions: data quirks, gotchas, how-tos and references. The agent reads both when resuming work and keeps plan status current. Scores stay in `experiments/`, decisions in `memory/decisions.md`, and the automatic daily session log in `memory/sessions/`.

## Model experiments

For a new model, start with `supermodel new-experiment "<hypothesis>" --expected "<effect>"`. Its experiment folder records the hypothesis and a `protocol.yaml` snapshot of the dataset and planned evaluation. Register the implementation in `modeling/` and reference it in that experiment's config. Run `supermodel backtest E###` for development or `supermodel run E###` for frozen evaluation. Each completed backtest links its actual methodology and score back to the experiment.

## Forecasting

For a forecast made after each period closes, set `split.horizon` (for example `"1d"`) with a time split. Each validation window is then scored with rolling origins: the runner cuts it into horizon-long blocks and forecasts each block with `predict(X, meta, history=...)`, where `history` holds every actual from before that block's origin, and nothing later. `supermodel promote` scores the holdout the same way, sending each holdout actual only after the rows it precedes have been forecast. Without `horizon`, the whole window is forecast from the end of training. Projects frozen before this change keep their frozen `eval/` and need a re-scaffolded `eval/` before freeze to use it.

## Project dependencies

`supermodel init` creates a `.venv` in the project with supermodel, marimo, ipykernel and the declared dependencies. Inside the project, `supermodel` switches to that environment by itself, so runs, backtests and notebooks share it and nothing needs activating. Open a notebook with `supermodel notebook eda/<file>.py`; VS Code and Jupyter pick up `.venv` automatically. `supermodel env` creates or repairs it (re-run it after adding dependencies). List any extra packages the model code needs in `supermodel.yaml`:

```yaml
dependencies:
  - torch>=2.3
```

`supermodel run`, `backtest`, `crown` and `promote` refuse when a declared package is missing and print the install command. `supermodel deps` does the same check without running anything. Re-run that command after reinstalling the tool.

## Inference

After crowning a supervised experiment, score new rows with `supermodel predict --data new_rows.csv --out predictions.csv`. The command loads the fitted pipeline from `champion/model/`. CSV and Parquet files are supported. Supply the features listed in `champion/model/meta.json`. For a rolling-origin forecaster, add `--history actuals.csv`: the rows whose target is known when the forecast is made.

## Evaluation reviews

Ask your agent to “run a backtest”, or use `supermodel backtest`. It uses the latest successful backtest strategy, starting with the project's inferred evaluation settings on the first run. You can run it before freezing. Each run saves its methodology, selected dev rows or cases, scores, and a Markdown report under `experiments/backtests/`.

Use `supermodel backtest --history` to list strategies. For example, `supermodel backtest E002 --set '{"split":{"n_folds":3}}' --reason "Compare three validation windows"` updates the fold count for a supervised project. Use `supermodel backtest --strategy ID` to restore an older methodology as the default after a successful run. Official champion selection and private holdout promotion retain their existing evaluation contract. `supermodel status` (and `memory/state.md`) summarize backtests as unofficial, comparing runs only within the latest strategy because different strategies score different splits.

To save an evaluation review, run `supermodel report E002 --title "Baseline comparison" --decision "Keep the baseline" --interpretation "..." --next-step "..."`. Each review has its own folder under `memory/reports/` with a readable `report.md` and a versioned `scores.json`. The baseline and current champion are included automatically. Use `--promotion` to include the recorded aggregate holdout result. To rerun an experiment later, retain its project Git history, frozen data and original software environment alongside the review.

Regenerate the Markdown with `supermodel report --from-json path/to/scores.json`.

## Notebooks

EDA notebooks are [marimo](https://marimo.io) `.py` files in `eda/`. `supermodel eda "<question>"` writes one, runs it, and renders `eda/<name>.html` next to it: open that file in a browser, no server to start. After editing a notebook, `supermodel eda --render eda/<name>.py` refreshes its page; `marimo edit eda/<name>.py` opens it interactively. The overview notebook is rendered when the project is configured.

## Develop

For a worked ablation study, run `.venv/bin/python -m pytest -q supermodel/tests/test_ablation_workflow.py`. It trains a linear baseline on synthetic data, adds one squared feature, then removes it while keeping the estimator and validation folds fixed. The test recomputes RMSE from saved predictions and checks that removing the feature recovers baseline performance.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e .
.venv/bin/supermodel selftest                                  # test layers 1-4, ~3 min on CPU
SUPERMODEL_UPDATE_SNAPSHOTS=1 .venv/bin/supermodel selftest    # re-record ledger snapshots after an intended change
```
