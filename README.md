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

Then, in a new folder, run `/init-project` in Claude Code (or `supermodel init`). It creates the whole project skeleton (`data/`, `eda/`, `eval/`, `modeling/`, `experiments/`, `champion/`, `memory/`, `runner/`) with `kind: unset`; run `sudo supermodel install --project "$PWD"` once to install the managed settings and root-owned hooks. Then tell Claude what you want to build: a sentence, a doc or a data path is enough. Claude runs `/setup`, infers the kind (`supervised` or `custom`) and the configuration, marks every guess `# suggested:`, and replies with one summary. There is no interview. You review the guesses, then `supermodel freeze` and `sudo supermodel pin --reason "initial freeze"`.

## Evaluation reviews

To save an evaluation review, run `supermodel report E002 --title "Baseline comparison" --decision "Keep the baseline" --interpretation "..." --next-step "..."`. Each review has its own folder under `memory/reports/` with a readable `report.md` and a versioned `scores.json`. The baseline and current champion are included automatically. Use `--promotion` to include the recorded aggregate holdout result. To rerun an experiment later, retain its project Git history, frozen data and original software environment alongside the review.

Regenerate the Markdown with `supermodel report --from-json path/to/scores.json`.

## Notebooks

EDA notebooks are [marimo](https://marimo.io) `.py` files in `eda/`. `supermodel eda "<question>"` writes one, runs it, and renders `eda/<name>.html` next to it: open that file in a browser, no server to start. After editing a notebook, `supermodel eda --render eda/<name>.py` refreshes its page; `marimo edit eda/<name>.py` opens it interactively. The overview notebook is rendered when the project is configured.

## Develop
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e .
.venv/bin/supermodel selftest                                  # test layers 1-4, ~3 min on CPU
SUPERMODEL_UPDATE_SNAPSHOTS=1 .venv/bin/supermodel selftest    # re-record ledger snapshots after an intended change
```
