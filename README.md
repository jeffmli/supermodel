# Supermodel

Train and evaluate any ML model by talking to Claude Code, with results you can trust without checking each step: frozen, hashed splits and scoring; preprocessing and early stopping that only ever see training rows; a ledger written by the runner, not the agent; and guards pinned outside the agent's reach.

It's a repo scaffold plus a Claude Code skill. See [`docs/spec.md`](docs/spec.md) for the design and [`SKILL.md`](SKILL.md) for how Claude uses it.

## Install
```bash
pip install git+https://github.com/jeffmli/supermodel.git
cp commands/init-project.md ~/.claude/commands/   # the /init-project slash command
```
Then open Claude Code in a folder with your data and say what you want to predict. After the intake interview scaffolds the project, run `sudo supermodel install --project "$PWD"` once to install the managed settings and root-owned hooks.

## Develop
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e .
.venv/bin/supermodel selftest                                  # test layers 1-4, ~3 min on CPU
SUPERMODEL_UPDATE_SNAPSHOTS=1 .venv/bin/supermodel selftest    # re-record ledger snapshots after an intended change
```
