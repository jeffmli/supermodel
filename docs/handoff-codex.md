# Handoff: Supermodel (2026-11-25)

## What this is
Supermodel is a Python scaffold and engine that lets a modeler run trustworthy experiments by talking to Claude Code. Trust comes from four mechanisms:
- a frozen, hash-pinned evaluator
- a ledger written only by the runner
- root-owned guards, plus a pin file outside the repo
- one modeler-crowned champion

Read first: `README.md`, `SKILL.md`, and `docs/spec.md` (build spec). The kinds design lives in `docs/superpowers/specs/2026-11-25-project-kinds-design.md`; its plan is `docs/superpowers/plans/2026-11-25-project-kinds.md`.

## Repo state
| Where | Branch | State |
|---|---|---|
| `/Users/jeffli/Desktop/supermodel` | `main` | Has the merged "project kinds" work (head `52e9159`). **Uncommitted user edits** are in `.gitignore` and `supermodel/template/.gitignore`, and `examples/` is untracked. Don't discard them. Not pushed to `origin`. |
| `/Users/jeffli/Desktop/supermodel-eda` | `feat/scaffold-marimo` | One commit on top of main (`65e0b9f`). Not merged. Full suite: **342 passed**. |
| `/Users/jeffli/Desktop/supermodel-kinds` | `feat/project-kinds` | Already merged into main. Safe to remove: `git worktree remove ../supermodel-kinds && git branch -d feat/project-kinds`. |

Each worktree has its own `.venv` (uv, Python 3.12). Run tests with `.venv/bin/supermodel selftest`, about 5 minutes. Ledger snapshots must reproduce *without* `SUPERMODEL_UPDATE_SNAPSHOTS=1`.

## What was built
**On main: project kinds.** A `kind:` key in `supermodel.yaml` selects the kind:
- `supervised` is the original tabular ML behaviour. A missing `kind:` key means supervised, so older pins still verify.
- `custom` means a modeler-written `Method` (in `modeling/methods/`) plus a frozen `eval/evaluate.py`:
  - Cases live in `eval/cases/<split>/inputs/` (the only thing a method sees) and `answers/` (evaluator only).
  - An optional holdout is encrypted at freeze into `eval/cases/holdout.tar.age`.
  - Promote runs only the crowned code.

Layout:
- Engine: `supermodel/kinds/{base.py, supervised/, custom/}`.
- Project template: a core in `supermodel/template/`, plus a per-kind overlay in `supermodel/kinds/<kind>/template/`.
- Seam: a pinned project-side `runner/kind.py` (`produce`, `score`, `model_name`).
- Setup has two steps and no interview: `supermodel init` creates a blank project (`kind: unset`), then the `/setup` command runs `supermodel configure --kind ...`.

Trust fixes made along the way:
- Everything under `runner/` is hashed, including symlinks.
- Each process gets its own bytecode-cache prefix.
- The project root goes *last* on `sys.path`, scoring dependencies are imported before the worker runs, and stray-file checks run after it.
- The pin is verified again after the crown/promote hooks run.
- Sudo re-pin runs with `-I` and `cwd=/`.

**On `feat/scaffold-marimo`** (from this round of user feedback):
- `supermodel init` creates the whole skeleton: `data/ eda/ eval/ modeling/ experiments/ champion/ memory/ runner/`, each with a kind-neutral `CLAUDE.md`. The kind's overlay replaces those guides on configure.
- EDA notebooks are **marimo `.py`** files:
  - `supermodel eda "<q>"` writes `eda/<date>-<slug>.py`, runs it, and renders `eda/<name>.html` (gitignored) to open in a browser without a server.
  - `supermodel eda --render <nb.py>` refreshes the page.
  - The overview notebook is rendered on configure (best effort).
  - The leak check reads the notebook's stdout (`LEAK_FLAGS: ...`).
  - Code is in `supermodel/eda.py` (`notebook_source`, `write_notebook`, `write_generic_notebook`, `new_eda`, `render`, `run_notebook`).
- `supermodel init` installs `/init-project` into `~/.claude/commands` when it's missing. It honours `CLAUDE_CONFIG_DIR`, and tests point that at a temp dir. The source moved to `supermodel/user_commands/init-project.md`.
- New `supermodel run E###` runs `runner/run.py` with the CLI's own interpreter, so it works from a global tool install.
- Dependencies: added `marimo>=0.26` and `xgboost>=2.0`; removed `nbformat`, `nbclient` and `ipykernel`. Every third-party import in `supermodel/` is now in `pyproject.toml`.

## Next steps (in order)
1. **Merge `feat/scaffold-marimo` into main.**
   - Main has uncommitted edits to `supermodel/template/.gitignore`, and the branch also edits that file (it replaced `.ipynb_checkpoints/` with `__marimo__/` and `eda/*.html`).
   - Stash, merge, pop, and keep both sides. The user's three lines are `.sandbox-anchor/`, `sandbox.env` and `.claude/settings.local.json`.
   - Run the full suite on the merged main.
2. **Put the CLI on PATH** (the user approved this): `uv tool install --editable /Users/jeffli/Desktop/supermodel --with-executables-from marimo`. Then check that `which supermodel marimo` resolves and that `supermodel init` works in a fresh folder.
3. **Close the known open trust gap**, ideally before relying on results.
   - The gap: a gitignored compiled `ROOT/<name>.pyc` can still run inside `runner/run.py` (which writes the ledger) and inside both promote paths. The project root is still on `sys.path` (last), and the stray-file check can't see gitignored files.
   - A real trigger: pyarrow lazily imports the top-level name `substrait`.
   - Fix: take the project root off `sys.path` in trusted processes, and use a small meta-path finder that resolves only the top-level packages `runner`, `eval` and `modeling` from the root. Also kill the worker's process group on normal exit (it's only killed on timeout today).
   - Add regression tests: `ROOT/substrait.pyc` must never execute in a supervised `supermodel run`, or in supervised or custom promote.
   - The reviewer's proof of concept is in the reviewer's scratch directory (`drive_pyc.py`). It may be gone; it's easy to recreate.
4. Optional cleanup: remove the `supermodel-kinds` worktree and branch (see the table above).

## Parked minors (fine to leave)
- `check_promote` ignores gitignored `.pyc`/`.so` files in `modeling/`.
- `grep -r` over `champion/` isn't blocked by the Bash guard.
- `python -m supermodel.cli` run from a project root puts the root first on the path during startup. The console script doesn't.
- The Bash guard in custom projects blocks any command containing the word "holdout". This is deliberate, and costs some usability.

## Conventions the user cares about
- **No setup interviews.** Infer from context, mark guesses with `# suggested: <reason>` (freeze refuses while any remain), and ask at most one question, only when nothing runnable is possible.
- Keep supervised behaviour and snapshots unchanged. Core modules must not contain `if kind == ...`; behaviour goes through `kinds.for_config(cfg)` and the per-kind hooks.
- Commits end with a `Co-Authored-By:` line for the agent that made them. Don't push to `origin` unless asked.
