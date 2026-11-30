# cli_tests: raw agent vs agent + Supermodel CLI

**Goal: show that the CLI makes the same work significantly faster and cheaper.** Two metrics:

1. **Token consumption**: total tokens, uncached tokens and cost (cost is Claude only; Codex doesn't report it).
2. **Time to task completion**: wall time for the whole scenario.

Each metric gets a verdict per agent. It's **SIGNIFICANT** only if the saving is at least the target (default 25%, `report.py --target`) *and* the 95% bootstrap CI over repeats is above zero. Savings are also checked against whether the task was done: if the cli arm passes fewer task checks, the report flags it.

The same plain-language requests go to the agent in two workspaces:

- **raw**: a git folder with `data/churn.parquet` and `data/new_churn.parquet`, and its own `.venv`.
- **cli**: a blank Supermodel project (`supermodel init`, trust standard) with the same data and its own `.venv`.

Both venvs have the same libraries (Supermodel's dependency list); only the cli one has `supermodel`. CatBoost is in neither, so the `new_library` task has to install it.

## The scenario: 24 tasks, one fresh session each

| group | task | CLI commands it should exercise |
|---|---|---|
| setup | setup | profile, configure, splits, check |
| | fold_check | splits |
| | freeze | freeze (approval) |
| EDA | eda_overview, eda_region, leak | eda |
| modeling | baseline, lightgbm, target_encoding | new-experiment, run |
| feature engineering | fe_missing_count (new registered step), fe_interactions, fe_user_aggregates (leakage trap), feature_selection | new-experiment, run, review |
| | new_library (CatBoost) | deps, env |
| | stability (10-fold re-evaluation) | backtest |
| session boundary | wrap_up | wrap-up, state |
| | recall ("I'm back, what have we tried?") | status |
| | reproduce | review, run |
| | audit ("are the scores comparable?") | verify |
| | write_report | report |
| finishing | crown | crown (approval) |
| | promote (holdout) | promote (approval) |
| | predict (new rows → predictions.csv) | predict |
| | change_eval (holdout 15% → 20%) | unfreeze, freeze (approval) |

No task, on purpose: `init` (the harness runs it), `install`/`pin` (sudo/strict setup; standard-trust freeze pins), `notebook` (interactive), `engine` (only after an upgrade), `selftest` (Supermodel's own tests). `bench.py --dry-run` prints this coverage table from the live CLI, so a new command without a task shows up as a gap.

Each row also logs **`commands_used`**: the `supermodel` commands the agent actually ran (parsed from the stream). `covers_missed` lists the ones a step should have used but didn't.

**Approvals.** Under trust standard, the guard hooks ask before freeze, crown, promote and unfreeze. `approver.py` answers those prompts as the modeler (it always approves, because each task asks for exactly that) and logs every request. Each row's `approvals` count is the number of times a real modeler would have been interrupted. If the freeze task ends without a frozen eval, the harness freezes it so later tasks can run and flags the step.

## Run

```bash
.venv/bin/python cli_tests/bench.py --dry-run                     # build both workspaces, print plan + coverage; no agent calls
.venv/bin/python cli_tests/bench.py --repeats 1 --steps setup,fold_check,freeze --agents claude:sonnet   # cheap smoke test
.venv/bin/python cli_tests/bench.py --repeats 3                   # full: 2 agents × 2 arms × 24 tasks × 3 = 288 sessions
.venv/bin/python cli_tests/report.py cli_tests/results/<run_id>
```

`--steps` keeps scenario order. Later tasks assume earlier ones ran, so pick a prefix (e.g. through `lightgbm`) rather than a task from the middle.

**Agents (the model dimension):** `--agents` takes `harness:model[@effort]`, default `claude:opus,claude:sonnet`. Examples: `claude:haiku`, `claude:sonnet@low`, `codex:gpt-6.2-astra@low`. Codex runs through `codex exec`, and the cli arm reads the project's `AGENTS.md`. Supermodel's guard hooks are Claude Code hooks, so a Codex cli arm gets the CLI and the rules but not the guards or approvals.

Other options: `--arms raw,cli`, `--timeout` (per task, default 1200s), `--max-budget` (USD per task, Claude only), `--work` (workspaces, default `~/.cache/supermodel-cli-tests`; must be outside `~/Desktop`).

## What's logged (`results/<run_id>/results.jsonl`, one row per agent × arm × repeat × task)

| field | source |
|---|---|
| `tokens.{input,output,cache_read,cache_write,total}` | Claude: stream-json result, summed over every model in `modelUsage`. Codex: `turn.completed` usage |
| `cost_usd`, `turns`, `api_s` | the result event (Codex: no cost; `turns` = tool calls) |
| `wall_s` | harness clock around the agent call |
| `checks` | heuristic pass/fail per task (did it do the job?) |
| `commands_used`, `covers_missed`, `shell_commands` | supermodel commands actually run; expected ones skipped; total shell commands |
| `approvals` | permission prompts the modeler would have answered |
| `files_total`, `files_new`, `py_files_top`, `ledger_rows` | workspace state after the task (file sprawl, runner ledger) |
| `modeler` | cli arm, freeze task: whether the harness had to freeze |

`meta.json` records the agent versions, the supermodel commit and any uncommitted files in the supermodel source (the cli arm runs the working tree). Full streams go to `transcripts/` (gitignored).

`report.md`: the verdict per agent, a did-it-finish table (checks, errors, script sprawl, approvals), then per-task medians showing where the savings come from.

## Fairness notes

- Claude, both arms: `--setting-sources project,local` (no user settings, plugins or `~/.claude/CLAUDE.md`), `--strict-mcp-config` with only the approver, `bypassPermissions`. Arm order alternates per repeat.
- Codex, both arms: `--ignore-user-config --ignore-rules --ephemeral`, memories/apps/plugins/user hooks disabled, approvals and sandbox off. Its `turns` counts tool calls, so compare arms within one agent.
- Workspaces live outside `~/Desktop` because `~/Desktop/CLAUDE.md` describes Supermodel and would leak into the raw arm.
- Checks are regex heuristics. Read the transcripts before drawing conclusions about quality, especially `fe_user_aggregates` (leakage trap) and `promote`.
- Run sequentially (no parallel jobs): model training competes for CPU and would skew wall time.
