# Supermodel startup

Follow the project's data access rules in `DATA_ACCESS.md` throughout setup, EDA and experiments.

Read `supermodel.yaml`, `memory/brief.md` and `memory/state.md` when you open this project. For experiment history, read the latest rows in `experiments/ledger.tsv` and, if present, `champion/champion.json`.

If `kind: unset`, use the modeler's description, document or data path to follow `.claude/commands/setup.md`. It contains the instructions for profiling inputs, running `supermodel configure`, and marking guesses for review. Ask at most one question, only when you cannot infer a runnable configuration.

Once configured, read the routing table in the root `CLAUDE.md` and the guide in the folder you are working in. A reference to `/eda`, `/new-experiment`, or another project slash command means to follow the corresponding Markdown file in `.claude/commands/`. You can execute its shell commands directly.

Use `supermodel run E###` for experiments and `supermodel status` for results. Leave freeze, pin, crown, promote, unfreeze and managed-hook installation to the modeler in their terminal.
