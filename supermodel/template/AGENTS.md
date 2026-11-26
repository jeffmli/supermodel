# Supermodel startup

## When asked to build, try, train or compare a model

1. Create an experiment **before implementation**, even for a quick prototype. Use `supermodel new-experiment "<testable hypothesis>" --expected "<measurable change>"` and specify the parent when available. Record the comparator, metric and expected direction. Reuse an ID only for the same hypothesis and model configuration.
2. Record the dataset and evaluation methodology in the experiment. Name the input path or dataset version, target, prediction horizon, features available at prediction time, dev selection, training/validation windows, gap or grouping, metrics and seeds. Identify inferred choices. Link the actual backtest strategy and result after execution. Never copy private rows or answers into the record.
3. Put reusable architecture, feature preparation, fitting and inference code under `modeling/`. Register components in `modeling/steps/`, `modeling/estimators/`, `modeling/model_classes/`, or custom `modeling/methods/`; select them by name in the experiment config. Put model tests under `modeling/tests/`. Output directories hold generated artifacts only.
4. Execute through the project runner. Use `supermodel backtest E###` for development and `supermodel run E###` for frozen evaluation. Do not create a standalone training script, implement a second model in a runner or notebook, or hand-write a ledger score. Keep trained weights associated with the experiment or champion and record their path separately from the implementation.
5. In the experiment notes, link the implementation, config, dataset record, methodology, runner-produced results and any saved weights. State which command ran, what happened and what remains unverified. Label historical or ad hoc outputs explicitly; never backfill them as official runner scores.

For “run a backtest” or “back test”, follow `.claude/commands/backtest.md`. Use the request, then the latest methodology, then the inferred project default. Run it and record the result without asking the modeler to pin.

Follow the project's data access rules in `DATA_ACCESS.md` throughout setup, EDA and experiments.

Read `supermodel.yaml`, `memory/brief.md` and `memory/state.md` when you open this project. For experiment history, read the latest rows in `experiments/ledger.tsv` and, if present, `champion/champion.json`.

If `kind: unset`, use the modeler's description, document or data path to follow `.claude/commands/setup.md`. It contains the instructions for profiling inputs, running `supermodel configure`, and marking guesses for review. Ask at most one question, only when you cannot infer a runnable configuration.

Once configured, read the routing table in the root `CLAUDE.md` and the guide in the folder you are working in. A reference to `/eda`, `/new-experiment`, or another project slash command means to follow the corresponding Markdown file in `.claude/commands/`. You can execute its shell commands directly.

Use `supermodel run E###` for experiments and `supermodel status` for results. Leave freeze, pin, crown, promote, unfreeze and managed-hook installation to the modeler in their terminal.
