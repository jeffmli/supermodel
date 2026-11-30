---
description: Configure this project from whatever context the modeler gives (infers everything, one summary)
argument-hint: [a sentence, a doc path or a data path]
---
The modeler gave this context: $ARGUMENTS

Configure the project from it. Do not interview the modeler. Infer, configure, then report once.

1. Read the context: the text, any doc or path it names, and memory/brief.md if it exists. Profile each data file with `supermodel profile <path> [--target <col>]`. After configure, run `supermodel splits --suggest` (splits proposed from the data's shape, each built and checked) and pick the one that fits the context; preview changes with `supermodel splits --set '<yaml>'`. The profile is schema only; do not look at target relationships.
   Split syntax (supervised): Folds can be made many ways; every fold set passes the same leakage checks before freeze. `split.folds`: window (`size: 364d`), rows (`size: 5000` or `0.15`), period (`column: season`), cutoffs (explicit dates), group, random, column (external folds) or custom (`function: eval.<module>:<fn>`, frozen with eval/). Combine with `order_by` (train only on the past), `keep_apart` (no entity in train and validation), `gap` (`7d`, `{rows: n}`, `{periods: n}`), `train_window` (sliding), `stratify`, `repeats`, `on_degenerate` (error, drop, merge). `holdout.by` takes the same blocks. Legacy `split.policy` keys still work. Preview with `supermodel splits [--set '<yaml>']` (fold table, nothing frozen); `supermodel splits --suggest` proposes splits from the data's shape, each already built and checked. Leave out what has a sensible default.
2. Infer the kind and every value.
   - `supervised`: predicting a column from rows of data. Infer task (classification, regression, ranking, forecasting), target, and entity, time, query and series columns.
   - `custom`: anything else with a score you can compute (allocation, optimization, simulation, a pipeline). Infer the primary score name, its direction (`higher` or `lower`), likely checks, and whether holdout cases make sense.
3. Write the brief to a temp file (under 60 lines: purpose, prediction moment or inputs/outputs, target or score, data, structure, cost of errors, current approach, constraints, known risks, and an "Open questions" list for everything you could not infer). Write the answers you did infer to a JSON file. Then run one of:
   - `supermodel configure --kind supervised --data <path> --task <type> --target <col> [--entity-col <c>] [--time-col <c>] [--query-col <c>] [--series-col <c>] [--id-cols <a,b>] --brief <brief.md> --answers <answers.json>`
   - `supermodel configure --kind custom --primary <name> --direction {higher,lower} [--data <path>] --brief <brief.md> --answers <answers.json>`
4. Every guessed pinned value in supermodel.yaml must carry `# suggested: <reason>` (configure adds the marker; make sure the reason is specific). The modeler owns split, holdout, metric and evaluation: you suggest; they accept or edit each one in chat (you make the edit they ask for) or when `supermodel freeze` shows it.
5. For `custom`, draft `eval/evaluate.py` from the context:
   - Use `eval/helpers.py`: `check(name, passed, detail)` and `result(primary, value, std=..., per_unit=..., secondary=..., checks=[...])`. The primary name must match `--primary`.
   - Prepare dev cases as matching files under `eval/cases/dev/inputs/` and `eval/cases/dev/answers/`. If a holdout is justified, describe the proposed selection rule and ask the modeler to prepare those private pairs under `eval/cases/holdout/inputs/` and `answers/` before freeze. Freeze encrypts the folder and deletes the plaintext.
   - The evaluator gets the split folder (`cases`) and reads both subfolders. Check `detail` strings are persisted: describe the failure ("3 cases off the goal"), never case data.
   - A failed check makes the run a crash row; on the holdout, a failed check is a counted failed read.
   - NEVER put case data in a check `detail` string. Details are persisted to `champion.json` and `memory/decisions.md`. Use names and counts only.
   - Leave `SUPERMODEL_TODO` on every part you are unsure about. Freeze refuses while any remains.
   - Follow `DATA_ACCESS.md` with every tool, including file tools and notebooks.
   - The method itself goes in `modeling/methods/` as a registered `Method`; it is not part of setup unless the modeler asks.
6. Reply with ONE summary, nothing else first:
   - the kind and why;
   - each guess with its reason, marked as suggested;
   - the open questions (also in memory/brief.md);
   - the modeler's next steps: finish any `SUPERMODEL_TODO` and confirm or change the suggestions in chat. Then, with `trust: standard`, they just say "freeze" and you run `supermodel freeze --accept-suggestions` (they approve it in Claude Code); with `trust: strict`, you run `supermodel freeze --check`, fix what it reports, and they run `supermodel freeze` in their own terminal. Freeze shows each `# suggested:` value for them to accept or edit, then pins (with `trust: strict` it also installs the guards if needed, with one sudo prompt). Leave the markers on your own guesses; remove one only when the modeler confirms that value in chat.

Ask a question only if no runnable configuration is possible (no idea what is being built, no data, no score). Then ask exactly one question and stop.

Re-running /setup before freeze updates the guesses or switches the kind. Follow `configure`'s refusals: switching kind refuses if overlay files were edited or the ledger has rows, unless `--force`, which you use only if the modeler says so. After freeze, `configure` refuses; unfreezing is the only way: with `trust: standard` you run `supermodel unfreeze --reason "..."` when the modeler asks (they approve it); with `trust: strict` tell them to run `sudo supermodel unfreeze --reason "..."`.
