---
description: Configure this project from whatever context the modeler gives (infers everything, one summary)
argument-hint: [a sentence, a doc path or a data path]
---
The modeler gave this context: $ARGUMENTS

Configure the project from it. Do not interview the modeler. Infer, configure, then report once.

1. Read the context: the text, any doc or path it names, and memory/brief.md if it exists. Profile each data file with `supermodel profile <path> [--target <col>]`. The profile is schema only; do not look at target relationships.
2. Infer the kind and every value.
   - `supervised`: predicting a column from rows of data. Infer task (classification, regression, ranking, forecasting), target, and entity, time, query and series columns.
   - `custom`: anything else with a score you can compute (allocation, optimization, simulation, a pipeline). Infer the primary score name, its direction (`higher` or `lower`), likely checks, and whether holdout cases make sense.
3. Write the brief to a temp file (under 60 lines: purpose, prediction moment or inputs/outputs, target or score, data, structure, cost of errors, current approach, constraints, known risks, and an "Open questions" list for everything you could not infer). Write the answers you did infer to a JSON file. Then run one of:
   - `supermodel configure --kind supervised --data <path> --task <type> --target <col> [--entity-col <c>] [--time-col <c>] [--query-col <c>] [--series-col <c>] [--id-cols <a,b>] --brief <brief.md> --answers <answers.json>`
   - `supermodel configure --kind custom --primary <name> --direction {higher,lower} [--data <path>] --brief <brief.md> --answers <answers.json>`
4. Every guessed pinned value in supermodel.yaml must carry `# suggested: <reason>` (configure adds the marker; make sure the reason is specific). The modeler owns split, holdout, metric and evaluation: you suggest, they accept or edit and delete each marker.
5. For `custom`, draft `eval/evaluate.py` from the context:
   - Use `eval/helpers.py`: `check(name, passed, detail)` and `result(primary, value, std=..., per_unit=..., secondary=..., checks=[...])`. The primary name must match `--primary`.
   - Write each case as two files with the same name: what the method may see in `eval/cases/<split>/inputs/` and what only the evaluator may see (the realised answer) in `eval/cases/<split>/answers/`. Dev cases go in `eval/cases/dev/`. Optional sealed holdout cases go in `eval/cases/holdout/inputs/` and `answers/`; freeze encrypts the whole folder and deletes the plaintext. Write them only if the context justifies a holdout (for example, the most recent period).
   - The evaluator gets the split folder (`cases`) and reads both subfolders. Check `detail` strings are persisted: describe the failure ("3 cases off the goal"), never case data.
   - A failed check makes the run a crash row; on the holdout, a failed check is a counted failed read.
   - NEVER put case data in a check `detail` string. Details are persisted to `champion.json` and `memory/decisions.md`. Use names and counts only.
   - Leave `SUPERMODEL_TODO` on every part you are unsure about. Freeze refuses while any remains.
   - In custom projects the Bash guard blocks any command that mentions "holdout", so do not run commands that name it; write holdout files with the file tools.
   - The method itself goes in `modeling/methods/` as a registered `Method`; it is not part of setup unless the modeler asks.
6. Reply with ONE summary, nothing else first:
   - the kind and why;
   - each guess with its reason, marked as suggested;
   - the open questions (also in memory/brief.md);
   - the modeler's next steps, to run in their own terminal: edit or accept the suggestions and delete each `# suggested:` marker and `SUPERMODEL_TODO`, then `supermodel freeze`, then `sudo supermodel pin --reason "initial freeze"`. If hooks are not installed yet: `sudo supermodel install --project "$PWD"`.

Ask a question only if no runnable configuration is possible (no idea what is being built, no data, no score). Then ask exactly one question and stop.

Re-running /setup before freeze updates the guesses or switches the kind. Follow `configure`'s refusals: switching kind refuses if overlay files were edited or the ledger has rows, unless `--force`, which you use only if the modeler says so. After freeze, `configure` refuses; tell the modeler `sudo supermodel unfreeze --reason "..."` is the only way.
