---
description: Start a Supermodel project — intake interview, schema profile, brief, scaffold
argument-hint: [what you want to predict]
---
The modeler wants to start a Supermodel project: $ARGUMENTS

If supermodel.yaml already exists here, stop and offer /brief instead.

1. Intake interview — ONE question at a time, plain language, with an example answer for each. Multiple choice where options are known (task type; does an entity repeat). "Not sure" becomes an open question, never a guess. Topics, in order:
   Purpose · Prediction moment (entity, moment, future window) · Target (definition, when recorded) · Task type (classification / regression / ranking / forecasting / custom) · Data (where, how collected, what is one row) · Structure (does an entity repeat? does time order matter?) · Cost of errors · Current approach and the bar to beat · Constraints (interpretability, latency, retraining, fairness, regulation) · Known risks (columns created after the prediction moment or derived from the target) · Context (docs, dashboards, prior work).
2. After the data questions, run `supermodel profile <data path> --target <target>` (schema only: columns, types, row count, ID uniqueness, repeated entities, time range). Ask follow-ups about anything surprising ("user_id repeats ~10× per user; is each row a different month?"). Do not look at target relationships before freeze.
3. Read the brief back as a summary (under 60 lines) and ask the modeler to confirm or correct it.
4. After confirmation, write the brief to a temp file and the answers to a JSON file (keys: purpose, prediction_moment, target_definition, data, structure, cost_of_errors, current_approach, constraints, known_risks, context), then run:
   `supermodel init --data <path> --task <type> --target <col> [--entity-col <repeating id>] [--time-col <col>] [--query-col <col>] [--series-col <col>] --brief <brief.md> --answers <answers.json>`
5. Explain each suggested split, holdout and metric in one line. Tell the modeler they own these: accept or edit them in supermodel.yaml and delete each `# suggested:` marker; freeze refuses while any remain.
6. Print the install/freeze/pin steps the init command printed, for the modeler to run in their own terminal.
