# Data access during experiments

- During supervised setup, use `supermodel profile` for schema and structure. After freeze, use `eval/splits/dev.parquet` for analysis and the runner for experiments. Leave the original full dataset alone, even if its path still works.
- For custom projects, develop against dev cases. Methods receive dev inputs during development; the evaluator owns the answers. Leave selection and preparation of private holdout cases to the modeler.
- Keep holdout rows, labels, case identities and row-level predictions out of analysis, notebooks, logs and chat. Do not reconstruct them from the source, backups, Git history, or by comparing the full data with the dev set. Apply the same rules to scripts, subprocesses and delegated agents.
- Use dev scores to choose features and methods. The modeler runs promotion and supplies any passphrase in their own terminal. If a task seems to require private data, ask for a dev-only sample or an aggregate the modeler approves. If you encounter private rows accidentally, stop that analysis and tell the modeler without repeating the values.
