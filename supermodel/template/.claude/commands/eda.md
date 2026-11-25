---
description: Start an EDA notebook for a question (dev data only; schema-only before freeze)
argument-hint: <question>
---
Question: $ARGUMENTS

1. Run `supermodel eda "$ARGUMENTS"` to copy eda/_template.ipynb to eda/YYYY-MM-DD-<slug>.ipynb with the question in the first cell.
2. Add cells that answer the question. Use `from supermodel import eda; ctx = eda.load('..')` — it loads dev rows only after freeze and nothing target-related before freeze. Never load eval/splits/holdout.*.
3. Execute the notebook and summarize the answer in 2-5 lines.
4. If a finding should change what gets modeled, append one line to memory/decisions.md. If a transform proves useful, move it into modeling/steps/ as a registered step with a test.
