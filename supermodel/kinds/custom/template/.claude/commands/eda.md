---
description: Start an EDA notebook for a question (dev cases and data.source only)
argument-hint: <question>
---
Question: $ARGUMENTS

1. Run `supermodel eda "$ARGUMENTS"` to copy eda/_template.ipynb to eda/YYYY-MM-DD-<slug>.ipynb with the question in the first cell.
2. Add cells that answer the question from eval/cases/dev and data.source. Never load eval/cases/holdout.
3. Execute the notebook and summarize the answer in 2-5 lines.
4. If a finding should change what gets tried, append one line to memory/decisions.md. If a routine proves useful, move it into modeling/methods/ as a registered Method with a test.
