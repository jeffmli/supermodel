---
description: Start an EDA notebook for a question (dev cases and data.source only)
argument-hint: <question>
---
Question: $ARGUMENTS

Notebooks are marimo .py files. Each one renders to a static .html next to it that the modeler opens in a browser, with no server to start.

1. Run `supermodel eda "$ARGUMENTS"`. It writes eda/YYYY-MM-DD-<slug>.py, runs it, and renders eda/YYYY-MM-DD-<slug>.html.
2. Add cells that answer the question from eval/cases/dev and data.source. Write each cell as a `@app.cell` function, like the existing ones. A cell's last expression is what it shows. Give every variable a unique name across cells, or prefix it with `_` to keep it local to its cell. Never load the sealed cases.
3. Run `supermodel eda --render eda/<file>.py` to execute the notebook and refresh its .html. Fix any failing cell.
4. Summarize the answer in 2-5 lines, link the rendered HTML, and give the exact editable-notebook command printed by Supermodel, including the absolute path under eda/. Show the modeler the "Review ...: where the code lives" block that Supermodel printed, unchanged: a file tree of clickable links to the record, the results and the exact code that ran, with line numbers, so they can check the code and logic. If it is missing, run `supermodel review eda/<file>.py` and show that.
5. If a finding should change what gets tried, append one line to memory/decisions.md. If a routine proves useful, move it into modeling/methods/ as a registered Method with a test.
