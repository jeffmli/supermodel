---
description: Start an EDA notebook for a question (dev data only; schema-only before freeze)
argument-hint: <question>
---
Question: $ARGUMENTS

Notebooks are marimo .py files. Each one renders to a static .html next to it that the modeler opens in a browser, with no server to start.

1. Run `supermodel eda "$ARGUMENTS"`. It writes eda/YYYY-MM-DD-<slug>.py, runs it, and renders eda/YYYY-MM-DD-<slug>.html.
2. Add cells that answer the question. Write each cell as a `@app.cell` function, like the existing ones. A cell's last expression is what it shows, so end with a table or a value rather than calling display(). Use `eda.load(mo.notebook_dir().parent)`: it loads dev rows only after freeze, and nothing target-related before freeze. Never load eval/splits/holdout.*. Give every variable a unique name across cells, or prefix it with `_` to keep it local to its cell.
3. Run `supermodel eda --render eda/<file>.py` to execute the notebook and refresh its .html. Fix any failing cell.
4. Summarize the answer in 2-5 lines, link the rendered HTML, and give the exact editable-notebook command printed by Supermodel, including the absolute path under eda/. Show the modeler the "Review ...: where the code lives" block that Supermodel printed, unchanged: a file tree of clickable links to the record, the results and the exact code that ran, with line numbers, so they can check the code and logic. If it is missing, run `supermodel review eda/<file>.py` and show that.
5. If a finding should change what gets modeled, append one line to memory/decisions.md. If a transform proves useful, move it into modeling/steps/ as a registered step with a test.
