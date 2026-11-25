One marimo notebook (.py) per question, created with /eda (`supermodel eda "<question>"`). Each one renders to a .html next to it that the modeler opens in a browser.
After editing a notebook, refresh its page with `supermodel eda --render eda/<file>.py`. `marimo edit eda/<file>.py` works on it interactively.
Before freeze: schema and structure only. After freeze: dev data only. Never try to load the holdout.
Notebooks are disposable. When a finding should change what we model, add one line to memory/decisions.md.
If a transform proves useful, move it to modeling/steps/ as a registered step with a test.
