One marimo notebook (.py) per question, created with /eda (`supermodel eda "<question>"`). Each one renders to a .html next to it that the modeler opens in a browser.
After editing a notebook, refresh its page with `supermodel eda --render eda/<file>.py`. `marimo edit eda/<file>.py` works on it interactively.
Look at eval/cases/dev and data.source only. Never load the sealed cases.
Notebooks are disposable. When a finding should change what we try, add one line to memory/decisions.md.
If a routine proves useful, move it into a registered Method in modeling/methods/ with a test.
