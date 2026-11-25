Exploration notebooks: one marimo notebook (.py) per question, created with /eda.
`supermodel eda "<question>"` writes eda/YYYY-MM-DD-<slug>.py and renders eda/YYYY-MM-DD-<slug>.html next to it.
The modeler opens the .html in a browser, no server needed. `marimo edit <file>.py` works on one interactively.
After editing a notebook, refresh its page with `supermodel eda --render eda/<file>.py`.
Nothing imports from eda/. When a finding should change what we model, add one line to memory/decisions.md.
Until the project's kind is set (/setup), there is nothing to explore yet.
