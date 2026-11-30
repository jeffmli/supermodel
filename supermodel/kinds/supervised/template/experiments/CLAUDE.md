Create experiments with /new-experiment. One hypothesis each; state the expected effect before running.
config.yaml names a model class, its steps and its estimator, all by registry name; no Python files in this folder.
Change one thing versus the parent where possible, so the delta is attributable.
Never edit ledger.tsv or results.json. After a run, write 2-5 lines in notes.md: what happened and your best guess why.
Prefer the simpler change when results are within noise: set `simplification: true` when a change only removes code or features, and the run card says to prefer it when it lands within noise.
If the new best differs from the champion, say so; the modeler decides whether to crown it.
