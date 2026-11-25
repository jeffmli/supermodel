Orchestration only: load splits, build the model class from config, fit per fold on training rows, predict, score, write the ledger.
Call only ModelClass.fit / fit_fixed / predict / predict_proba / save / load.
run.py, ledger.py, kind.py and data.py are pinned. After editing them, runs are blocked until the modeler re-pins.
Log the reason for any change in memory/decisions.md.
