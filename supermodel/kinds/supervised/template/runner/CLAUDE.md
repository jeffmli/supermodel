Orchestration only: load splits, build the model class from config, fit per fold on training rows, predict, score, write the ledger.
Call only ModelClass.fit / fit_fixed / predict / predict_proba / save / load.
run.py, ledger.py, kind.py and data.py are pinned. After editing them, runs are blocked until the modeler re-pins.
Avoid editing engine files at all: custom metrics go in eval/custom_metrics.py (`metric.primary: custom:<fn>`), scoring a subset is `metric.filter: "<pandas query>"`, quantile forecasts are `task.quantiles` plus a model `predict_quantiles(X, meta, quantiles)` scored with `pinball@q`. An edited engine file blocks freeze whenever supermodel changes it upstream (`supermodel engine` shows the diff).
Every run checks that it trains on the frozen folds (counts per fold, and no training row at or after a fold's validation start); a mismatch is a crash, never a score.
Log the reason for any change in memory/decisions.md.
