Everything that becomes part of a fitted model lives here, in three layers:
- steps/: preprocessing and feature engineering. sklearn transformer contract; learn all state in fit().
- estimators/: individual algorithms. Receive X, y; return predictions.
- model_classes/: families that compose steps + an estimator into one ModelClass.
fit() receives training rows only. Early stopping, thresholds, calibration and stacking use inner splits
of those rows, carved with the project's split policy. Never ask for validation rows.
X holds features only; row_id, group and time columns arrive in meta and are never features.
predict(X, meta, history=None): with split.horizon set, the runner forecasts each window from its origin and passes
`history` (History(X, y, meta): actuals strictly before the origin). An estimator gets it if its predict takes `history`.
Series models set `contract_case = "forecasting"` on the class so the contract test uses series rows and rolling history
instead of tabular data through steps (`contract_config` overrides the experiment config it builds).
Packages beyond supermodel's own go in the `dependencies:` list in supermodel.yaml; `supermodel deps` prints the install command.
To vary preprocessing or the estimator, change the experiment config; don't write a new class.
Write a new model class only when the structure differs (windowing, multi-stage, custom training).
No file paths, file reads, split logic, metrics or ledger writes here. Every new step, estimator or class gets a test.
Run the contract test after any change: python -m pytest modeling/tests -q
