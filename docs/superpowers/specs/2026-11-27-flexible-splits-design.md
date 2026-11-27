# Flexible splits, strict leakage checks

Status: implemented (phases 1-5 below). Supersedes the fixed policy table in `docs/spec.md` (Split policy), which now describes the legacy keys.

## Core idea

Folds can be built many ways; every fold set passes the same checks before freeze. That is what makes it safe to allow any splitter, including a project-written one.

## One fold model

Every split, whatever built it, becomes a list of folds. Each fold names the dev rows that train and the dev rows that validate. It is stored as `eval/splits/folds.parquet` (`row_id` plus one int8 column per fold: 0 unused, 1 train, 2 validate) next to `folds.json` (labels, status, ranges, horizon). The runner trains and predicts from that table only, and the evaluator scores (row_id, fold) pairs from it, so a row may validate in several folds (repeated CV). `dev.parquet` keeps a `fold` column (first validation fold, -1 for none) for summaries and for runners frozen before this change.

## Blocks: one way to describe groups of rows

Used by the folds (`split.folds`) and the holdout (`holdout.by`).

| `by` | Rows in a block | Parameters |
|---|---|---|
| `window` | a fixed calendar length along `order_by` | `size: 364d` |
| `rows` | a row count or a fraction of rows, never splitting one `order_by` value | `size: 5000` or `size: 0.15` |
| `period` | one or more values of an ordered column (season, fiscal quarter, school term) | `column`, `size` (periods per block, default 1) |
| `cutoffs` | explicit boundaries: block i runs from cutoff i to cutoff i+1 (the last to the end) | `cutoffs: [2023-09-01, ...]` |
| `group` | whole entities, k-fold over groups | `column` |
| `random` | random k-fold (stratified with `stratify`) | |
| `column` | one block per value of an external fold column | `column` |
| `custom` | a project function in `eval/` (frozen with it) returning folds | `function: module:name` |

## Modifiers (combine with any block type)

- `order_by: <col>`: train only on the past. Each fold trains on rows ordered before its first validation row, minus the gap. With `train_on: both` the fold trains on both sides with the gap purged around the validation range (purged k-fold).
- `keep_apart: <col>`: no entity in both train and validation of a fold (and, with a group or keep_apart holdout, in both dev and holdout). Training rows of entities that validate in the fold are dropped.
- `gap`: a duration (`7d`), `{rows: n}` or `{periods: n}`.
- `train_window`: sliding training window as a duration, `{rows: n}` or `{periods: n}`; absent means expanding.
- `stratify: <col>` (or `true` for the target) and `repeats: n` for unordered blocks.
- `n_folds`: how many validation blocks (for ordered blocks: the most recent n). `min_train`: shortest allowed training history (duration or `{rows: n}`).

These cover time + unseen entities (`order_by` + `keep_apart`), purged folds (`random` + `order_by` + `train_on: both` + `gap`), and expanding CV over external folds (`column` + `order_by`).

## Degenerate folds are a choice

`on_degenerate: error | drop | merge` (default `error`). A fold is degenerate when its train or validation side is empty or its training history is shorter than `min_train`. `drop` removes it; `merge` folds its validation rows into the next newer block (ordered) or the next block (unordered) and rebuilds, which fixes empty or thin validation blocks (an offseason window). Merging never adds training history, so a training-side problem is dropped even under `merge`. The fold table always shows each fold's status (`ok`, `dropped: <why>`, `merged into <block>: <why>`). A training side missing a class (classification) is a warning in the fold table, not a refusal.

## The checks (same for every fold set)

1. Train and validation rows of a fold are disjoint dev rows; no fold touches the holdout.
2. With `order_by` and `train_on: past`: every training row is more than the gap before the fold's first validation row (in duration, rows or periods as the gap is given); dev ends more than the gap before the holdout starts.
3. With `train_on: both`: no training row is within the gap of the fold's validation range.
4. With `keep_apart`: no entity in both train and validation of any fold, and none in both dev and holdout (an ordered holdout drops the holdout entities' earlier rows from dev).
5. Every fold is non-degenerate, or handled by `on_degenerate`.
6. A `custom` function's output goes through 1-5 like any other; a leaky one is rejected with the fold and rule it broke.

## Suggestions from the data's shape

`supermodel splits --suggest` (and `/setup`) looks at the data's shape: ordered columns and their cadence, gaps in time (seasonality, offseasons), low-cardinality ordered columns (seasons, terms), repeated entities, class balance. It proposes split configs, builds each one against the data, runs the checks, and shows only those that pass, with their fold tables.

## Preview, errors, freeze loop, drift

- `supermodel splits [--set '<yaml>']` builds the folds and prints the fold table (sizes, ranges, class balance, status) without freezing. The agent iterates with it; freeze shows the same table.
- Every refusal names the field, the fold and a fix ("fold 0 has no earlier rows: lower n_folds to 2 or use size 0.1").
- Freeze keeps its accept / edit / abort loop.
- Drift: freeze records the source's row count, columns and order range; `supermodel status` and `supermodel splits` warn when `data.source` no longer matches (new rows past the frozen range, changed columns).

## Old keys still work

`split.policy` (`random`, `stratified`, `group`, `stratified_group`, `time`, `predefined`) with `val_window`, `val_size`, `period_col`, `scheme`, `min_train`, `fold_col`, and `holdout.method` (`random`, `stratified`, `group`, `stratified_group`, `last_window` with `window`, `frac`, `n_rows`, `periods`) are mapped onto blocks and modifiers by `normalize()` in `eval/build_splits.py`. Frozen projects keep their own copies of `eval/` and `runner/`, so they keep running unchanged; freeze updates unedited copies before a new freeze.

## Tests

Nine dataset shapes, each built through the checks: continuous daily data, seasonal blocks with an offseason, irregular events, a panel (entities over time), cross-sectional groups, rare-class classification, i.i.d. rows, external folds, and a deliberately leaky custom splitter that must be rejected.

## Implementation order

1. Fold model and checks (`build_splits.py`: blocks to folds, membership table, checks).
2. Runner and evaluator read the membership table (repeated CV scored per (row_id, fold)).
3. Config: new keys, defaults, legacy mapping.
4. Degenerate handling, actionable errors, fold-table preview (`supermodel splits`).
5. Suggestions and drift warnings; tests across the nine shapes.
