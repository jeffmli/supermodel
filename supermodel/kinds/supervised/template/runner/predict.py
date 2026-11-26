"""Load a saved model class and predict on raw rows.

    python runner/predict.py --model champion/model --data new_rows.parquet --out preds.parquet
    python runner/predict.py --model champion/model --stdin        # parquet in, parquet out
    python runner/predict.py --model champion/model --data rows.csv --history actuals.csv --target sales

Rows without a row_id get one assigned, returned with the predictions.

--history gives a forecasting model the actuals known when the forecast is made (rows
with the target filled in), as rolling-origin evaluation does. --stream is the rolling
protocol `supermodel promote` uses: repeated (new history rows, rows to forecast) frames
in, one prediction frame out per request, so no actual is sent before the rows it
follows have been forecast.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from supermodel.project_imports import project_on_path

project_on_path(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _load_model(model_dir):
    from modeling import registry
    from modeling.base import ModelClass
    registry.load_all()
    return ModelClass.load(model_dir)


def _indexed(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df[cols].copy()
    out.index = pd.Index(df["row_id"].to_numpy(), name="row_id")
    return out


def _with_row_ids(df: pd.DataFrame, start: int = 0) -> pd.DataFrame:
    df = df.copy()
    if "row_id" not in df.columns:
        df.insert(0, "row_id", np.arange(start, start + len(df), dtype=np.int64))
    return df


def _meta_keep(df, meta_cols):
    return ["row_id"] + [c for c in (meta_cols or []) if c in df.columns and c != "row_id"]


def make_history(model, hist: pd.DataFrame, target: str, meta_cols: list[str] | None):
    from modeling.base import History
    if target not in hist.columns:
        raise ValueError(f"history rows need the target column '{target}'")
    y = _indexed(hist, [target])[target]
    return History(_indexed(hist, model.feature_columns_), y, _indexed(hist, _meta_keep(hist, meta_cols)))


def predict_frame(model_dir, df: pd.DataFrame, meta_cols: list[str] | None = None, history: pd.DataFrame | None = None,
                  target: str | None = None, model=None) -> pd.DataFrame:
    from runner.data import prediction_frame
    model = model if model is not None else _load_model(model_dir)
    df = _with_row_ids(df)
    X = _indexed(df, model.feature_columns_)
    meta = _indexed(df, _meta_keep(df, meta_cols))
    hist = None
    if history is not None:
        hist = make_history(model, _with_row_ids(history, start=int(df["row_id"].max()) + 1 if len(df) else 0),
                            target, meta_cols)
    return prediction_frame(model, X, meta, model.task_type, history=hist)


def _read_frame(stream):
    head = stream.read(8)
    if len(head) < 8:
        return None
    n = int.from_bytes(head, "big")
    return pd.read_parquet(io.BytesIO(stream.read(n)))


def _write_frame(stream, df: pd.DataFrame):
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    data = buf.getvalue()
    stream.write(len(data).to_bytes(8, "big") + data)
    stream.flush()


def stream(model_dir, meta_cols: list[str], target: str, inp=None, out=None) -> int:
    """Rolling-origin protocol: read (new history rows, rows to forecast) pairs until EOF,
    answering each with its predictions before the next pair is read."""
    inp = inp or sys.stdin.buffer
    if out is None:
        out = sys.stdout.buffer
        sys.stdout = sys.stderr  # model code that prints must not corrupt the protocol
    model = _load_model(model_dir)
    seen = None
    while True:
        new = _read_frame(inp)
        if new is None:
            return 0
        rows = _read_frame(inp)
        seen = new if seen is None else pd.concat([seen, new], ignore_index=True)
        _write_frame(out, predict_frame(model_dir, rows, meta_cols, history=seen, target=target, model=model))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data")
    ap.add_argument("--out")
    ap.add_argument("--stdin", action="store_true")
    ap.add_argument("--meta-cols", default="")
    ap.add_argument("--history", help="actuals known at forecast time (CSV or Parquet, with the target column)")
    ap.add_argument("--target", help="target column name in --history / --stream history rows")
    ap.add_argument("--stream", action="store_true", help="rolling-origin protocol used by supermodel promote")
    a = ap.parse_args(argv)
    meta_cols = [c for c in a.meta_cols.split(",") if c]
    if (a.history or a.stream) and not a.target:
        ap.error("--history and --stream need --target")
    if a.stream:
        return stream(a.model, meta_cols, a.target)
    history = None
    if a.history:
        h = str(a.history)
        history = pd.read_parquet(h) if h.endswith(".parquet") else pd.read_csv(h)
    if a.stdin:
        df = pd.read_parquet(io.BytesIO(sys.stdin.buffer.read()))
        out = predict_frame(a.model, df, meta_cols, history=history, target=a.target)
        buf = io.BytesIO()
        out.to_parquet(buf, index=False)
        sys.stdout.buffer.write(buf.getvalue())
        return 0
    p = str(a.data)
    df = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
    out = predict_frame(a.model, df, meta_cols, history=history, target=a.target)
    if a.out:
        out.to_parquet(a.out, index=False) if a.out.endswith(".parquet") else out.to_csv(a.out, index=False)
    else:
        print(out.to_csv(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
