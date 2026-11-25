"""Load a saved model class and predict on raw rows.

    python runner/predict.py --model champion/model --data new_rows.parquet --out preds.parquet
    python runner/predict.py --model champion/model --stdin        # parquet in, parquet out

Rows without a row_id get one assigned, returned with the predictions.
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


def predict_frame(model_dir, df: pd.DataFrame, meta_cols: list[str] | None = None) -> pd.DataFrame:
    from modeling import registry
    from modeling.base import ModelClass
    from runner.data import prediction_frame
    registry.load_all()
    model = ModelClass.load(model_dir)
    df = df.copy()
    if "row_id" not in df.columns:
        df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    idx = pd.Index(df["row_id"].to_numpy(), name="row_id")
    X = df[model.feature_columns_].copy()
    X.index = idx
    keep = ["row_id"] + [c for c in (meta_cols or []) if c in df.columns and c != "row_id"]
    meta = df[keep].copy()
    meta.index = idx
    return prediction_frame(model, X, meta, model.task_type)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data")
    ap.add_argument("--out")
    ap.add_argument("--stdin", action="store_true")
    ap.add_argument("--meta-cols", default="")
    a = ap.parse_args(argv)
    meta_cols = [c for c in a.meta_cols.split(",") if c]
    if a.stdin:
        df = pd.read_parquet(io.BytesIO(sys.stdin.buffer.read()))
        out = predict_frame(a.model, df, meta_cols)
        buf = io.BytesIO()
        out.to_parquet(buf, index=False)
        sys.stdout.buffer.write(buf.getvalue())
        return 0
    p = str(a.data)
    df = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
    out = predict_frame(a.model, df, meta_cols)
    if a.out:
        out.to_parquet(a.out, index=False) if a.out.endswith(".parquet") else out.to_csv(a.out, index=False)
    else:
        print(out.to_csv(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
