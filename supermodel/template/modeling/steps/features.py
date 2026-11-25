"""Domain feature steps. Stateless transforms are plain functions (df -> df)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from modeling.registry import register_step


@register_step("log1p", contract_params={"cols": ["n1"]})
def log1p(df, cols: list):
    for c in cols:
        df[c] = np.log1p(df[c].clip(lower=0))
    return df


@register_step("ratio", contract_params={"num": "n0", "den": "n1"})
def ratio(df, num: str, den: str, name: str | None = None):
    d = df[den].replace(0, np.nan)
    df[name or f"{num}_per_{den}"] = df[num] / d
    return df


@register_step("date_parts", contract_params={"col": "d"})
def date_parts(df, col: str, drop: bool = True):
    t = pd.to_datetime(df[col])
    df[f"{col}_year"] = t.dt.year
    df[f"{col}_month"] = t.dt.month
    df[f"{col}_dow"] = t.dt.day_of_week
    if drop:
        df = df.drop(columns=[col])
    return df
