"""Synthetic datasets with known truth and planted traps.

The source row order is the row_id order minted by build_splits, so `latent(name)[row_id]`
is each row's true signal: what OracleEstimator predicts from.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

DATASETS = ("synth_classification", "synth_regression", "synth_ranking", "synth_forecasting")


@lru_cache(maxsize=None)
def generate(name: str, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Return (frame, latent truth per source row, info)."""
    fn = {"synth_classification": _classification, "synth_regression": _regression,
          "synth_ranking": _ranking, "synth_forecasting": _forecasting}[name]
    return fn(np.random.default_rng(seed))


def latent(name: str, seed: int = 0) -> np.ndarray:
    return generate(name, seed)[1]


def frame(name: str, seed: int = 0) -> pd.DataFrame:
    return generate(name, seed)[0].copy()


def _classification(rng):
    n, n_users = 5000, 500
    counts = rng.multinomial(n - n_users, np.ones(n_users) / n_users) + 1  # every user has >= 1 row, ~10 on average
    user_id = np.repeat([f"u{i:04d}" for i in range(n_users)], counts)
    S = rng.normal(size=(n, 10))
    N = rng.normal(size=(n, 10))
    beta = rng.uniform(0.4, 1.2, 10) * rng.choice([-1, 1], 10)
    n_regions = 200
    region_effect = rng.normal(0, 0.6, n_regions)
    region_idx = rng.integers(0, n_regions, n)
    user_effect = rng.normal(0, 0.5, n_users)[np.repeat(np.arange(n_users), counts)]
    latent = S @ beta + region_effect[region_idx] + user_effect + rng.logistic(0, 1, n)
    y = (latent > np.quantile(latent, 0.70)).astype(int)  # prior rate 30%
    df = pd.DataFrame({"user_id": user_id})
    for i in range(10):
        df[f"f{i}"] = S[:, i]
    for i in range(10):
        df[f"n{i}"] = N[:, i]
    for c in [f"f{i}" for i in range(10)] + [f"n{i}" for i in range(10)]:
        df.loc[rng.random(n) < 0.05, c] = np.nan  # 5% missing
    df["region"] = [f"r{i:03d}" for i in region_idx]
    df["leak_score"] = y + rng.normal(0, 0.1, n)  # planted leak: the label plus small noise
    df["churned"] = y
    info = {"target": "churned", "task": "classification", "leak": "leak_score", "beta": beta.tolist(),
            "prior": 0.30, "entity": "user_id"}
    return df, latent, info


def _regression(rng):
    n_ent, n_per = 500, 10
    n = n_ent * n_per
    ent = np.repeat(np.arange(n_ent), n_per)
    period = np.tile(np.arange(n_per), n_ent)
    rho = 0.98
    S = np.zeros((n, 10))
    for e in range(n_ent):
        x = rng.normal(size=10)
        for t in range(n_per):
            x = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(size=10) if t else x
            S[e * n_per + t] = x
    beta = rng.uniform(0.5, 1.5, 10) * rng.choice([-1, 1], 10)
    noise_sd = 0.5
    y = S @ beta + 2.0 * np.sin(2 * S[:, 0]) + rng.normal(0, noise_sd, n)
    out = rng.random(n) < 0.01  # outliers in 1% of rows
    y[out] += rng.choice([-1, 1], out.sum()) * 8 * y.std()
    df = pd.DataFrame({"entity_id": [f"e{i:04d}" for i in ent], "period": period})
    for i in range(10):
        df[f"f{i}"] = S[:, i]
    lag = pd.Series(y).groupby(ent).shift(1)
    df["y_lag1"] = lag.to_numpy()  # planted trap: a lagged copy of the target
    df["y"] = y
    info = {"target": "y", "task": "regression", "leak": "y_lag1", "beta": beta.tolist(), "noise_sd": noise_sd,
            "entity": "entity_id"}
    return df, y.copy(), info


def _ranking(rng):
    n_q, per_q, n_items = 300, 20, 1500
    item_feats = rng.normal(size=(n_items, 5))
    w = np.array([1.0, -0.7, 0.5, 0.3, 0.0])
    rows = []
    for q in range(n_q):
        qf = rng.normal(size=2)
        items = rng.choice(n_items, per_q, replace=False)  # items repeat across queries
        for it in items:
            rows.append((q, it, qf[0], qf[1]))
    q, it, q0, q1 = map(np.array, zip(*rows))
    I = item_feats[it]
    score = I @ w + 0.5 * q0 * I[:, 0] + rng.normal(0, 0.3, len(q))
    rel = np.zeros(len(q), dtype=int)
    for qq in range(n_q):
        m = np.flatnonzero(q == qq)
        order = m[np.argsort(-score[m], kind="mergesort")]
        rel[order[:2]] = 3
        rel[order[2:5]] = 2
        rel[order[5:10]] = 1
    df = pd.DataFrame({"query_id": [f"q{v:03d}" for v in q], "item_id": [f"i{v:04d}" for v in it],
                       "q0": q0, "q1": q1})
    for i in range(5):
        df[f"i{i}"] = I[:, i]
    df["relevance"] = rel
    info = {"target": "relevance", "task": "ranking", "leak": None, "w": w.tolist(), "query": "query_id"}
    return df, score, info


def _forecasting(rng):
    n_s, n_days = 50, 365 * 3
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D")
    parts, lat = [], []
    for s in range(n_s):
        level, slope = rng.uniform(50, 150), rng.uniform(-5, 15)
        amp, phase = rng.uniform(3, 10), rng.uniform(0, 2 * np.pi)
        t = np.arange(n_days)
        y = level + slope * t / 365 + amp * np.sin(2 * np.pi * dates.day_of_week.to_numpy() / 7 + phase) \
            + rng.normal(0, 2.0, n_days)
        fut = pd.Series(y[::-1]).rolling(7, min_periods=7).mean().shift(1).to_numpy()[::-1]  # mean of the next 7 days
        parts.append(pd.DataFrame({"series_id": f"s{s:02d}", "date": dates, "series_code": s, "t_idx": t,
                                   "dow": dates.day_of_week.to_numpy(), "future_mean_7": fut, "sales": y}))
        lat.append(y)
    df = pd.concat(parts, ignore_index=True)
    info = {"target": "sales", "task": "forecasting", "leak": "future_mean_7", "entity": "series_id"}
    return df, np.concatenate(lat), info
