"""Synthetic monthly revenue for a simple AI company: 40 enterprise customers x 36 months.

One row = one customer-month. Target `revenue` is that month's billed revenue (USD):
seat subscription + API usage, with growth, seasonality, churn and noise.

    python examples/revenue_data.py data/revenue.parquet
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd


def make(n_customers: int = 40, n_months: int = 36, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = pd.date_range("2023-01-01", periods=n_months, freq="MS")
    industries = ["fintech", "healthcare", "retail", "legal", "saas"]
    plans = ["starter", "pro", "enterprise"]
    seat_price = {"starter": 30.0, "pro": 60.0, "enterprise": 110.0}
    rows = []
    for c in range(n_customers):
        industry = rng.choice(industries)
        plan = rng.choice(plans, p=[0.45, 0.35, 0.20])
        start = int(rng.integers(0, 18))            # month the customer signs up
        seats0 = int(rng.integers(5, 60) * (3 if plan == "enterprise" else 1))
        growth = rng.normal(0.025, 0.02)              # monthly seat growth
        api_intensity = rng.lognormal(0, 0.5)         # how API-heavy this customer is
        churn_month = start + int(rng.integers(8, 60))
        for t, m in enumerate(months):
            if t < start or t >= churn_month:
                continue
            age = t - start
            seats = max(1, int(round(seats0 * (1 + growth) ** age * rng.normal(1, 0.03))))
            active_users = int(seats * np.clip(rng.normal(0.7, 0.1), 0.2, 1.0))
            api_calls_k = active_users * api_intensity * 40 * (1 + 0.04 * age) * rng.lognormal(0, 0.15)
            tokens_m = api_calls_k * rng.normal(1.8, 0.2)
            tickets = rng.poisson(1 + 0.02 * seats)
            nps = float(np.clip(rng.normal(40 - 2 * tickets, 12), -100, 100))
            marketing_k = 50 + 2 * t + 15 * (m.month in (3, 9)) + rng.normal(0, 5)   # company-wide spend
            new_model_launch = int(t in (6, 15, 27))
            q_end = int(m.month in (3, 6, 9, 12))
            discount = 0.15 if plan == "enterprise" and age < 3 else 0.0
            revenue = (seats * seat_price[plan] * (1 - discount)
                       + tokens_m * 2.0
                       + 0.4 * marketing_k * (plan != "enterprise")
                       + 0.08 * tokens_m * new_model_launch * 10
                       + 400 * q_end * (plan == "enterprise"))
            revenue *= rng.normal(1, 0.05)
            rows.append({
                "customer_id": f"C{c:03d}", "month": m, "industry": industry, "plan": plan,
                "tenure_months": age, "seats": seats, "active_users": active_users,
                "api_calls_k": round(api_calls_k, 1), "tokens_m": round(tokens_m, 1),
                "support_tickets": tickets, "nps": round(nps, 1),
                "marketing_spend_k": round(marketing_k, 1), "new_model_launch": new_model_launch,
                "quarter_end": q_end, "discount_pct": discount, "revenue": round(revenue, 2),
            })
    df = pd.DataFrame(rows).sort_values(["month", "customer_id"]).reset_index(drop=True)
    # Planted leak: next month's revenue, which wouldn't be known at prediction time.
    df["next_month_invoice"] = df.groupby("customer_id")["revenue"].shift(-1).round(2)
    return df


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "revenue.parquet"
    df = make()
    df.to_parquet(out, index=False)
    print(f"wrote {out}: {len(df)} rows, {df.customer_id.nunique()} customers")
