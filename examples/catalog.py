"""The example projects: where the data comes from, the intake answers, the evaluation
design a modeler would confirm, and a short sequence of real experiments."""
from __future__ import annotations

import pandas as pd

ES = {"inner_frac": 0.15, "patience": 30, "refit": True, "scale_iterations": True}


def _churn_data() -> pd.DataFrame:
    from supermodel.testing.data import frame
    return frame("synth_classification")


def _sales_data() -> pd.DataFrame:
    from supermodel.testing.data import frame
    return frame("synth_forecasting")


def _diabetes_data() -> pd.DataFrame:
    from sklearn.datasets import load_diabetes
    df = load_diabetes(as_frame=True, scaled=False).frame
    return df.rename(columns={"target": "progression"})


EXAMPLES = {
    "churn": {
        "summary": "Binary classification: which users churn next month (synthetic, 5,000 rows, users repeat).",
        "prompt": "I want to predict which users will churn next month. The data is in data/churn.parquet.",
        "data": _churn_data, "file": "churn.parquet",
        "init": {"task": "classification", "target": "churned", "entity_col": "user_id"},
        "answers": {"purpose": "retention team calls the riskiest users each month",
                    "prediction_moment": "at the start of each month, for each active user, about the next month",
                    "known_risks": "leak_score is written by the churn pipeline after the fact"},
        "confirmed": {
            "split": {"policy": "stratified_group", "group_col": "user_id", "stratify_col": "churned", "n_folds": 5, "seed": 42},
            "holdout": {"method": "stratified_group", "frac": 0.15, "seed": 42},
            "metric": {"primary": "roc_auc", "aggregation": "fold_mean", "direction": "higher", "secondary": ["log_loss", "pr_auc"]},
            "promote": {"tolerance": 0.03, "max_holdout_reads": 5},
        },
        "drop": ["leak_score"],
        "experiments": [
            ("logistic baseline on numeric features", None,
             {"steps": [{"name": "ordinal_encode"}, {"name": "impute_median"}, {"name": "standard_scale"}],
              "estimator": {"name": "logistic", "params": {"C": 1.0}}}),
            ("LightGBM with early stopping beats the linear baseline", 1,
             {"steps": [{"name": "ordinal_encode"}],
              "estimator": {"name": "lightgbm", "params": {"n_estimators": 1000, "learning_rate": 0.05, "num_leaves": 15},
                            "early_stopping": ES}}),
            ("target-encoding region helps the high-cardinality column", 2,
             {"steps": [{"name": "target_encode", "params": {"cols": ["region"], "smoothing": 20.0}}, {"name": "ordinal_encode"}],
              "estimator": {"name": "lightgbm", "params": {"n_estimators": 1000, "learning_rate": 0.05, "num_leaves": 15},
                            "early_stopping": ES}}),
            ("logistic with target-encoded region", 1,
             {"steps": [{"name": "target_encode", "params": {"cols": ["region"], "smoothing": 20.0}},
                        {"name": "impute_median"}, {"name": "standard_scale"}],
              "estimator": {"name": "logistic", "params": {"C": 1.0}}}),
        ],
    },
    "diabetes": {
        "summary": "Regression: disease progression one year out (scikit-learn diabetes data, 442 real patients).",
        "prompt": "I want to predict disease progression a year from baseline. The data is in data/diabetes.parquet.",
        "data": _diabetes_data, "file": "diabetes.parquet",
        "init": {"task": "regression", "target": "progression"},
        "answers": {"purpose": "flag patients likely to progress fastest for early follow-up",
                    "prediction_moment": "at the baseline visit, about progression one year later"},
        "confirmed": {
            "split": {"policy": "random", "n_folds": 5, "seed": 42},
            "holdout": {"method": "random", "frac": 0.15, "seed": 42},
            "metric": {"primary": "rmse", "aggregation": "fold_mean", "direction": "lower", "secondary": ["mae", "r2"]},
            "promote": {"tolerance": 6.0, "max_holdout_reads": 5},
        },
        "drop": [],
        "experiments": [
            ("ridge baseline", None,
             {"steps": [{"name": "impute_median"}, {"name": "standard_scale"}],
              "estimator": {"name": "linear", "params": {"alpha": 1.0}}}),
            ("LightGBM with early stopping captures nonlinearity", 1,
             {"steps": [],
              "estimator": {"name": "lightgbm", "params": {"n_estimators": 1000, "learning_rate": 0.03, "num_leaves": 7,
                                                           "min_child_samples": 20}, "early_stopping": ES}}),
            ("stronger ridge regularization", 1,
             {"steps": [{"name": "impute_median"}, {"name": "standard_scale"}],
              "estimator": {"name": "linear", "params": {"alpha": 10.0}}}),
        ],
    },
    "sales": {
        "summary": "Forecasting: daily sales for 50 stores, 3 years (synthetic, trend + weekly seasonality).",
        "prompt": "I want to forecast daily sales per store. The data is in data/sales.parquet.",
        "data": _sales_data, "file": "sales.parquet",
        "init": {"task": "forecasting", "target": "sales", "time_col": "date", "series_col": "series_id",
                 "entity_col": "series_id"},
        "answers": {"purpose": "staffing and stock orders a week ahead",
                    "prediction_moment": "each day, per store, about sales from tomorrow on",
                    "known_risks": "future_mean_7 is computed from the following week's sales"},
        "confirmed": {
            "split": {"policy": "time", "time_col": "date", "scheme": "expanding", "n_folds": 3, "val_window": "90d",
                      "gap": "7d", "min_train": "365d", "max_feature_lag": "7d"},
            "holdout": {"method": "last_window", "window": "90d"},
            "metric": {"primary": "wape", "aggregation": "fold_mean", "direction": "lower", "secondary": ["mase", "bias"]},
            "promote": {"tolerance": 0.01, "max_holdout_reads": 5},
        },
        "drop": ["future_mean_7"],
        "experiments": [
            ("naive forecast: last 28 days per store", None,
             {"steps": [], "estimator": {"name": "naive_forecast",
                                         "params": {"series_col": "series_code", "order_col": "t_idx", "window": 28}}}),
            ("LightGBM on store, trend and day-of-week", 1,
             {"steps": [],
              "estimator": {"name": "lightgbm", "params": {"n_estimators": 2000, "learning_rate": 0.05, "num_leaves": 63},
                            "early_stopping": ES}}),
            ("smaller trees generalize the trend better", 2,
             {"steps": [],
              "estimator": {"name": "lightgbm", "params": {"n_estimators": 2000, "learning_rate": 0.05, "num_leaves": 15},
                            "early_stopping": ES}}),
        ],
    },
}
