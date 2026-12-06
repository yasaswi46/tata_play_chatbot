import numpy as np
import pandas as pd

SNAP_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_feature_table(sub_df: pd.DataFrame, rec_df: pd.DataFrame) -> pd.DataFrame:
    """Join recharge aggregates as of 2026-03-31 onto subscriber rows."""
    sub = sub_df.copy()
    rec = rec_df.copy()

    # Replace any Python None (e.g., from SQLite one-row queries) with np.nan
    sub = sub.replace({None: np.nan})

    rec["recharge_date"] = pd.to_datetime(rec["recharge_date"])
    rec_window = rec[rec["recharge_date"] <= SNAP_DATE].copy()

    succ = rec_window[rec_window["status"] == "success"]
    fail = rec_window[rec_window["status"] == "failed"]

    succ_agg = (
        succ.groupby("subscriber_id")
        .agg(
            n_success_6m=("recharge_id", "count"),
            last_succ_date=("recharge_date", "max"),
        )
        .reset_index()
    )
    
    fail_agg = (
        fail.groupby("subscriber_id")
        .agg(n_failed_6m=("recharge_id", "count"))
        .reset_index()
    )

    df = sub.merge(succ_agg, on="subscriber_id", how="left").merge(fail_agg, on="subscriber_id", how="left")
    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    df["recency_days"] = (SNAP_DATE - df["last_succ_date"]).dt.days

    return df