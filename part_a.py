import os
import shutil
import sqlite3
import numpy as np
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")

os.makedirs(CLEAN_DIR, exist_ok=True)


def audit_table(df: pd.DataFrame, name: str) -> None:
    print(f"\n=== AUDIT: {name} ===")
    print(f"Shape: {df.shape}")
    print("Data types:\n", df.dtypes)
    missing = df.isna().sum()
    pct = (missing / len(df) * 100).round(2)
    summary = pd.DataFrame({"missing_count": missing, "missing_pct": pct})
    print("Missing values:\n", summary)


def main() -> None:
    # ---------------------------------------------------------
    # 1. Load & Audit Raw Tables (Task 2)
    # ---------------------------------------------------------
    raw_subs = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"), keep_default_na=True)
    raw_rech = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"), keep_default_na=True)

    audit_table(raw_subs, "subscribers.csv")
    audit_table(raw_rech, "recharges.csv")

    exact_dup_subs = raw_subs.duplicated().sum()
    distinct_subs = raw_subs["subscriber_id"].nunique()
    
    blank_age = raw_subs["age"].isna().sum()
    outside_age = ((raw_subs["age"] < 10) | (raw_subs["age"] > 100)).sum()
    blank_pay = raw_subs["payment_mode"].isna().sum()
    raw_cities = raw_subs["city"].nunique(dropna=True)
    raw_auto = raw_subs["auto_renew"].nunique(dropna=True)
    blank_nxt = raw_subs["next_cycle_recharge_inr"].isna().sum()

    print("\n--- Subscribers Audit Checkpoints ---")
    print(f"Rows: {len(raw_subs)} | Exact duplicates: {exact_dup_subs} | Distinct IDs: {distinct_subs}")
    print(f"Blank age: {blank_age} | Age outside 10-100: {outside_age} | Blank payment_mode: {blank_pay}")
    print(f"Raw city spellings: {raw_cities} | Raw auto_renew spellings: {raw_auto} | Blank next_cycle: {blank_nxt}")

    exact_dup_rech = raw_rech.duplicated().sum()
    distinct_rech = raw_rech["recharge_id"].nunique()
    non_numeric_amt = pd.to_numeric(raw_rech["amount_inr"], errors="coerce").isna().sum()
    raw_status = raw_rech["status"].nunique(dropna=True)
    orphan_rech = (~raw_rech["subscriber_id"].isin(raw_subs["subscriber_id"])).sum()

    print("\n--- Recharges Audit Checkpoints ---")
    print(f"Rows: {len(raw_rech)} | Exact duplicates: {exact_dup_rech} | Distinct IDs: {distinct_rech}")
    print(f"Non-numeric amounts: {non_numeric_amt} | Raw status spellings: {raw_status} | Orphan subscriber_ids: {orphan_rech}")

    # ---------------------------------------------------------
    # 2. Clean Subscribers (Task 3)
    # ---------------------------------------------------------
    subs = raw_subs.drop_duplicates().copy()

    city_map = {
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "madras": "Chennai",
        "chennai": "Chennai",
        "calcutta": "Kolkata",
        "kolkata": "Kolkata",
        "new delhi": "Delhi",
        "delhi": "Delhi",
        "hyd": "Hyderabad",
        "hyderabad": "Hyderabad",
        "pune": "Pune",
    }
    subs["city"] = subs["city"].astype(str).str.strip().str.lower().map(city_map)

    auto_map = {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"}
    subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(auto_map)

    subs.loc[(subs["age"] < 10) | (subs["age"] > 100), "age"] = np.nan

    print("\n--- Clean Subscribers Checkpoints ---")
    print(f"Remaining rows: {len(subs)}")
    print("City counts:\n", subs["city"].value_counts().to_dict())
    print("auto_renew counts:\n", subs["auto_renew"].value_counts().to_dict())
    print(f"Missing age: {subs['age'].isna().sum()} | Missing payment_mode: {subs['payment_mode'].isna().sum()}")
    print(f"Churned: {subs['churned'].sum()} ({subs['churned'].mean()*100:.2f}%)")

    # ---------------------------------------------------------
    # 3. Clean Recharges (Task 4)
    # ---------------------------------------------------------
    rech = raw_rech.drop_duplicates().copy()
    rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])].copy()

    rech["status"] = rech["status"].astype(str).str.strip().str.lower()

    numeric_amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
    rebuilt_count = numeric_amt.isna().sum()
    sub_monthly_map = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    rech["amount_inr"] = numeric_amt.fillna(rech["subscriber_id"].map(sub_monthly_map)).astype(float)

    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

    print("\n--- Clean Recharges Checkpoints ---")
    print(f"Remaining rows: {len(rech)} | Rebuilt amounts: {rebuilt_count}")
    print("Status counts:\n", rech["status"].value_counts().to_dict())
    total_succ_amt = rech.loc[rech["status"] == "success", "amount_inr"].sum()
    print(f"Total successful recharge amount: INR {total_succ_amt:,.0f}")

    # Save clean CSVs
    subs.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
    rech.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
    shutil.copyfile(os.path.join(RAW_DIR, "plans.csv"), os.path.join(CLEAN_DIR, "plans.csv"))
    plans = pd.read_csv(os.path.join(CLEAN_DIR, "plans.csv"))

    # ---------------------------------------------------------
    # 4. Store in SQLite & Run Queries (Task 5)
    # ---------------------------------------------------------
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    with sqlite3.connect(DB_PATH) as conn:
        subs.to_sql("subscribers", conn, index=False, if_exists="replace")
        rech.to_sql("recharges", conn, index=False, if_exists="replace")
        plans.to_sql("plans", conn, index=False, if_exists="replace")

        with open(SQL_PATH, "r", encoding="utf-8") as f:
            raw_sql = f.read()

        queries = [q.strip() for q in raw_sql.split(";") if q.strip()]

        print("\n=== SQL QUERY RESULTS ===")
        q1_df = pd.read_sql_query(queries[0], conn)
        print("\nQ1 — Revenue by plan:\n", q1_df.to_string(index=False))

        # Pandas confirmation for one row (e.g., Premium)
        merged = rech[rech["status"] == "success"].merge(subs, on="subscriber_id").merge(plans, on="plan_id")
        prem_check = merged[merged["plan_name"] == "Premium"]["amount_inr"].sum()
        print(f"Pandas groupby confirmation (Premium sum): {prem_check:,.0f}")

        q2_df = pd.read_sql_query(queries[1], conn)
        print(f"\nQ2 — Never successfully recharged: {len(q2_df)} subscribers (tenure_months=0: {(q2_df['tenure_months'] == 0).sum()})")

        q3_df = pd.read_sql_query(queries[2], conn)
        rank1_counts = q3_df[q3_df["rnk"] == 1].groupby("city")["subscriber_id"].count().to_dict()
        print("\nQ3 — Rank 1 counts per city:", rank1_counts)
        print("Q3 — Kolkata top 4:\n", q3_df[q3_df["city"] == "Kolkata"].head(4).to_string(index=False))

        q4_df = pd.read_sql_query(queries[3], conn)
        print("\nQ4 — TP00010 running total:\n", q4_df.to_string(index=False))


if __name__ == "__main__":
    main()
