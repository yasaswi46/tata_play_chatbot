# Tata Play Subscriber Retention & Support Copilot

## Overview
An end-to-end Subscriber Retention & Support Copilot built as a single reproducible repository covering 
data auditing and cleaning (Part A), 
churn prediction (Part B), 
customer segmentation and revenue-at-risk prioritization (Part C), and 
a grounded LLM support and retention brief pipeline (Part D).

## Reproduce
1. `python -m venv .venv`
2. `.venv\Scripts\Activate.ps1` (or `source .venv/bin/activate` on macOS/Linux)
3. `pip install -r requirements.txt`
4. `python generate_data.py`

Results - generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5


## Part A 
Create part_a.py and sql/queries.sql
Results - data/clean/*.csv (subscribers/ recharges/ plans), data/tataplay.db, and sql/queries.sql

=== AUDIT: subscribers.csv ===
Shape: (2415, 17)
Data types:
 subscriber_id                  str
city                           str
plan_id                        str
tenure_months                int64
age                        float64
payment_mode                   str
auto_renew                     str
add_on_count                 int64
monthly_recharge_inr         int64
hours_watched_per_week     float64
hd_hours_per_week          float64
sports_hours_per_week      float64
channels_watched             int64
support_calls_90d            int64
closure_request_logged         str
next_cycle_recharge_inr    float64
churned                      int64
dtype: object
Missing values:
                          missing_count  missing_pct
subscriber_id                        0         0.00
city                                 0         0.00
plan_id                              0         0.00
tenure_months                        0         0.00
age                                 99         4.10
payment_mode                       116         4.80
auto_renew                           0         0.00
add_on_count                         0         0.00
monthly_recharge_inr                 0         0.00
hours_watched_per_week               0         0.00
hd_hours_per_week                    0         0.00
sports_hours_per_week                0         0.00
channels_watched                     0         0.00
support_calls_90d                    0         0.00
closure_request_logged               0         0.00
next_cycle_recharge_inr            516        21.37
churned                              0         0.00

=== AUDIT: recharges.csv ===
Shape: (13055, 6)
Data types:
 recharge_id      str
subscriber_id    str
recharge_date    str
amount_inr       str
status           str
channel          str
dtype: object
Missing values:
                missing_count  missing_pct
recharge_id                0          0.0
subscriber_id              0          0.0
recharge_date              0          0.0
amount_inr                 0          0.0
status                     0          0.0
channel                    0          0.0

--- Subscribers Audit Checkpoints ---
Rows: 2415 | Exact duplicates: 15 | Distinct IDs: 2400
Blank age: 99 | Age outside 10-100: 6 | Blank payment_mode: 116
Raw city spellings: 22 | Raw auto_renew spellings: 6 | Blank next_cycle: 516

--- Recharges Audit Checkpoints ---
Rows: 13055 | Exact duplicates: 60 | Distinct IDs: 12995
Non-numeric amounts: 366 | Raw status spellings: 6 | Orphan subscriber_ids: 10

--- Clean Subscribers Checkpoints ---
Remaining rows: 2400
City counts:
 {'Mumbai': 524, 'Delhi': 436, 'Chennai': 391, 'Bengaluru': 386, 'Hyderabad': 262, 'Pune': 245, 'Kolkata': 156}
auto_renew counts:
 {'No': 1355, 'Yes': 1045}
Missing age: 104 | Missing payment_mode: 114
Churned: 514 (21.42%)

--- Clean Recharges Checkpoints ---
Remaining rows: 12985 | Rebuilt amounts: 364
Status counts:
 {'success': 11442, 'failed': 1422, 'pending': 121}
Total successful recharge amount: INR 6,457,573

=== SQL QUERY RESULTS ===

Q1 — Revenue by plan:
    plan_name  total_revenue_inr  avg_recharge_inr  distinct_subscribers
     Premium          1471199.0            860.35                   339
    Standard          1323622.0            492.60                   559
 Standard HD          1283471.0            645.61                   407
Premium Plus          1262398.0           1075.30                   228
       Basic           782554.0            326.61                   493
  Basic Lite           334329.0            224.83                   298
Pandas groupby confirmation (Premium sum): 1,471,199

Q2 — Never successfully recharged: 76 subscribers (tenure_months=0: 68)

Q3 — Rank 1 counts per city: {'Bengaluru': 10, 'Chennai': 10, 'Delhi': 5, 'Hyderabad': 5, 'Kolkata': 2, 'Mumbai': 6, 'Pune': 4}
Q3 — Kolkata top 4:
 subscriber_id    city  total_spend  rnk  dense_rnk  row_num
      TP00074 Kolkata       6876.0    1          1        1
      TP00917 Kolkata       6876.0    1          1        2
      TP00143 Kolkata       6582.0    3          2        3
      TP01355 Kolkata       6582.0    3          2        4

Q4 — TP00010 running total:
 recharge_id subscriber_id recharge_date  amount_inr  running_total_inr
    R000053       TP00010    2025-10-15       498.0              498.0
    R000055       TP00010    2025-12-15       498.0              996.0
    R000056       TP00010    2026-01-15       498.0             1494.0
    R000057       TP00010    2026-02-15       498.0             1992.0
    R000058       TP00010    2026-03-13       498.0             2490.0
(.venv) PS C:\Users\APPLE\Music\TataPlay\tata_play_chatbot> python part_a.py

=== AUDIT: subscribers.csv ===
Shape: (2415, 17)
Data types:
 subscriber_id                  str
city                           str
plan_id                        str
tenure_months                int64
age                        float64
payment_mode                   str
auto_renew                     str
add_on_count                 int64
monthly_recharge_inr         int64
hours_watched_per_week     float64
hd_hours_per_week          float64
sports_hours_per_week      float64
channels_watched             int64
support_calls_90d            int64
closure_request_logged         str
next_cycle_recharge_inr    float64
churned                      int64
dtype: object
Missing values:
                          missing_count  missing_pct
subscriber_id                        0         0.00
city                                 0         0.00
plan_id                              0         0.00
tenure_months                        0         0.00
age                                 99         4.10
payment_mode                       116         4.80
auto_renew                           0         0.00
add_on_count                         0         0.00
monthly_recharge_inr                 0         0.00
hours_watched_per_week               0         0.00
hd_hours_per_week                    0         0.00
sports_hours_per_week                0         0.00
channels_watched                     0         0.00
support_calls_90d                    0         0.00
closure_request_logged               0         0.00
next_cycle_recharge_inr            516        21.37
churned                              0         0.00

=== AUDIT: recharges.csv ===
Shape: (13055, 6)
Data types:
 recharge_id      str
subscriber_id    str
recharge_date    str
amount_inr       str
status           str
channel          str
dtype: object
Missing values:
                missing_count  missing_pct
recharge_id                0          0.0
subscriber_id              0          0.0
recharge_date              0          0.0
amount_inr                 0          0.0
status                     0          0.0
channel                    0          0.0

--- Subscribers Audit Checkpoints ---
Rows: 2415 | Exact duplicates: 15 | Distinct IDs: 2400
Blank age: 99 | Age outside 10-100: 6 | Blank payment_mode: 116
Raw city spellings: 22 | Raw auto_renew spellings: 6 | Blank next_cycle: 516

--- Recharges Audit Checkpoints ---
Rows: 13055 | Exact duplicates: 60 | Distinct IDs: 12995
Non-numeric amounts: 366 | Raw status spellings: 6 | Orphan subscriber_ids: 10

--- Clean Subscribers Checkpoints ---
Remaining rows: 2400
City counts:
 {'Mumbai': 524, 'Delhi': 436, 'Chennai': 391, 'Bengaluru': 386, 'Hyderabad': 262, 'Pune': 245, 'Kolkata': 156}
auto_renew counts:
 {'No': 1355, 'Yes': 1045}
Missing age: 104 | Missing payment_mode: 114
Churned: 514 (21.42%)

--- Clean Recharges Checkpoints ---
Remaining rows: 12985 | Rebuilt amounts: 364
Status counts:
 {'success': 11442, 'failed': 1422, 'pending': 121}
Total successful recharge amount: INR 6,457,573

=== SQL QUERY RESULTS ===

Q1 — Revenue by plan:
    plan_name  total_revenue_inr  avg_recharge_inr  distinct_subscribers
     Premium          1471199.0            860.35                   339
    Standard          1323622.0            492.60                   559
 Standard HD          1283471.0            645.61                   407
Premium Plus          1262398.0           1075.30                   228
       Basic           782554.0            326.61                   493
  Basic Lite           334329.0            224.83                   298
Pandas groupby confirmation (Premium sum): 1,471,199

Q2 — Never successfully recharged: 76 subscribers (tenure_months=0: 68)

Q3 — Rank 1 counts per city: {'Bengaluru': 10, 'Chennai': 10, 'Delhi': 5, 'Hyderabad': 5, 'Kolkata': 2, 'Mumbai': 6, 'Pune': 4}
Q3 — Kolkata top 4:
 subscriber_id    city  total_spend  rnk  dense_rnk  row_num
      TP00074 Kolkata       6876.0    1          1        1
      TP00917 Kolkata       6876.0    1          1        2
      TP00143 Kolkata       6582.0    3          2        3
      TP01355 Kolkata       6582.0    3          2        4

Q4 — TP00010 running total:
 recharge_id subscriber_id recharge_date  amount_inr  running_total_inr
    R000053       TP00010    2025-10-15       498.0              498.0
    R000055       TP00010    2025-12-15       498.0              996.0
    R000056       TP00010    2026-01-15       498.0             1494.0
    R000057       TP00010    2026-02-15       498.0             1992.0
    R000058       TP00010    2026-03-13       498.0             2490.0

## Reproduce, and add all the audit tables, cleaning rule counts, SQL query results, and required short explanations:

•   Why missing values were not filled in Part A: Imputation must happen inside the Part B pipeline after splitting into train/validation/test so test-set values cannot leak into training statistics. 
•   Q2 explanation (2 sentences): An INNER JOIN only keeps rows where a matching subscriber_id exists in both subscribers and the filtered recharges table. Subscribers with zero successful recharges have no matching record on the right side and would be silently dropped from the result. 
•   Q3 explanation (1 sentence): Use RANK() (or DENSE_RANK()) if you want all tied top spenders per city, because ROW_NUMBER() arbitrarily breaks ties and drops co-leaders, whereas if only one winner is allowed per city ROW_NUMBER() is needed since RANK() and DENSE_RANK() can return multiple rows per city.

## Part B 
Create features.py and part_b.py 
Results - outputs/churn_model.joblib, outputs/test_scores.csv

## Part C 
Create part_c.py 
Results - outputs/segments.csv, outputs/retention_priority.csv

## Part D 
Create llm_client.py, part_d.py, and copilot.py and 
Results - outputs/ticket_classification.csv, ticket_extractions.jsonl, rag_eval.csv, retention_briefs.jsonl

## Limitations and Next Steps