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

Output Generated:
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

1. **Why missing values were not filled in Part A:** Imputation must happen inside the Part B pipeline after splitting into train/validation/test so test-set values cannot leak into training statistics. 

2. **Q2 explanation (2 sentences):** An INNER JOIN only keeps rows where a matching subscriber_id exists in both subscribers and the filtered recharges table. Subscribers with zero successful recharges have no matching record on the right side and would be silently dropped from the result. 

3. **Q3 explanation (1 sentence):** Use RANK() (or DENSE_RANK()) if you want all tied top spenders per city, because ROW_NUMBER() arbitrarily breaks ties and drops co-leaders, whereas if only one winner is allowed per city ROW_NUMBER() is needed since RANK() and DENSE_RANK() can return multiple rows per city.

## Part B 
Create features.py and part_b.py 
Results - outputs/churn_model.joblib, outputs/test_scores.csv

Output Generated:
=== TASK 1 & 2(a&b): CLASS BALANCE & FEATURES ===
Class balance: 514 of 2400 (21.42%)
Missing recency_days: 76 subscribers
Split sizes: Train=1440 (308 churners), Val=480 (103 churners), Test=480 (103 churners)

=== TASK 2(c): LEAKAGE EXPERIMENT (VALIDATION) ===
WITH leakage    -> Accuracy=0.983, F1=0.961
WITHOUT leakage -> Accuracy=0.823, F1=0.514

=== TASK 3: PREPROCESSING CHECKPOINTS ===
Output columns: 31
Learned median age (train): 38.0
Scaler mean tenure (train): 22.65 vs Full-data mean tenure: 22.46

=== TASK 4: BASELINE, SIMPLE MODELS & TREE DEPTH SWEEP ===
Majority baseline -> Val Acc=0.785, Val F1=0.000
LogisticRegression -> Val Acc=0.833, Prec=0.646, Rec=0.495, F1=0.560
Unrestricted DecisionTree -> Train Acc=1.000, Val F1=0.459
Default RandomForest      -> Train Acc=1.000, Val F1=0.514

Decision Tree max_depth sweep (1..10):
  depth= 1: train_acc=0.815 | val_f1=0.434
  depth= 2: train_acc=0.832 | val_f1=0.413
  depth= 3: train_acc=0.839 | val_f1=0.408
  depth= 4: train_acc=0.844 | val_f1=0.422
  depth= 5: train_acc=0.863 | val_f1=0.529
  depth= 6: train_acc=0.883 | val_f1=0.545
  depth= 7: train_acc=0.908 | val_f1=0.488
  depth= 8: train_acc=0.924 | val_f1=0.489
  depth= 9: train_acc=0.944 | val_f1=0.468
  depth=10: train_acc=0.957 | val_f1=0.440

=== TASK 5: 5-FOLD STRATIFIED GRIDSEARCHCV ===
LogisticRegression best params={'clf__C': 100} -> CV F1=0.507 (std=0.035)
RandomForest best params={'clf__max_depth': 8, 'clf__max_features': 5, 'clf__n_estimators': 100} -> CV F1=0.439 (std=0.061)

=== TASK 6: VALIDATION COST THRESHOLD & TEST SET EVALUATION ===
Validation optimal -> RandomForest: threshold=0.30, cost=INR 53,100
Validation optimal -> LogisticReg : threshold=0.20, cost=INR 56,400
TEST [RandomForest @ 0.30] -> TN=310, FP=67, FN=29, TP=74 | Prec=0.525, Rec=0.718, F1=0.607, Cost=INR 54,900
TEST [LogisticRegression @ 0.20] -> TN=275, FP=102, FN=17, TP=86 | Prec=0.457, Rec=0.835, F1=0.591, Cost=INR 51,000
Reference policies -> No action: INR 123,600 | Offer everybody: INR 113,100
Selected model (by validation cost): RandomForest (threshold=0.30)

=== TASK 7: FEATURE IMPORTANCE, PERSISTENCE & TEST SCORES ===
Top 5 RandomForest features:
  num__support_calls_90d: 0.1961
  num__recency_days: 0.0906
  num__tenure_months: 0.0818
  num__n_success_6m: 0.0786
  num__hd_hours_per_week: 0.0668
Selected LogisticRegression coefficients:
  num__support_calls_90d: +1.0747
  num__tenure_months: -0.5112
  num__n_failed_6m: +0.2111
  cat__auto_renew_No: +0.2890
Saved & verified outputs\churn_model.joblib (predictions match exactly).
Saved outputs\test_scores.csv (480 rows).

## Reproduce frame the problem & recording all tables, numbers, and required explanations

**Problem Framing & Class Balance**

| Framing Question | Answer |
| :--- | :--- |
| **1. What decision does the prediction drive?** | Whether to proactively intervene and offer a retention deal to a subscriber before they cancel in April 2026 (prioritizing high-risk subscribers where expected savings exceed outreach cost). |
| **2. Who acts, and what do they do differently?** | The **Tata Play retention desk** uses the model's predicted churn flags (above the cost-optimal probability threshold) to reach out with targeted retention offers to high-risk subscribers, while leaving low-risk subscribers untouched to avoid unnecessary discount costs. |
| **3. What is the exact target column?** | `churn_april_2026` *(verify exact target column name in your DataFrame)* |
| **4. Is the target a number, a category, or absent?** | **Category** (binary classification: `1` = subscriber cancels in April 2026, `0` = subscriber stays). |
| **5. What does a wrong prediction cost?** | • **False Negative** (missing a subscriber who leaves): **INR 1,200** in lost revenue.<br>• **False Positive** (offering a retention deal to a subscriber who would have stayed): **INR 300** in unnecessary offer cost.<br>*(4:1 cost asymmetry)* |

- **Class Balance:** **514** churned subscribers out of **2,400** total subscribers (**21.42%** positive class / **78.58%** non-churn).

 **Data Split & Leakage Order (Tasks 2b & 7d):** State explicitly that the test set (480 rows) was held out first, all imputers, scalers, encoders, CV grids, and threshold searches were fit/evaluated strictly on training (1,440) and validation (480) rows, and the test set was touched only once at the very end. 

**Cost-Optimal Threshold & Final Test Evaluation**

- **Validation Threshold Sweep (`0.10` to `0.90`, step `0.05`):**
  - `RandomForest`: optimal threshold = **`0.30`**, validation cost = **INR 53,100** *(selected)*
  - `LogisticRegression`: optimal threshold = **`0.20`**, validation cost = **INR 56,400**
- **Single Test Set Evaluation (`480` rows):**

| Model / Policy | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Action Policy** | — | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | INR 123,600 |
| **Offer Everybody Policy** | — | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | INR 113,100 |
| **Logistic Regression** | `0.20` | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | INR 51,000 |
| **Random Forest (Selected)** | **`0.30`** | **310** | **67** | **29** | **74** | **0.525** | **0.718** | **0.607** | **INR 54,900** |

**Why leaky model cannot ship (2 sentences):**
 Both closure_request_logged and next_cycle_recharge_inr are recorded during or after the April 2026 label window and do not exist on 2026-03-31 when predictions must be made. Deploying a model relying on post-cutoff columns would fail in production because those fields are unavailable at inference time. 

## Part C 
Create part_c.py 
Results - outputs/segments.csv, outputs/retention_priority.csv

Generated Output:
=== TASK 1: K-MEANS ELBOW & SILHOUETTE (K=2..8) ===
K=2: inertia=3728.2 | silhouette=0.420
K=3: inertia=2813.0 | silhouette=0.346
K=4: inertia=2193.9 | silhouette=0.340
K=5: inertia=1781.1 | silhouette=0.343
K=6: inertia=1502.5 | silhouette=0.344
K=7: inertia=1292.8 | silhouette=0.364
K=8: inertia=1191.4 | silhouette=0.336

=== TASK 2: SEGMENT PROFILES (K=4) ===
 segment_id   segment_name  size  mean_tenure  mean_hours  mean_recharge  churn_rate
          0  Budget Casual   593    23.583474    7.077066     301.325464    0.224283
          1 Loyal Standard   543    34.162063   22.238858     559.727440    0.134438
          2        Premium   480    34.202083   33.638958     942.322917    0.106250
          3        At-Risk   784     6.316327   14.850765     513.507653    0.327806

--- New Subscriber Hand Assignment ---
Scaled point: [-1.2063 -0.3226 -0.1429]
Cluster 0 (Budget Casual): Euclidean distance = 1.7083
Cluster 1 (Loyal Standard): Euclidean distance = 2.0937
Cluster 2 (Premium): Euclidean distance = 3.1170
Cluster 3 (At-Risk): Euclidean distance = 0.1529
Hand nearest cluster: 3 (At-Risk) | kmeans.predict: 3
Saved outputs\segments.csv (2400 rows)

=== TASK 3(a): VIEWING CORRELATION MATRIX ===
                        hours_watched_per_week  ...  channels_watched
hours_watched_per_week                   1.000  ...             0.938
hd_hours_per_week                        0.979  ...             0.921
sports_hours_per_week                    0.947  ...             0.891
channels_watched                         0.938  ...             1.000

[4 rows x 4 columns]

Pairs with |r| > 0.90:
  hours_watched_per_week -- hd_hours_per_week: 0.979
  hours_watched_per_week -- sports_hours_per_week: 0.947
  hours_watched_per_week -- channels_watched: 0.938
  hd_hours_per_week -- sports_hours_per_week: 0.927
  hd_hours_per_week -- channels_watched: 0.921

=== TASK 3(b): SPEND MODELING (Train=1508, Test=378) ===
LinearRegression -> Test R2=0.9930, MAE=20.16, RMSE=24.70
Ridge (best alpha=0.01) -> CV R2=0.9941, Test R2=0.9930, MAE=20.16, RMSE=24.70
Lasso (best alpha=0.1) -> CV R2=0.9941, Test R2=0.9930, MAE=20.11, RMSE=24.65

=== TASK 3(c): LASSO COEFFICIENTS ===
  monthly_recharge_inr: 269.6000
  tenure_months: 0.0000
  hours_watched_per_week: -0.0000
  hd_hours_per_week: 30.9803
  sports_hours_per_week: 23.8672
  channels_watched: 0.0000
  support_calls_90d: -0.9309
Exactly zero features: ['tenure_months', 'hours_watched_per_week', 'channels_watched']

=== TASK 3(d): COEFFICIENT STABILITY (hours_watched_per_week) ===
LinearRegression std (ddof=0): 1.9451 (ddof=1: 2.1747)
Ridge(alpha=30)  std (ddof=0): 0.8955 (ddof=1: 1.0012)

=== TASK 4: TOP 15 REVENUE AT RISK ===
subscriber_id  churn_probability  predicted_next_recharge_inr  revenue_at_risk_inr   segment_name  churned
      TP00798           0.817617                   973.554847           795.995081        Premium        1
      TP02346           0.727023                  1012.064509           735.794623        Premium        1
      TP02228           0.582773                  1194.095738           695.887071        Premium        1
      TP00923           0.531902                  1298.758453           690.812431        Premium        1
      TP00986           0.704551                   908.657380           640.195030        At-Risk        1
      TP00453           0.575806                  1037.071781           597.151877        At-Risk        1
      TP00061           0.688686                   866.387163           596.668485        At-Risk        1
      TP01620           0.653276                   893.394469           583.632892        At-Risk        1
      TP00188           0.657227                   784.090183           515.325203 Loyal Standard        1
      TP02317           0.442878                  1116.044798           494.271429        Premium        1
      TP01548           0.366243                  1320.746015           483.713757        Premium        0
      TP01015           0.402137                  1195.126443           480.604011        Premium        0
      TP00834           0.651290                   726.822378           473.372024        At-Risk        1
      TP00447           0.443485                  1059.248092           469.761113        At-Risk        0
      TP02113           0.745417                   621.592520           463.345670 Loyal Standard        1

Sum of top-15 revenue at risk: INR 8,716.53
Actual churners in top 15: 12 / 15

## Reproduce and recording all tables, numbers, and required explanations
**What the stability experiment shows about trusting individual coefficients** When features are strongly collinear, ordinary least squares coefficients swing wildly across minor sample changes (std ~1.95 vs 0.90 under Ridge) because increases in one variable can be offset by decreases in a correlated neighbor, making individual unregularized weights unreliable to interpret in isolation. 

**Top-15 Priority List** Because this priority list is constructed from held-out test-set subscribers whose April 2026 churn outcomes are already known, it illustrates the prioritization workflow rather than serving as a forward-looking live evaluation. 

## Part D 
Create llm_client.py, part_d.py, and copilot.py and 
Results - outputs/ticket_classification.csv, ticket_extractions.jsonl, rag_eval.csv, retention_briefs.jsonl

Generated Output:
=== TASK 1: CLIENT DEMONSTRATIONS ===
(a1) Missing auth header raised: HTTP 401 error from chat endpoint: {"error": {"message": "Missing or invalid Authorization header"}}
(a2) Wrong URL raised: HTTP 404 error from chat endpoint: {"error": {"message": "Not Found"}}
Warning: completion truncated (finish_reason='length').
(b) max_tokens=3 output: 'I am'
(c) Without history: 'I do not know your name.' | With history: 'Your name is Asha.'
(d) 30 calls completed -> total post() calls = 33 (recovered 3 rate limits)

=== TASK 2: TICKET CLASSIFICATION ===
weak       -> valid=0/146, correct=0/146 (0.00%), recovered_429=18
zero_shot  -> valid=146/146, correct=123/146 (84.25%), recovered_429=18
few_shot   -> valid=146/146, correct=142/146 (97.26%), recovered_429=18

Tickets misclassified by few-shot:
ticket_id true_category    predicted                                                                                                  text
    T0041   plan_change      billing    Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan.
    T0094  cancellation       signal                                  I want to cancel my subscription because the picture keeps freezing.
    T0110        signal cancellation              Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night.
    T0136        signal cancellation Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help.

=== TASK 3: STRUCTURED EXTRACTION & PYDANTIC VALIDATION ===
Demo 1 (urgency='3') -> coerced urgency=3 (type=int)
Demo 2 (urgency=9) -> field=('urgency',), error_type=less_than_equal
Demo 3 (category='refund') -> field=('category',), error_type=literal_error
First-attempt valid: 118 | Valid after retry: 28 | Manual review: 4
First-attempt failures: 32 (JSON=16, Schema=16)
Recovered 429 rate limits: 23
Among 146 valid records -> wants_refund=True: 31, null subscriber_id: 75

=== TASK 4: RETRIEVAL-AUGMENTED POLICY ASSISTANT ===
C:\Users\APPLE\.cache\chroma\onnx_models\all-MiniLM-L6-v2\onnx.tar.gz: 100%|██████████████████████████████████████████████████████████████| 79.3M/79.3M [00:10<00:00, 7.73MiB/s]
(a) Chunk counts (400/60): total=13 -> {'cancellation_policy.txt': 2, 'plan_change_policy.txt': 3, 'recharge_and_refund_policy.txt': 3, 'retention_offers_policy.txt': 3, 'technical_support_policy.txt': 2}
(c) Vector retrieval -> top-3 hits: 12/12 | top-1 hits: 12/12
    Answerable top-1 sim range: 0.334 to 0.637 (mean=0.514)
    Unanswerable top-1 sims   : [0.069, -0.047, 0.295, 0.304]
    Keyword baseline top-1    : 9/12
(d) Grounded facts matched: 12/12 | Unanswerable fallbacks: 4/4
(e) Smaller chunks (200/30): total_chunks=25, fact_in_top3=11/12, grounded_answers_with_fact=8/12

=== TASK 5: RETENTION COPILOT BRIEFS (15 VALID) ===
Risk band counts: {'High': 14, 'Medium': 1}
Recommended action counts:
  6x -> Offer a free add-on pack for 2 months.
  4x -> Offer an auto-renew setup call and a 7 day grace extension.
  4x -> Offer a loyalty discount of 15 percent on the next three recharges.
  1x -> No retention offer applies; keep monitoring the account.
Policy sources: {'retention_offers_policy.txt': 15}

##
**Why Meaning-Based Search Beats Keyword Matching**
Keyword search only looks for exact matching words, so it misses questions phrased differently—like a customer saying "cheaper pack" instead of the policy's word "downgrade". Meaning-based search understands the actual intent behind the words, matching similar ideas even when the exact wording is completely different.

**Closest Unanswerable Question**
The question **"Is international roaming available on the mobile app?"** comes closest to being mistaken for an answerable one (scoring 0.304, right below the answerable cutoff of 0.334). Because the company policies mention the "mobile app" in other sections, the search sees familiar app-related context and nearly treats it as a valid match, even though roaming is never mentioned.

## Limitations and Next Steps
1.	**Synthetic Data:** The dataset is synthetically generated rather than live production logs, so real-world subscriber behaviour, viewing shifts, and noisy customer ticket text will require retraining and threshold recalibration.

2.	**Single Snapshot Window:** Features are aggregated up to a single cutoff date (2026-03-31) rather than tracking rolling trends across multiple billing cycles.

3.	**Offline Deterministic Mock LLM (mock_llm.py):** The support and copilot pipelines were evaluated against a local deterministic mock server instead of a live LLM API; production deployment (LLM_MODE=live) requires latency monitoring, token cost controls, and prompt-injection safeguards.

4.	**Narrow Retrieval Similarity Margin:** In policy RAG, the highest unanswerable cosine similarity (0.304) sits just 0.030 below the lowest answerable similarity (0.334), meaning borderline out-of-scope questions could slip past the 0.32 cutoff without a cross-encoder reranker or broader policy coverage.