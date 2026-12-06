import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_feature_table

CLEAN_SUBS = os.path.join("data", "clean", "subscribers.csv")
CLEAN_RECH = os.path.join("data", "clean", "recharges.csv")
MODEL_PATH = os.path.join("outputs", "churn_model.joblib")
SCORES_PATH = os.path.join("outputs", "test_scores.csv")

os.makedirs("outputs", exist_ok=True)


def make_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def eval_cost(y_true, y_pred) -> int:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return int(1200 * fn + 300 * fp)


def main() -> None:
    subs = pd.read_csv(CLEAN_SUBS)
    rech = pd.read_csv(CLEAN_RECH)

    # -------------------------------------------------------------------
    # 1. Build Modelling Table & 3-Way Split [contains Tasks 1 & 2(a&b)]
    # -------------------------------------------------------------------
    df = build_feature_table(subs, rech)
    n_total = len(df)
    n_churn = int(df["churned"].sum())
    print(f"=== TASK 1 & 2(a&b): CLASS BALANCE & FEATURES ===")
    print(f"Class balance: {n_churn} of {n_total} ({n_churn / n_total * 100:.2f}%)")
    print(f"Missing recency_days: {df['recency_days'].isna().sum()} subscribers")

    X = df[ALL_FEATURES]
    y = df["churned"]

    # Hold out 20% test set, then split remaining 80% into 60% train / 20% val (test_size=0.25)
    X_temp, X_test, y_temp, y_test, idx_temp, idx_test = train_test_split(
        X, y, df.index, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
        X_temp, y_temp, idx_temp, test_size=0.25, stratify=y_temp, random_state=42
    )

    print(
        f"Split sizes: Train={len(X_train)} ({int(y_train.sum())} churners), "
        f"Val={len(X_val)} ({int(y_val.sum())} churners), "
        f"Test={len(X_test)} ({int(y_test.sum())} churners)"
    )

    # ---------------------------------------------------------
    # 2(c). Leakage Experiment
    # ---------------------------------------------------------
    leaky_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leaky_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    X_leaky_train = df.loc[idx_train, leaky_num + leaky_cat]
    X_leaky_val = df.loc[idx_val, leaky_num + leaky_cat]

    leaky_rf = Pipeline([
        ("prep", make_preprocessor(leaky_num, leaky_cat)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    leaky_rf.fit(X_leaky_train, y_train)
    leaky_val_pred = leaky_rf.predict(X_leaky_val)

    clean_rf_base = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    clean_rf_base.fit(X_train, y_train)
    clean_val_pred = clean_rf_base.predict(X_val)

    print("\n=== TASK 2(c): LEAKAGE EXPERIMENT (VALIDATION) ===")
    print(f"WITH leakage    -> Accuracy={accuracy_score(y_val, leaky_val_pred):.3f}, F1={f1_score(y_val, leaky_val_pred):.3f}")
    print(f"WITHOUT leakage -> Accuracy={accuracy_score(y_val, clean_val_pred):.3f}, F1={f1_score(y_val, clean_val_pred):.3f}")

    # ---------------------------------------------------------
    # 3. Preprocess Without Leakage 
    # ---------------------------------------------------------
    prep_check = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_train_trans = prep_check.fit_transform(X_train)
    X_val_trans = prep_check.transform(X_val)

    learned_median_age = prep_check.named_transformers_["num"].named_steps["imputer"].statistics_[
        NUMERIC_FEATURES.index("age")
    ]
    learned_mean_tenure = prep_check.named_transformers_["num"].named_steps["scaler"].mean_[
        NUMERIC_FEATURES.index("tenure_months")
    ]
    full_mean_tenure = df["tenure_months"].mean()

    assert not np.isnan(X_train_trans).any(), "NaNs remain in transformed train set!"
    assert not np.isnan(X_val_trans).any(), "NaNs remain in transformed val set!"

    print("\n=== TASK 3: PREPROCESSING CHECKPOINTS ===")
    print(f"Output columns: {X_train_trans.shape[1]}")
    print(f"Learned median age (train): {learned_median_age:.1f}")
    print(f"Scaler mean tenure (train): {learned_mean_tenure:.2f} vs Full-data mean tenure: {full_mean_tenure:.2f}")

    # ---------------------------------------------------------
    # 4. Baseline, Simple Models & Overfitting Sweep
    # ---------------------------------------------------------
    print("\n=== TASK 4: BASELINE, SIMPLE MODELS & TREE DEPTH SWEEP ===")
    maj_pred = np.zeros_like(y_val)
    print(f"Majority baseline -> Val Acc={accuracy_score(y_val, maj_pred):.3f}, Val F1={f1_score(y_val, maj_pred):.3f}")

    lr_base = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    lr_base.fit(X_train, y_train)
    lr_val_pred = lr_base.predict(X_val)
    print(
        f"LogisticRegression -> Val Acc={accuracy_score(y_val, lr_val_pred):.3f}, "
        f"Prec={precision_score(y_val, lr_val_pred):.3f}, "
        f"Rec={recall_score(y_val, lr_val_pred):.3f}, "
        f"F1={f1_score(y_val, lr_val_pred):.3f}"
    )

    dt_unres = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    dt_unres.fit(X_train, y_train)
    print(
        f"Unrestricted DecisionTree -> Train Acc={accuracy_score(y_train, dt_unres.predict(X_train)):.3f}, "
        f"Val F1={f1_score(y_val, dt_unres.predict(X_val)):.3f}"
    )
    print(
        f"Default RandomForest      -> Train Acc={accuracy_score(y_train, clean_rf_base.predict(X_train)):.3f}, "
        f"Val F1={f1_score(y_val, clean_val_pred):.3f}"
    )

    print("\nDecision Tree max_depth sweep (1..10):")
    for d in range(1, 11):
        dt = Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", DecisionTreeClassifier(max_depth=d, random_state=42)),
        ])
        dt.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, dt.predict(X_train))
        va_f1 = f1_score(y_val, dt.predict(X_val))
        print(f"  depth={d:2d}: train_acc={tr_acc:.3f} | val_f1={va_f1:.3f}")

    # ---------------------------------------------------------
    # 5. Tune with Cross-Validation 
    # ---------------------------------------------------------
    print("\n=== TASK 5: 5-FOLD STRATIFIED GRIDSEARCHCV ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv,
        scoring="f1",
    )
    lr_grid.fit(X_train, y_train)
    lr_best_idx = lr_grid.best_index_
    print(
        f"LogisticRegression best params={lr_grid.best_params_} -> "
        f"CV F1={lr_grid.best_score_:.3f} (std={lr_grid.cv_results_['std_test_score'][lr_best_idx]:.3f})"
    )

    rf_grid_params = {
        "clf__n_estimators": [50, 100, 150],
        "clf__max_depth": [3, 4, 5, 6, 8],
        "clf__max_features": [3, 4, 5],
    }
    n_combos = 3 * 5 * 3
    rf_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", RandomForestClassifier(random_state=42)),
        ]),
        param_grid=rf_grid_params,
        cv=cv,
        scoring="f1",
    )
    rf_grid.fit(X_train, y_train)
    rf_best_idx = rf_grid.best_index_
    print(
        f"RandomForest best params={rf_grid.best_params_} -> "
        f"CV F1={rf_grid.best_score_:.3f} (std={rf_grid.cv_results_['std_test_score'][rf_best_idx]:.3f})"
    )

    # ---------------------------------------------------------
    # 6. Cost-Optimal Threshold on Validation & Single Test Evaluation
    # ---------------------------------------------------------
    print("\n=== TASK 6: VALIDATION COST THRESHOLD & TEST SET EVALUATION ===")
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

    def find_best_threshold(model, X_v, y_v):
        probs = model.predict_proba(X_v)[:, 1]
        best_t, best_c = 0.50, float("inf")
        for t in thresholds:
            preds = (probs >= t).astype(int)
            c = eval_cost(y_v, preds)
            if c < best_c:
                best_c = c
                best_t = float(t)
        return best_t, best_c

    best_lr = lr_grid.best_estimator_
    best_rf = rf_grid.best_estimator_

    lr_t, lr_val_cost = find_best_threshold(best_lr, X_val, y_val)
    rf_t, rf_val_cost = find_best_threshold(best_rf, X_val, y_val)
    print(f"Validation optimal -> RandomForest: threshold={rf_t:.2f}, cost=INR {rf_val_cost:,}")
    print(f"Validation optimal -> LogisticReg : threshold={lr_t:.2f}, cost=INR {lr_val_cost:,}")

    # Evaluate both on test set once
    for name, model, thresh in [("RandomForest", best_rf, rf_t), ("LogisticRegression", best_lr, lr_t)]:
        t_probs = model.predict_proba(X_test)[:, 1]
        t_preds = (t_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, t_preds).ravel()
        cost = eval_cost(y_test, t_preds)
        print(
            f"TEST [{name} @ {thresh:.2f}] -> TN={tn}, FP={fp}, FN={fn}, TP={tp} | "
            f"Prec={precision_score(y_test, t_preds):.3f}, Rec={recall_score(y_test, t_preds):.3f}, "
            f"F1={f1_score(y_test, t_preds):.3f}, Cost=INR {cost:,}"
        )

    no_action_cost = int(1200 * y_test.sum())
    offer_all_cost = int(300 * (len(y_test) - y_test.sum()))
    print(f"Reference policies -> No action: INR {no_action_cost:,} | Offer everybody: INR {offer_all_cost:,}")

    # Select model strictly by lowest validation cost
    if rf_val_cost <= lr_val_cost:
        selected_name, selected_model, selected_thresh = "RandomForest", best_rf, rf_t
    else:
        selected_name, selected_model, selected_thresh = "LogisticRegression", best_lr, lr_t
    print(f"Selected model (by validation cost): {selected_name} (threshold={selected_thresh:.2f})")

    # ---------------------------------------------------------
    # 7. Explain, Persist & Score 
    # ---------------------------------------------------------
    print("\n=== TASK 7: FEATURE IMPORTANCE, PERSISTENCE & TEST SCORES ===")
    feat_names = best_rf.named_steps["prep"].get_feature_names_out()
    importances = best_rf.named_steps["clf"].feature_importances_
    top5_idx = np.argsort(importances)[::-1][:5]
    print("Top 5 RandomForest features:")
    for idx in top5_idx:
        print(f"  {feat_names[idx]}: {importances[idx]:.4f}")

    lr_feat_names = list(best_lr.named_steps["prep"].get_feature_names_out())
    lr_coefs = best_lr.named_steps["clf"].coef_[0]
    print("Selected LogisticRegression coefficients:")
    for col in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "cat__auto_renew_No"]:
        if col in lr_feat_names:
            print(f"  {col}: {lr_coefs[lr_feat_names.index(col)]:+.4f}")

    # Save and reload check
    joblib.dump(selected_model, MODEL_PATH)
    reloaded = joblib.load(MODEL_PATH)
    orig_probs = selected_model.predict_proba(X_test)[:, 1]
    reload_probs = reloaded.predict_proba(X_test)[:, 1]
    assert np.allclose(orig_probs, reload_probs, atol=1e-12), "Reloaded model predictions differ!"
    print(f"Saved & verified {MODEL_PATH} (predictions match exactly).")

    # Save outputs/test_scores.csv (checked 480 rows)
    scores_df = pd.DataFrame({
        "subscriber_id": df.loc[idx_test, "subscriber_id"].values,
        "churn_probability": orig_probs,
        "churned": y_test.values,
    })
    scores_df.to_csv(SCORES_PATH, index=False)
    print(f"Saved {SCORES_PATH} ({len(scores_df)} rows).")


if __name__ == "__main__":
    main()