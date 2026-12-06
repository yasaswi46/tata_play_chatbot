import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_SUBS = os.path.join("data", "clean", "subscribers.csv")
TEST_SCORES = os.path.join("outputs", "test_scores.csv")
OUT_SEGMENTS = os.path.join("outputs", "segments.csv")
OUT_PRIORITY = os.path.join("outputs", "retention_priority.csv")

os.makedirs("outputs", exist_ok=True)


def main() -> None:
    subs = pd.read_csv(CLEAN_SUBS)

    # ---------------------------------------------------------
    # 1. Cluster with K-means 
    # ---------------------------------------------------------
    cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
    scaler_km = StandardScaler()
    X_km = scaler_km.fit_transform(subs[cluster_cols])

    print("=== TASK 1: K-MEANS ELBOW & SILHOUETTE (K=2..8) ===")
    km_models = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_km)
        inertia = km.inertia_
        sil = silhouette_score(X_km, labels)
        km_models[k] = km
        print(f"K={k}: inertia={inertia:.1f} | silhouette={sil:.3f}")

    # ---------------------------------------------------------
    # 2. Profile, Name and Assign (using K=4)
    # ---------------------------------------------------------
    chosen_k = 4
    km_final = km_models[chosen_k]
    subs["segment_id"] = km_final.labels_

    profile = (
        subs.groupby("segment_id")
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure=("tenure_months", "mean"),
            mean_hours=("hours_watched_per_week", "mean"),
            mean_recharge=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
        .reset_index()
    )

    # Identify Premium (highest mean monthly recharge) and At-Risk (highest churn rate)
    premium_id = int(profile.loc[profile["mean_recharge"].idxmax(), "segment_id"])
    at_risk_id = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])

    remaining = [i for i in profile["segment_id"] if i not in (premium_id, at_risk_id)]
    # Sort remaining by tenure to distinguish Loyal Regulars vs Budget/Casual
    remaining_sorted = sorted(
        remaining,
        key=lambda cid: profile.loc[profile["segment_id"] == cid, "mean_tenure"].values[0],
        reverse=True,
    )

    name_map = {
        premium_id: "Premium",
        at_risk_id: "At-Risk",
        remaining_sorted[0]: "Loyal Standard",
        remaining_sorted[1]: "Budget Casual",
    }
    subs["segment_name"] = subs["segment_id"].map(name_map)
    profile["segment_name"] = profile["segment_id"].map(name_map)

    print(f"\n=== TASK 2: SEGMENT PROFILES (K={chosen_k}) ===")
    print(profile[["segment_id", "segment_name", "size", "mean_tenure", "mean_hours", "mean_recharge", "churn_rate"]].to_string(index=False))

    # Hand assignment for new subscriber: tenure=4, hours=15, monthly_recharge=520
    new_raw = np.array([[4.0, 15.0, 520.0]])
    new_scaled = (new_raw - scaler_km.mean_) / scaler_km.scale_
    centroids = km_final.cluster_centers_
    distances = np.sqrt(np.sum((centroids - new_scaled) ** 2, axis=1))
    hand_cluster = int(np.argmin(distances))
    model_cluster = int(km_final.predict(new_scaled)[0])

    print("\n--- New Subscriber Hand Assignment ---")
    print("Scaled point:", np.round(new_scaled[0], 4))
    for cid, dist in enumerate(distances):
        print(f"Cluster {cid} ({name_map[cid]}): Euclidean distance = {dist:.4f}")
    print(f"Hand nearest cluster: {hand_cluster} ({name_map[hand_cluster]}) | kmeans.predict: {model_cluster}")
    assert hand_cluster == model_cluster, "Hand assignment must match kmeans.predict!"

    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(OUT_SEGMENTS, index=False)
    print(f"Saved {OUT_SEGMENTS} ({len(subs)} rows)")

    # ---------------------------------------------------------
    # 3. Collinearity & Spend Model with Ridge/Lasso
    # ---------------------------------------------------------
    view_cols = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
    corr_matrix = subs[view_cols].corr()
    print("\n=== TASK 3(a): VIEWING CORRELATION MATRIX ===")
    print(corr_matrix.round(3))

    print("\nPairs with |r| > 0.90:")
    for i in range(len(view_cols)):
        for j in range(i + 1, len(view_cols)):
            r_val = corr_matrix.iloc[i, j]
            if abs(r_val) > 0.90:
                print(f"  {view_cols[i]} -- {view_cols[j]}: {r_val:.3f}")

    # Task 3(b): Predict next_cycle_recharge_inr on retained subscribers (churned == 0)
    active = subs[subs["churned"] == 0].copy()
    reg_features = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
    ]
    X_reg = active[reg_features]
    y_reg = active["next_cycle_recharge_inr"]

    X_train, X_test, y_train, y_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
    print(f"\n=== TASK 3(b): SPEND MODELING (Train={len(X_train)}, Test={len(X_test)}) ===")

    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

    # Linear Regression
    lin_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    lin_pipe.fit(X_train, y_train)
    lin_pred = lin_pipe.predict(X_test)
    print(
        f"LinearRegression -> Test R2={r2_score(y_test, lin_pred):.4f}, "
        f"MAE={mean_absolute_error(y_test, lin_pred):.2f}, "
        f"RMSE={np.sqrt(mean_squared_error(y_test, lin_pred)):.2f}"
    )

    # Ridge GridSearchCV
    ridge_pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge())])
    ridge_gs = GridSearchCV(ridge_pipe, {"model__alpha": alphas}, cv=5, scoring="r2")
    ridge_gs.fit(X_train, y_train)
    best_ridge = ridge_gs.best_estimator_
    ridge_pred = best_ridge.predict(X_test)
    print(
        f"Ridge (best alpha={ridge_gs.best_params_['model__alpha']}) -> "
        f"CV R2={ridge_gs.best_score_:.4f}, Test R2={r2_score(y_test, ridge_pred):.4f}, "
        f"MAE={mean_absolute_error(y_test, ridge_pred):.2f}, "
        f"RMSE={np.sqrt(mean_squared_error(y_test, ridge_pred)):.2f}"
    )

    # Lasso GridSearchCV
    lasso_pipe = Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000))])
    lasso_gs = GridSearchCV(lasso_pipe, {"model__alpha": alphas}, cv=5, scoring="r2")
    lasso_gs.fit(X_train, y_train)
    best_lasso = lasso_gs.best_estimator_
    lasso_pred = best_lasso.predict(X_test)
    print(
        f"Lasso (best alpha={lasso_gs.best_params_['model__alpha']}) -> "
        f"CV R2={lasso_gs.best_score_:.4f}, Test R2={r2_score(y_test, lasso_pred):.4f}, "
        f"MAE={mean_absolute_error(y_test, lasso_pred):.2f}, "
        f"RMSE={np.sqrt(mean_squared_error(y_test, lasso_pred)):.2f}"
    )

    # Task 3(c): Zero coefficients in Lasso
    lasso_coefs = dict(zip(reg_features, best_lasso.named_steps["model"].coef_))
    zero_feats = [feat for feat, c in lasso_coefs.items() if c == 0.0]
    print("\n=== TASK 3(c): LASSO COEFFICIENTS ===")
    for feat, c in lasso_coefs.items():
        print(f"  {feat}: {c:.4f}")
    print("Exactly zero features:", zero_feats)

    # Task 3(d): Stability experiment (5 subsamples, 80% of X_train)
    hours_idx = reg_features.index("hours_watched_per_week")
    lin_hours_coefs = []
    ridge30_hours_coefs = []
    for k in range(5):
        X_sub = X_train.sample(frac=0.8, random_state=k)
        y_sub = y_train.loc[X_sub.index]

        p_lin = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]).fit(X_sub, y_sub)
        p_rid = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))]).fit(X_sub, y_sub)

        lin_hours_coefs.append(p_lin.named_steps["model"].coef_[hours_idx])
        ridge30_hours_coefs.append(p_rid.named_steps["model"].coef_[hours_idx])

    print("\n=== TASK 3(d): COEFFICIENT STABILITY (hours_watched_per_week) ===")
    print(f"LinearRegression std (ddof=0): {np.std(lin_hours_coefs, ddof=0):.4f} (ddof=1: {np.std(lin_hours_coefs, ddof=1):.4f})")
    print(f"Ridge(alpha=30)  std (ddof=0): {np.std(ridge30_hours_coefs, ddof=0):.4f} (ddof=1: {np.std(ridge30_hours_coefs, ddof=1):.4f})")

    # ---------------------------------------------------------
    # 4. Revenue at Risk
    # ---------------------------------------------------------
    test_scores = pd.read_csv(TEST_SCORES)
    test_merged = test_scores.merge(subs, on=["subscriber_id", "churned"], how="left")
    test_merged["predicted_next_recharge_inr"] = best_ridge.predict(test_merged[reg_features])
    test_merged["revenue_at_risk_inr"] = (
        test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"]
    )

    priority_cols = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
    top15 = test_merged.sort_values("revenue_at_risk_inr", ascending=False).head(15)[priority_cols]
    top15.to_csv(OUT_PRIORITY, index=False)

    print("\n=== TASK 4: TOP 15 REVENUE AT RISK ===")
    print(top15.to_string(index=False))
    print(f"\nSum of top-15 revenue at risk: INR {top15['revenue_at_risk_inr'].sum():,.2f}")
    print(f"Actual churners in top 15: {int(top15['churned'].sum())} / 15")


if __name__ == "__main__":
    main()