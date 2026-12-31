import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
csv_path = BASE_DIR / "data" / "ward_monthly_features.csv"
model_path = BASE_DIR / "models" / "tabular_baseline_xgb.joblib"

# Load feature data
df_raw = pd.read_csv(csv_path)
df_valid = df_raw[
    df_raw["is_blackspot_next_month_v2"].notna() &
    (df_raw["data_quality_flag"].astype(str) != "True") &
    (df_raw["data_quality_flag"].astype(str) != "true") &
    (df_raw["data_quality_flag"] != True)
].copy()
df_valid["is_blackspot_next_month_v2"] = df_valid["is_blackspot_next_month_v2"].astype(int)

test_mask = (df_valid["year"] == 2024) & (df_valid["month"].isin([10, 11]))
df_test = df_valid[test_mask].copy()

feature_cols = [
    "population_density", "road_density_km_per_km2", "commercial_poi_density_per_km2",
    "waste_facility_density_per_km2", "ndvi_mean", "ndbi_mean", "garbage_complaints",
    "garbage_complaints_prev_month", "garbage_complaints_3mo_avg", "total_complaints",
    "resolution_rate", "monthly_rainfall_mm", "monthly_avg_temp_c"
]

model = joblib.load(model_path)
X_test = df_test[feature_cols].fillna(0.0)
y_test = df_test["is_blackspot_next_month_v2"].values
probs = model.predict_proba(X_test)[:, 1]
df_test["prob"] = probs

# Observed metrics
obs_pr_auc = float(average_precision_score(y_test, probs))
obs_roc_auc = float(roc_auc_score(y_test, probs))

# Top 25% rule
df_test["pred_top25"] = 0
for m in [10, 11]:
    m_idx = df_test.index[df_test["month"] == m]
    m_probs = df_test.loc[m_idx, "prob"].values
    k = max(1, int(np.ceil(0.25 * len(m_probs))))
    top_k_local = np.argsort(m_probs)[::-1][:k]
    top_k_indices = m_idx[top_k_local]
    df_test.loc[top_k_indices, "pred_top25"] = 1

cm_obs = confusion_matrix(y_test, df_test["pred_top25"].values)
obs_tp = int(cm_obs[1, 1])

# (c) Base rate
base_rate = float(y_test.sum() / len(y_test))

print("=" * 80)
print("OBSERVED LOCKED XGBOOST SCORES (OCT-NOV 2024)")
print("=" * 80)
print(f"Total Rows: {len(df_test)}, Positives: {y_test.sum()}")
print(f"Random Baseline PR-AUC (Base Rate): {base_rate:.6f} ({base_rate*100:.2f}%)")
print(f"Observed PR-AUC : {obs_pr_auc:.6f}")
print(f"Observed ROC-AUC: {obs_roc_auc:.6f}")
print(f"Observed TP     : {obs_tp}")

# (a) Ward-cluster bootstrap: resample wards, keep both months, 2000 resamples, seed 42
rng = np.random.default_rng(42)
unique_wards = df_test["ward_id"].unique()
n_wards = len(unique_wards)

boot_pr_aucs = []
boot_roc_aucs = []

# Map ward_id to its rows in df_test
ward_to_indices = {w: df_test.index[df_test["ward_id"] == w].tolist() for w in unique_wards}

for _ in range(2000):
    selected_wards = rng.choice(unique_wards, size=n_wards, replace=True)
    sampled_indices = []
    for w in selected_wards:
        sampled_indices.extend(ward_to_indices[w])
    
    sub = df_test.loc[sampled_indices]
    y_sub = sub["is_blackspot_next_month_v2"].values
    probs_sub = sub["prob"].values
    
    if y_sub.sum() > 0 and (len(y_sub) - y_sub.sum()) > 0:
        boot_pr_aucs.append(average_precision_score(y_sub, probs_sub))
        boot_roc_aucs.append(roc_auc_score(y_sub, probs_sub))

pr_ci_low, pr_ci_high = np.percentile(boot_pr_aucs, [2.5, 97.5])
roc_ci_low, roc_ci_high = np.percentile(boot_roc_aucs, [2.5, 97.5])

print("\n" + "=" * 80)
print("(a) WARD-CLUSTER BOOTSTRAP RESULTS (2,000 RESAMPLES, SEED 42)")
print("=" * 80)
print(f"PR-AUC  : {obs_pr_auc:.4f}  [95% Cluster-Bootstrap CI: {pr_ci_low:.4f}, {pr_ci_high:.4f}]")
print(f"ROC-AUC : {obs_roc_auc:.4f}  [95% Cluster-Bootstrap CI: {roc_ci_low:.4f}, {roc_ci_high:.4f}]")

# (b) Permutation test: shuffle labels within each month 5000 times, seed 42
month_array = df_test["month"].values
y_array = df_test["is_blackspot_next_month_v2"].values
prob_array = df_test["prob"].values
pred_top25 = df_test["pred_top25"].values

# Assertions before permuting
assert set(np.unique(month_array)) == {10, 11}, f"Unexpected months: {set(np.unique(month_array))}"
assert np.sum(month_array == 10) == 198, f"Month 10 row count: {np.sum(month_array == 10)}"
assert np.sum(month_array == 11) == 198, f"Month 11 row count: {np.sum(month_array == 11)}"
assert len(df_test) == 396, f"Total rows: {len(df_test)}"
assert int(y_array.sum()) == 42, f"Total positives: {y_array.sum()}"
assert abs((y_array.sum() / len(y_array)) - 0.1061) < 1e-3, f"Base rate mismatch: {y_array.sum() / len(y_array)}"
assert len(y_array) == len(prob_array) == len(df_test), "Row alignment mismatch"
assert (df_test["is_blackspot_next_month_v2"].index == df_test["prob"].index).all(), "Index mismatch between y and score vector"
recomputed_pr_auc = float(average_precision_score(y_array, prob_array))
recomputed_roc_auc = float(roc_auc_score(y_array, prob_array))
assert abs(recomputed_pr_auc - 0.119457) < 1e-4, f"PR-AUC mismatch: {recomputed_pr_auc}"
assert abs(recomputed_roc_auc - 0.539952) < 1e-4, f"ROC-AUC mismatch: {recomputed_roc_auc}"

rng_perm = np.random.default_rng(42)
perm_pr_ge = 0
perm_tp_ge = 0
n_perms = 5000

for i in range(n_perms):
    perm_y = np.empty_like(y_array)
    for mo in (10, 11):
        ix = np.where(month_array == mo)[0]
        perm_y[ix] = rng_perm.permutation(y_array[ix])
    
    if i == 0:
        for mo in (10, 11):
            ix = np.where(month_array == mo)[0]
            assert perm_y[ix].sum() == y_array[ix].sum(), f"Month {mo} positive counts not preserved on first perm!"
            
    pr = average_precision_score(perm_y, prob_array)
    if pr >= obs_pr_auc:
        perm_pr_ge += 1
        
    cm = confusion_matrix(perm_y, pred_top25)
    tp = cm[1, 1]
    if tp >= obs_tp:
        perm_tp_ge += 1

p_pr_auc = (perm_pr_ge + 1) / (n_perms + 1)
p_tp = (perm_tp_ge + 1) / (n_perms + 1)

print("\n" + "=" * 80)
print("(b) PERMUTATION TEST RESULTS (5,000 PERMUTATIONS WITHIN MONTH, SEED 42)")
print("=" * 80)
print(f"Permutations with PR-AUC >= {obs_pr_auc:.4f} : {perm_pr_ge} / {n_perms}")
print(f"Empirical p-value for PR-AUC >= 0.1195       : p = {p_pr_auc:.4f}")
print(f"Permutations with TP >= {obs_tp}               : {perm_tp_ge} / {n_perms}")
print(f"Empirical p-value for TP >= 13 (Top 25% rule): p = {p_tp:.4f}")
print("=" * 80)
