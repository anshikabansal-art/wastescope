import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def run_leakage_investigation():
    base_dir = Path(__file__).resolve().parent.parent.parent
    monthly_csv = base_dir / "data" / "ward_monthly_features.csv"
    ward_csv = base_dir / "data" / "ward_features.csv"

    df_monthly = pd.read_csv(monthly_csv)
    df_ward = pd.read_csv(ward_csv)

    # Filter valid rows
    df_valid = df_monthly[
        df_monthly["is_blackspot_next_month"].notna() & 
        (df_monthly["data_quality_flag"].astype(str) != "True") &
        (df_monthly["data_quality_flag"].astype(str) != "true") &
        (df_monthly["data_quality_flag"] != True)
    ].copy()

    df_valid["is_blackspot_next_month"] = df_valid["is_blackspot_next_month"].astype(int)

    # Merge population and area_km2 from ward_features
    df_merged = df_valid.merge(
        df_ward[["ward_id", "population", "area_km2"]],
        on="ward_id",
        how="left",
        suffixes=("", "_ward")
    )

    print("\n" + "=" * 90)
    print("                      STEP 1: STRUCTURAL CORRELATION & POPULATION ANALYSIS")
    print("=" * 90 + "\n")

    # Correlations across all valid monthly records (N = 4550)
    target = df_merged["is_blackspot_next_month"]
    pop_dens = df_merged["population_density"]
    pop = df_merged["population"]
    area = df_merged["area_km2"]

    r_pop_dens, p_pop_dens = pearsonr(pop_dens, target)
    rho_pop_dens, sp_pop_dens = spearmanr(pop_dens, target)

    r_pop, p_pop = pearsonr(pop, target)
    rho_pop, sp_pop = spearmanr(pop, target)

    r_area, p_area = pearsonr(area, target)
    rho_area, sp_area = spearmanr(area, target)

    r_garb, _ = pearsonr(df_merged["garbage_complaints"].fillna(0), target)
    r_garb_3mo, _ = pearsonr(df_merged["garbage_complaints_3mo_avg"].fillna(0), target)
    r_road_dens, _ = pearsonr(df_merged["road_density_km_per_km2"].fillna(0), target)

    print("1. Correlation with Target (is_blackspot_next_month) across N=4,550 monthly records:")
    print(f"   - population_density : Pearson r = {r_pop_dens:+.4f} (p={p_pop_dens:.2e}), Spearman rho = {rho_pop_dens:+.4f}")
    print(f"   - population         : Pearson r = {r_pop:+.4f} (p={p_pop:.2e}), Spearman rho = {rho_pop:+.4f}")
    print(f"   - area_km2           : Pearson r = {r_area:+.4f} (p={p_area:.2e}), Spearman rho = {rho_area:+.4f}")
    print(f"   - garbage_complaints : Pearson r = {r_garb:+.4f}")
    print(f"   - garb_3mo_avg       : Pearson r = {r_garb_3mo:+.4f}")
    print(f"   - road_density       : Pearson r = {r_road_dens:+.4f}\n")

    # Ward-level analysis: Ever-flagged vs Never-flagged wards
    ward_group = df_merged.groupby("ward_id").agg(
        ward_name=("ward_name", "first"),
        population=("population", "first"),
        population_density=("population_density", "first"),
        area_km2=("area_km2", "first"),
        total_months=("is_blackspot_next_month", "count"),
        flagged_months=("is_blackspot_next_month", "sum")
    )
    ward_group["blackspot_rate"] = ward_group["flagged_months"] / ward_group["total_months"]
    ward_group["ever_flagged"] = ward_group["flagged_months"] > 0

    ever_flagged_wards = ward_group[ward_group["ever_flagged"]]
    never_flagged_wards = ward_group[~ward_group["ever_flagged"]]

    print("2. Ward-Level Analysis (Total Wards = 198):")
    print(f"   - Wards EVER flagged as blackspot (>=1 month): {len(ever_flagged_wards)} wards")
    print(f"   - Wards NEVER flagged as blackspot (0 months) : {len(never_flagged_wards)} wards\n")

    print("   --- POPULATION Distribution (Ward Level) ---")
    print(f"   Ever-Flagged Wards  (N={len(ever_flagged_wards):2d}) : Mean = {ever_flagged_wards['population'].mean():10.1f} | Median = {ever_flagged_wards['population'].median():10.1f} | Min = {ever_flagged_wards['population'].min():8d} | Max = {ever_flagged_wards['population'].max():8d}")
    print(f"   Never-Flagged Wards (N={len(never_flagged_wards):2d}) : Mean = {never_flagged_wards['population'].mean():10.1f} | Median = {never_flagged_wards['population'].median():10.1f} | Min = {never_flagged_wards['population'].min():8d} | Max = {never_flagged_wards['population'].max():8d}\n")

    print("   --- POPULATION DENSITY (people/km2) Distribution (Ward Level) ---")
    print(f"   Ever-Flagged Wards  (N={len(ever_flagged_wards):2d}) : Mean = {ever_flagged_wards['population_density'].mean():10.1f} | Median = {ever_flagged_wards['population_density'].median():10.1f} | Min = {ever_flagged_wards['population_density'].min():8.1f} | Max = {ever_flagged_wards['population_density'].max():8.1f}")
    print(f"   Never-Flagged Wards (N={len(never_flagged_wards):2d}) : Mean = {never_flagged_wards['population_density'].mean():10.1f} | Median = {never_flagged_wards['population_density'].median():10.1f} | Min = {never_flagged_wards['population_density'].min():8.1f} | Max = {never_flagged_wards['population_density'].max():8.1f}\n")

    print("   --- AREA (km2) Distribution (Ward Level) ---")
    print(f"   Ever-Flagged Wards  (N={len(ever_flagged_wards):2d}) : Mean = {ever_flagged_wards['area_km2'].mean():6.2f} | Median = {ever_flagged_wards['area_km2'].median():6.2f}")
    print(f"   Never-Flagged Wards (N={len(never_flagged_wards):2d}) : Mean = {never_flagged_wards['area_km2'].mean():6.2f} | Median = {never_flagged_wards['area_km2'].median():6.2f}\n")

    # Monthly Record Level comparison
    rec_pos = df_merged[df_merged["is_blackspot_next_month"] == 1]
    rec_neg = df_merged[df_merged["is_blackspot_next_month"] == 0]

    print("3. Record-Level Comparison (Monthly Observations N=4,550):")
    print(f"   - Blackspot Records     (N={len(rec_pos)}): Pop Density Mean = {rec_pos['population_density'].mean():10.1f}, Median = {rec_pos['population_density'].median():10.1f}")
    print(f"   - Non-Blackspot Records (N={len(rec_neg)}): Pop Density Mean = {rec_neg['population_density'].mean():10.1f}, Median = {rec_neg['population_density'].median():10.1f}\n")


    print("\n" + "=" * 90)
    print("      STEP 2: RETRAIN MODELS WITHOUT POPULATION_DENSITY (AND POPULATION)")
    print("=" * 90 + "\n")

    # Temporal split
    train_mask = (df_merged["year"] == 2023) | ((df_merged["year"] == 2024) & (df_merged["month"] <= 9))
    test_mask = (df_merged["year"] == 2024) & (df_merged["month"].isin([10, 11]))

    df_train = df_merged[train_mask].copy()
    df_test = df_merged[test_mask].copy()

    # Features excluding population_density (and population)
    feature_cols_no_pop = [
        "road_density_km_per_km2",
        "commercial_poi_density_per_km2",
        "waste_facility_density_per_km2",
        "ndvi_mean",
        "ndbi_mean",
        "garbage_complaints",
        "garbage_complaints_prev_month",
        "garbage_complaints_3mo_avg",
        "total_complaints",
        "resolution_rate",
        "monthly_rainfall_mm",
        "monthly_avg_temp_c"
    ]

    target_col = "is_blackspot_next_month"

    X_train = df_train[feature_cols_no_pop].fillna(0.0)
    y_train = df_train[target_col]
    X_test = df_test[feature_cols_no_pop].fillna(0.0)
    y_test = df_test[target_col]

    # Fit RF without population_density
    rf_no_pop = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_no_pop.fit(X_train, y_train)

    # Fit XGBoost without population_density
    xgb_no_pop = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )
    xgb_no_pop.fit(X_train, y_train)

    # Evaluate
    models = {
        "Random Forest (No Pop Density)": rf_no_pop,
        "XGBoost (No Pop Density)": xgb_no_pop
    }

    eval_results = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred).tolist()

        importances = dict(zip(feature_cols_no_pop, [float(x) for x in model.feature_importances_]))
        sorted_importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

        eval_results[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "roc_auc": roc_auc,
            "confusion_matrix": cm,
            "importances": sorted_importances
        }

        print(f"--- {name.upper()} ---")
        print(f"  Accuracy  : {acc:.6f} ({acc*100:.2f}%)")
        print(f"  Precision : {prec:.6f} ({prec*100:.2f}%)")
        print(f"  Recall    : {rec:.6f} ({rec*100:.2f}%)")
        print(f"  F1 Score  : {f1:.6f}")
        print(f"  ROC-AUC   : {roc_auc:.6f}")
        print(f"  Confusion Matrix [[TN, FP], [FN, TP]]:")
        print(f"    [[TN={cm[0][0]:3d}, FP={cm[0][1]:3d}],")
        print(f"     [FN={cm[1][0]:3d}, TP={cm[1][1]:3d}]]\n")

    print("=" * 90)
    print("COMPARISON: WITH vs WITHOUT POPULATION_DENSITY (Oct-Nov 2024 Test Set)")
    print("=" * 90)
    print(f"{'Model':<35} | {'ROC-AUC (With Pop)':<18} | {'ROC-AUC (No Pop)':<18} | {'F1 (With Pop)':<14} | {'F1 (No Pop)':<14}")
    print("-" * 105)
    print(f"{'Random Forest':<35} | {'0.993784':<18} | {eval_results['Random Forest (No Pop Density)']['roc_auc']:<18.6f} | {'0.941176':<14} | {eval_results['Random Forest (No Pop Density)']['f1']:<14.6f}")
    print(f"{'XGBoost':<35} | {'0.994223':<18} | {eval_results['XGBoost (No Pop Density)']['roc_auc']:<18.6f} | {'0.945813':<14} | {eval_results['XGBoost (No Pop Density)']['f1']:<14.6f}")
    print("-" * 105 + "\n")


    print("\n" + "=" * 90)
    print("            STEP 3: FEATURE IMPORTANCE RANKING (WITHOUT POPULATION_DENSITY)")
    print("=" * 90 + "\n")

    for name in ["Random Forest (No Pop Density)", "XGBoost (No Pop Density)"]:
        print(f"--- {name.upper()} FEATURE IMPORTANCES ---")
        sorted_imp = eval_results[name]["importances"]
        for rank, (feat, val) in enumerate(sorted_imp.items(), start=1):
            print(f"  {rank:2d}. {feat:<35} : {val:.6f} ({val*100:5.2f}%)")
        print()

if __name__ == "__main__":
    run_leakage_investigation()
