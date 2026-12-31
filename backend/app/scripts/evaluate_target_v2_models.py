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

def evaluate_v2_models():
    base_dir = Path(__file__).resolve().parent.parent.parent
    monthly_csv = base_dir / "data" / "ward_monthly_features.csv"
    ward_csv = base_dir / "data" / "ward_features.csv"

    df_monthly = pd.read_csv(monthly_csv)
    df_ward = pd.read_csv(ward_csv)

    # Filter valid rows for v2 target
    df_valid = df_monthly[
        df_monthly["is_blackspot_next_month_v2"].notna() & 
        (df_monthly["data_quality_flag"].astype(str) != "True") &
        (df_monthly["data_quality_flag"].astype(str) != "true") &
        (df_monthly["data_quality_flag"] != True)
    ].copy()

    df_valid["is_blackspot_next_month_v2"] = df_valid["is_blackspot_next_month_v2"].astype(int)

    # Merge population and area_km2
    df_merged = df_valid.merge(
        df_ward[["ward_id", "population", "area_km2"]],
        on="ward_id",
        how="left",
        suffixes=("", "_ward")
    )

    print("\n" + "=" * 90)
    print("                      STEP 4: LEAKAGE CHECK ON TARGET V2")
    print("=" * 90 + "\n")

    target = df_merged["is_blackspot_next_month_v2"]
    pop_dens = df_merged["population_density"]
    pop = df_merged["population"]

    r_pop_dens, p_pop_dens = pearsonr(pop_dens, target)
    rho_pop_dens, sp_pop_dens = spearmanr(pop_dens, target)

    r_pop, p_pop = pearsonr(pop, target)
    rho_pop, sp_pop = spearmanr(pop, target)

    r_garb, _ = pearsonr(df_merged["garbage_complaints"].fillna(0), target)
    r_garb_3mo, _ = pearsonr(df_merged["garbage_complaints_3mo_avg"].fillna(0), target)
    r_garb_prev, _ = pearsonr(df_merged["garbage_complaints_prev_month"].fillna(0), target)

    print("1. Correlation with NEW Target (is_blackspot_next_month_v2) across N=3,956 valid monthly records:")
    print(f"   - population_density : Pearson r = {r_pop_dens:+.4f} (p={p_pop_dens:.4f}), Spearman rho = {rho_pop_dens:+.4f}  (Was -0.7068)")
    print(f"   - population         : Pearson r = {r_pop:+.4f} (p={p_pop:.4f}), Spearman rho = {rho_pop:+.4f}  (Was -0.4818)")
    print(f"   - garbage_complaints : Pearson r = {r_garb:+.4f}")
    print(f"   - garb_3mo_avg       : Pearson r = {r_garb_3mo:+.4f}")
    print(f"   - garb_prev_month    : Pearson r = {r_garb_prev:+.4f}\n")

    # Ward-level analysis: Ever-flagged vs Never-flagged under v2
    ward_group = df_merged.groupby("ward_id").agg(
        ward_name=("ward_name", "first"),
        population=("population", "first"),
        population_density=("population_density", "first"),
        total_months=("is_blackspot_next_month_v2", "count"),
        flagged_months=("is_blackspot_next_month_v2", "sum")
    )
    ward_group["blackspot_rate"] = ward_group["flagged_months"] / ward_group["total_months"]
    ward_group["ever_flagged"] = ward_group["flagged_months"] > 0

    ever_flagged_v2 = ward_group[ward_group["ever_flagged"]]
    never_flagged_v2 = ward_group[~ward_group["ever_flagged"]]

    print("2. Ward-Level Distribution Under Target V2 (Total Wards = 198):")
    print(f"   - Wards EVER flagged as blackspot surge (>=1 month): {len(ever_flagged_v2)} wards")
    print(f"   - Wards NEVER flagged as blackspot surge (0 months) : {len(never_flagged_v2)} wards\n")

    print("   --- POPULATION Distribution (Ward Level) ---")
    print(f"   Ever-Flagged Wards  (N={len(ever_flagged_v2):3d}) : Mean = {ever_flagged_v2['population'].mean():10.1f} | Median = {ever_flagged_v2['population'].median():10.1f} | Min = {ever_flagged_v2['population'].min():8d} | Max = {ever_flagged_v2['population'].max():8d}")
    print(f"   Never-Flagged Wards (N={len(never_flagged_v2):3d}) : Mean = {never_flagged_v2['population'].mean():10.1f} | Median = {never_flagged_v2['population'].median():10.1f} | Min = {never_flagged_v2['population'].min():8d} | Max = {never_flagged_v2['population'].max():8d}\n")

    print("   --- POPULATION DENSITY (people/km2) Distribution (Ward Level) ---")
    print(f"   Ever-Flagged Wards  (N={len(ever_flagged_v2):3d}) : Mean = {ever_flagged_v2['population_density'].mean():10.1f} | Median = {ever_flagged_v2['population_density'].median():10.1f} | Min = {ever_flagged_v2['population_density'].min():8.1f} | Max = {ever_flagged_v2['population_density'].max():8.1f}")
    print(f"   Never-Flagged Wards (N={len(never_flagged_v2):3d}) : Mean = {never_flagged_v2['population_density'].mean():10.1f} | Median = {never_flagged_v2['population_density'].median():10.1f} | Min = {never_flagged_v2['population_density'].min():8.1f} | Max = {never_flagged_v2['population_density'].max():8.1f}\n")

    print("\n" + "=" * 90)
    print("                 STEP 3: RETRAIN MODELS ON TARGET V2 (POP DENSITY INCLUDED)")
    print("=" * 90 + "\n")

    # Train/Test split:
    # Train: Apr 2023 - Sep 2024
    # Test: Oct 2024 - Nov 2024
    train_mask = (df_merged["year"] == 2023) | ((df_merged["year"] == 2024) & (df_merged["month"] <= 9))
    test_mask = (df_merged["year"] == 2024) & (df_merged["month"].isin([10, 11]))

    df_train = df_merged[train_mask].copy()
    df_test = df_merged[test_mask].copy()

    print(f"Train split (Apr 2023 - Sep 2024): {len(df_train)} rows")
    print(f"Test split  (Oct 2024 - Nov 2024): {len(df_test)} rows")
    print(f"Test Class Distribution: 0 (No Surge) = {(df_test['is_blackspot_next_month_v2']==0).sum()}, 1 (Surge) = {(df_test['is_blackspot_next_month_v2']==1).sum()}\n")

    feature_cols = [
        "population_density",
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

    target_col = "is_blackspot_next_month_v2"

    X_train = df_train[feature_cols].fillna(0.0)
    y_train = df_train[target_col]
    X_test = df_test[feature_cols].fillna(0.0)
    y_test = df_test[target_col]

    rf_v2 = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_v2.fit(X_train, y_train)

    xgb_v2 = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )
    xgb_v2.fit(X_train, y_train)

    models = {
        "Random Forest (Target v2)": rf_v2,
        "XGBoost (Target v2)": xgb_v2
    }

    eval_results = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred).tolist()

        importances = dict(zip(feature_cols, [float(x) for x in model.feature_importances_]))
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

    print("\n" + "=" * 90)
    print("              STEP 5: FEATURE IMPORTANCES UNDER TARGET V2")
    print("=" * 90 + "\n")

    for name in ["Random Forest (Target v2)", "XGBoost (Target v2)"]:
        print(f"--- {name.upper()} FEATURE IMPORTANCES ---")
        sorted_imp = eval_results[name]["importances"]
        for rank, (feat, val) in enumerate(sorted_imp.items(), start=1):
            print(f"  {rank:2d}. {feat:<35} : {val:.6f} ({val*100:5.2f}%)")
        print()

if __name__ == "__main__":
    evaluate_v2_models()
