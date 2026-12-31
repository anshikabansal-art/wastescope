import hashlib
import json
import os
import sys
from pathlib import Path
import pandas as pd

# Paths
SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent.parent
DATA_DIR = BACKEND_DIR / "data"
LOG_FILE = SCRIPT_DIR / "run14.log"

def log(msg):
    print(msg)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def run_part_a():
    log("=" * 80)
    log("STARTING PART A: BASE-RATE DRIFT ANALYSIS (READ-ONLY)")
    log("=" * 80)

    # 1. Read frozen settings from build_tabular_baseline_cv.py
    cv_script_path = BACKEND_DIR / "app" / "scripts" / "build_tabular_baseline_cv.py"
    log(f"Reading frozen model settings from: {cv_script_path}")
    with open(cv_script_path, "r", encoding="utf-8") as f:
        cv_script_content = f.read()

    # Locate and print the exact settings
    log("\n--- EXACT FROZEN SETTINGS IN SOURCE SCRIPT ---")
    for line in cv_script_content.splitlines():
        if "XGBClassifier(" in line or "scale_pos_weight" in line or "feature_cols = [" in line or "is_blackspot_next_month_v2" in line:
            log(f"  {line.strip()}")
    log("----------------------------------------------\n")

    # 2. Load ward_monthly_features.csv and apply filtering
    csv_path = DATA_DIR / "ward_monthly_features.csv"
    log(f"Loading: {csv_path}")
    df_raw = pd.read_csv(csv_path)
    log(f"Raw rows: {len(df_raw)}")

    # Exact filter from build_tabular_baseline_cv.py
    df_valid = df_raw[
        df_raw["is_blackspot_next_month_v2"].notna() &
        (df_raw["data_quality_flag"].astype(str) != "True") &
        (df_raw["data_quality_flag"].astype(str) != "true") &
        (df_raw["data_quality_flag"] != True)
    ].copy()
    df_valid["is_blackspot_next_month_v2"] = df_valid["is_blackspot_next_month_v2"].astype(int)
    log(f"Valid rows: {len(df_valid)}")

    # Map months M1..M20 (M1 = 2023-04)
    ym_unique = sorted(df_valid[["year", "month"]].drop_duplicates().values.tolist())
    log(f"Found {len(ym_unique)} distinct year-month combinations.")

    assert len(ym_unique) == 20, f"Expected 20 months, got {len(ym_unique)}"
    assert ym_unique[0] == [2023, 4], f"Expected M1=2023-04, got {ym_unique[0]}"
    assert ym_unique[-1] == [2024, 11], f"Expected M20=2024-11, got {ym_unique[-1]}"

    month_mapping = {}
    base_rate_list = []

    log(f"{'Month':<6} | {'Year-Mo':<8} | {'Rows':<6} | {'Positives':<10} | {'Base Rate':<10}")
    log("-" * 52)
    for i, (y, m) in enumerate(ym_unique, 1):
        m_label = f"M{i}"
        ym_str = f"{y:04d}-{m:02d}"
        month_mapping[ym_str] = m_label

        sub = df_valid[(df_valid["year"] == y) & (df_valid["month"] == m)]
        rows = len(sub)
        pos = int((sub["is_blackspot_next_month_v2"] == 1).sum())
        br = pos / rows if rows > 0 else 0.0

        rec = {
            "month_index": i,
            "month_label": m_label,
            "year_month": ym_str,
            "year": int(y),
            "month": int(m),
            "rows": rows,
            "positives": pos,
            "base_rate": br,
            "is_locked_test": (i in [19, 20])
        }
        base_rate_list.append(rec)
        log(f"{m_label:<6} | {ym_str:<8} | {rows:<6} | {pos:<10} | {br:.4f} ({br*100:.2f}%)")

    # Save base_rate_by_month.json and base_rate_by_month.csv
    json_path = SCRIPT_DIR / "base_rate_by_month.json"
    csv_out_path = SCRIPT_DIR / "base_rate_by_month.csv"

    base_rate_payload = {
        "description": "Base rate of is_blackspot_next_month_v2 by month across all 20 valid months M1-M20",
        "total_valid_rows": len(df_valid),
        "total_positives": int((df_valid["is_blackspot_next_month_v2"] == 1).sum()),
        "overall_base_rate": float((df_valid["is_blackspot_next_month_v2"] == 1).sum() / len(df_valid)),
        "months": base_rate_list
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(base_rate_payload, f, indent=2)

    pd.DataFrame(base_rate_list).to_csv(csv_out_path, index=False)
    log(f"Saved: {json_path} (SHA-256: {file_sha256(json_path)})")
    log(f"Saved: {csv_out_path} (SHA-256: {file_sha256(csv_out_path)})")

    # 3. Read tabular_baseline_final.json and compute lift
    final_json_path = DATA_DIR / "tabular_baseline_final.json"
    log(f"\nReading baseline results from: {final_json_path}")
    with open(final_json_path, "r", encoding="utf-8") as f:
        final_data = json.load(f)

    cv_folds = final_data["step_1_time_series_cv_folds"]
    cv_xgb_pr = final_data["step_2_and_3_cv_evaluation"]["summary_across_folds"]["XGBoost"]["pr_auc_per_fold"]
    cv_xgb_roc = final_data["step_2_and_3_cv_evaluation"]["summary_across_folds"]["XGBoost"]["roc_auc_per_fold"]

    windows_comparison = []

    log("\nCV vs Test Lift Table:")
    log(f"{'Window':<18} | {'Val Months':<16} | {'Rows':<6} | {'Pos':<6} | {'BaseRate':<10} | {'PR-AUC':<10} | {'Lift':<8} | {'ROC-AUC':<10}")
    log("-" * 96)

    for i, fold in enumerate(cv_folds):
        f_num = fold["fold"]
        val_months = fold["val_months"]
        rows = fold["val_rows"]
        pos = fold["val_positives"]
        br = fold["val_baseline_random_pr_auc"]
        pr = cv_xgb_pr[i]
        roc = cv_xgb_roc[i]
        lift = pr / br if br > 0 else 0.0

        item = {
            "window": f"CV_Fold_{f_num}",
            "validation_period": val_months,
            "rows": rows,
            "positives": pos,
            "base_rate": br,
            "pr_auc": pr,
            "lift": lift,
            "roc_auc": roc
        }
        windows_comparison.append(item)
        log(f"{item['window']:<18} | {item['validation_period']:<16} | {rows:<6} | {pos:<6} | {br:<10.4f} | {pr:<10.4f} | {lift:<8.2f} | {roc:<10.4f}")

    # Add Locked Test
    test_eval = final_data["step_5_untouched_test_evaluation"]
    t_rows = test_eval["test_rows"]
    t_pos = test_eval["test_positives"]
    t_br = t_pos / t_rows
    t_pr = test_eval["test_metrics"]["pr_auc"]
    t_roc = test_eval["test_metrics"]["roc_auc"]
    t_lift = t_pr / t_br

    test_item = {
        "window": "Locked_Test",
        "validation_period": f"M19-M20 ({test_eval['test_period']})",
        "rows": t_rows,
        "positives": t_pos,
        "base_rate": t_br,
        "pr_auc": t_pr,
        "lift": t_lift,
        "roc_auc": t_roc
    }
    windows_comparison.append(test_item)
    log(f"{test_item['window']:<18} | {test_item['validation_period']:<16} | {t_rows:<6} | {t_pos:<6} | {t_br:<10.4f} | {t_pr:<10.4f} | {t_lift:<8.2f} | {t_roc:<10.4f}")

    cv_test_lift_path = SCRIPT_DIR / "cv_vs_test_lift.json"
    with open(cv_test_lift_path, "w", encoding="utf-8") as f:
        json.dump({
            "description": "Comparison of base rates, PR-AUC, lift, and ROC-AUC between 3 CV folds and locked test",
            "windows": windows_comparison
        }, f, indent=2)
    log(f"\nSaved: {cv_test_lift_path} (SHA-256: {file_sha256(cv_test_lift_path)})")
    log("=" * 80)
    log("PART A COMPLETED SUCCESSFULLY")
    log("=" * 80)

if __name__ == "__main__":
    run_part_a()

