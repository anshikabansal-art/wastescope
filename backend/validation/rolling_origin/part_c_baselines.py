import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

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

def run_part_c():
    log("=" * 80)
    log("STARTING PART C: PRE-REGISTERED NAIVE BASELINES & SENSITIVITY VARIANT")
    log("=" * 80)

    # 1. Load data
    csv_path = DATA_DIR / "ward_monthly_features.csv"
    df_raw = pd.read_csv(csv_path)

    df_valid = df_raw[
        df_raw["is_blackspot_next_month_v2"].notna() &
        (df_raw["data_quality_flag"].astype(str) != "True") &
        (df_raw["data_quality_flag"].astype(str) != "true") &
        (df_raw["data_quality_flag"] != True)
    ].copy()
    df_valid["is_blackspot_next_month_v2"] = df_valid["is_blackspot_next_month_v2"].astype(int)

    ym_unique = sorted(df_valid[["year", "month"]].drop_duplicates().values.tolist())
    ym_to_idx = {tuple(ym): i + 1 for i, ym in enumerate(ym_unique)}
    df_valid["month_idx"] = df_valid.apply(lambda r: ym_to_idx[(r["year"], r["month"])], axis=1)

    # Load Part B predictions for primary 13-feature model on M7-M18
    preds_b_path = SCRIPT_DIR / "rolling_origin_predictions.csv"
    assert preds_b_path.exists(), "Part B predictions CSV not found!"
    df_b = pd.read_csv(preds_b_path)

    feature_cols_13 = [
        "population_density", "road_density_km_per_km2", "commercial_poi_density_per_km2",
        "waste_facility_density_per_km2", "ndvi_mean", "ndbi_mean", "garbage_complaints",
        "garbage_complaints_prev_month", "garbage_complaints_3mo_avg", "total_complaints",
        "resolution_rate", "monthly_rainfall_mm", "monthly_avg_temp_c"
    ]
    feature_cols_12 = [c for c in feature_cols_13 if c != "population_density"]
    target_col = "is_blackspot_next_month_v2"

    log("Features for 12-feature sensitivity variant (GAP-07 without population_density):")
    for c in feature_cols_12:
        log(f"  - {c}")

    # 2. Compute 12-feature model predictions for M7..M18
    log("\nFitting 12-feature sensitivity model on rolling-origin folds M7..M18...")
    preds_12feat_list = []
    for t in range(7, 19):
        tr_df = df_valid[df_valid["month_idx"].between(1, t - 1)].copy()
        ev_df = df_valid[df_valid["month_idx"] == t].copy()

        X_tr = tr_df[feature_cols_12].fillna(0.0)
        y_tr = tr_df[target_col].values
        X_ev = ev_df[feature_cols_12].fillna(0.0)
        y_ev = ev_df[target_col].values

        spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
        xgb12 = XGBClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=6,
            scale_pos_weight=spw, random_state=42, eval_metric="logloss", n_jobs=-1
        )
        xgb12.fit(X_tr, y_tr)
        probs_12 = xgb12.predict_proba(X_ev)[:, 1]

        k_flagged = max(1, int(np.ceil(0.25 * len(ev_df))))
        top_k = np.argsort(-probs_12, kind="stable")[:k_flagged]
        pred_top25_12 = np.zeros(len(ev_df), dtype=int)
        pred_top25_12[top_k] = 1

        ev_copy = ev_df[["ward_id", "year", "month", "month_idx", target_col]].copy()
        ev_copy["prob_12"] = probs_12
        ev_copy["pred_top25_12"] = pred_top25_12
        preds_12feat_list.append(ev_copy)

    df_12feat_eval = pd.concat(preds_12feat_list, ignore_index=True)
    df_b["prob_12"] = df_12feat_eval["prob_12"].values
    df_b["pred_top25_12"] = df_12feat_eval["pred_top25_12"].values

    # 3. Compute Baselines B1 & B2 scores on M7..M18
    # B1 persistence: garbage_complaints
    df_b["score_b1_persistence"] = df_b["garbage_complaints"].fillna(0.0)
    # B2 momentum: garbage_complaints / max(garbage_complaints_3mo_avg, 1)
    denom = np.maximum(df_b["garbage_complaints_3mo_avg"].fillna(0.0).values, 1.0)
    df_b["score_b2_momentum"] = df_b["garbage_complaints"].fillna(0.0).values / denom

    # Flag top 25% per month for B1 and B2
    df_b["pred_top25_b1"] = 0
    df_b["pred_top25_b2"] = 0

    for m in range(7, 19):
        m_idx = df_b.index[df_b["month_idx"] == m]
        n_m = len(m_idx)
        k_m = max(1, int(np.ceil(0.25 * n_m)))

        # B1
        scores_b1 = df_b.loc[m_idx, "score_b1_persistence"].values
        top_b1 = np.argsort(-scores_b1, kind="stable")[:k_m]
        df_b.loc[m_idx[top_b1], "pred_top25_b1"] = 1

        # B2
        scores_b2 = df_b.loc[m_idx, "score_b2_momentum"].values
        top_b2 = np.argsort(-scores_b2, kind="stable")[:k_m]
        df_b.loc[m_idx[top_b2], "pred_top25_b2"] = 1

    # 4. Also evaluate Primary Model, Sensitivity Variant, and Baselines on LOCKED TEST (M19-M20)
    log("\nEvaluating Primary Model, 12-feat Sensitivity Variant, and Baselines on LOCKED TEST (M19-M20)...")
    df_tr_locked = df_valid[df_valid["month_idx"].between(1, 18)].copy()
    df_test_locked = df_valid[df_valid["month_idx"].isin([19, 20])].copy()

    # 13-feature locked model
    spw_18 = float((df_tr_locked[target_col] == 0).sum() / (df_tr_locked[target_col] == 1).sum())
    xgb13_locked = XGBClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=6,
        scale_pos_weight=spw_18, random_state=42, eval_metric="logloss", n_jobs=-1
    )
    xgb13_locked.fit(df_tr_locked[feature_cols_13].fillna(0.0), df_tr_locked[target_col].values)
    probs_13_test = xgb13_locked.predict_proba(df_test_locked[feature_cols_13].fillna(0.0))[:, 1]

    # 12-feature locked model
    xgb12_locked = XGBClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=6,
        scale_pos_weight=spw_18, random_state=42, eval_metric="logloss", n_jobs=-1
    )
    xgb12_locked.fit(df_tr_locked[feature_cols_12].fillna(0.0), df_tr_locked[target_col].values)
    probs_12_test = xgb12_locked.predict_proba(df_test_locked[feature_cols_12].fillna(0.0))[:, 1]

    df_test_locked["prob_13"] = probs_13_test
    df_test_locked["prob_12"] = probs_12_test
    df_test_locked["score_b1_persistence"] = df_test_locked["garbage_complaints"].fillna(0.0)
    denom_test = np.maximum(df_test_locked["garbage_complaints_3mo_avg"].fillna(0.0).values, 1.0)
    df_test_locked["score_b2_momentum"] = df_test_locked["garbage_complaints"].fillna(0.0).values / denom_test

    df_test_locked["pred_top25_13"] = 0
    df_test_locked["pred_top25_12"] = 0
    df_test_locked["pred_top25_b1"] = 0
    df_test_locked["pred_top25_b2"] = 0

    for m in [19, 20]:
        m_idx = df_test_locked.index[df_test_locked["month_idx"] == m]
        k_m = max(1, int(np.ceil(0.25 * len(m_idx))))

        top_13 = np.argsort(-df_test_locked.loc[m_idx, "prob_13"].values, kind="stable")[:k_m]
        df_test_locked.loc[m_idx[top_13], "pred_top25_13"] = 1

        top_12 = np.argsort(-df_test_locked.loc[m_idx, "prob_12"].values, kind="stable")[:k_m]
        df_test_locked.loc[m_idx[top_12], "pred_top25_12"] = 1

        top_b1 = np.argsort(-df_test_locked.loc[m_idx, "score_b1_persistence"].values, kind="stable")[:k_m]
        df_test_locked.loc[m_idx[top_b1], "pred_top25_b1"] = 1

        top_b2 = np.argsort(-df_test_locked.loc[m_idx, "score_b2_momentum"].values, kind="stable")[:k_m]
        df_test_locked.loc[m_idx[top_b2], "pred_top25_b2"] = 1

    # Verify locked test PR-AUC matches exactly
    y_test_locked = df_test_locked[target_col].values
    test_13_pr = average_precision_score(y_test_locked, probs_13_test)
    assert abs(test_13_pr - 0.119457) < 1e-4, f"Mismatch on locked test PR-AUC: {test_13_pr}"
    log(f"Locked test PR-AUC verified: {test_13_pr:.6f}")

    # 5. Bootstrap Paired Difference Function
    def run_paired_bootstrap(df_data, model_score_col, model_flag_col, base_score_col, base_flag_col, is_chance=False):
        unique_w = df_data["ward_id"].unique()
        n_w = len(unique_w)
        w_map = {w: df_data.index[df_data["ward_id"] == w].values for w in unique_w}

        rng = np.random.default_rng(42)
        y_vals = df_data[target_col].values
        m_scores = df_data[model_score_col].values
        m_flags = df_data[model_flag_col].values

        if not is_chance:
            b_scores = df_data[base_score_col].values
            b_flags = df_data[base_flag_col].values

        diff_prs = []
        diff_lifts = []
        diff_tps = []

        for _ in range(2000):
            sel_w = rng.choice(unique_w, size=n_w, replace=True)
            sel_idx = np.concatenate([w_map[w] for w in sel_w])

            sub_y = y_vals[sel_idx]
            sub_pos = sub_y.sum()
            sub_total = len(sub_y)

            if sub_pos > 0 and sub_pos < sub_total:
                sub_br = sub_pos / sub_total
                sub_m_score = m_scores[sel_idx]
                sub_m_flag = m_flags[sel_idx]

                pr_m = average_precision_score(sub_y, sub_m_score)
                lift_m = pr_m / sub_br
                tp_m = int(((sub_y == 1) & (sub_m_flag == 1)).sum())

                if is_chance:
                    # Chance PR-AUC = base rate -> lift = 1.0; Chance TP = flag_count * base rate
                    pr_b = sub_br
                    lift_b = 1.0
                    tp_b = (sub_m_flag.sum() / sub_total) * sub_pos
                else:
                    sub_b_score = b_scores[sel_idx]
                    sub_b_flag = b_flags[sel_idx]
                    pr_b = average_precision_score(sub_y, sub_b_score)
                    lift_b = pr_b / sub_br
                    tp_b = int(((sub_y == 1) & (sub_b_flag == 1)).sum())

                diff_prs.append(pr_m - pr_b)
                diff_lifts.append(lift_m - lift_b)
                diff_tps.append(tp_m - tp_b)

        return {
            "diff_pr_auc_ci_95": [float(np.percentile(diff_prs, 2.5)), float(np.percentile(diff_prs, 97.5))],
            "diff_lift_ci_95": [float(np.percentile(diff_lifts, 2.5)), float(np.percentile(diff_lifts, 97.5))],
            "diff_tp_ci_95": [float(np.percentile(diff_tps, 2.5)), float(np.percentile(diff_tps, 97.5))]
        }

    # 6. Evaluation helper
    def evaluate_suite(df_data_in, dataset_name):
        df_data = df_data_in.reset_index(drop=True)
        n_total = len(df_data)
        y_true = df_data[target_col].values
        n_pos = int(y_true.sum())
        br = float(n_pos / n_total)

        # Total flagged
        k_tot = int(df_data["pred_top25"].sum() if "pred_top25" in df_data else df_data["pred_top25_13"].sum())
        expected_tp_chance = (k_tot / n_total) * n_pos

        models_evaluated = {}

        # 1. Primary Model (13 features)
        score_col = "prob" if "prob" in df_data else "prob_13"
        flag_col = "pred_top25" if "pred_top25" in df_data else "pred_top25_13"
        pr_13 = float(average_precision_score(y_true, df_data[score_col]))
        roc_13 = float(roc_auc_score(y_true, df_data[score_col]))
        tp_13 = int(((y_true == 1) & (df_data[flag_col] == 1)).sum())
        lift_13 = float(pr_13 / br)

        models_evaluated["Primary_Model_XGB_13feat"] = {
            "name": "XGBoost (13 features, frozen)",
            "rows": n_total, "positives": n_pos, "base_rate": br,
            "flagged": k_tot, "tp": tp_13, "expected_tp": expected_tp_chance,
            "tp_rate_among_flagged": float(tp_13 / k_tot),
            "tp_lift": float(tp_13 / expected_tp_chance),
            "pr_auc": pr_13, "lift": lift_13, "roc_auc": roc_13,
            "paired_diff_vs_model": None
        }

        # 2. B1 Persistence
        pr_b1 = float(average_precision_score(y_true, df_data["score_b1_persistence"]))
        roc_b1 = float(roc_auc_score(y_true, df_data["score_b1_persistence"]))
        tp_b1 = int(((y_true == 1) & (df_data["pred_top25_b1"] == 1)).sum())
        lift_b1 = float(pr_b1 / br)
        ci_b1 = run_paired_bootstrap(df_data, score_col, flag_col, "score_b1_persistence", "pred_top25_b1")

        models_evaluated["B1_Persistence"] = {
            "name": "B1 Persistence (garbage_complaints)",
            "rows": n_total, "positives": n_pos, "base_rate": br,
            "flagged": int(df_data["pred_top25_b1"].sum()), "tp": tp_b1, "expected_tp": expected_tp_chance,
            "tp_rate_among_flagged": float(tp_b1 / int(df_data["pred_top25_b1"].sum())),
            "tp_lift": float(tp_b1 / expected_tp_chance),
            "pr_auc": pr_b1, "lift": lift_b1, "roc_auc": roc_b1,
            "paired_diff_vs_model": {
                "diff_pr_auc": pr_13 - pr_b1,
                "diff_pr_auc_ci_95": ci_b1["diff_pr_auc_ci_95"],
                "diff_lift": lift_13 - lift_b1,
                "diff_lift_ci_95": ci_b1["diff_lift_ci_95"],
                "diff_tp": tp_13 - tp_b1,
                "diff_tp_ci_95": ci_b1["diff_tp_ci_95"]
            }
        }

        # 3. B2 Momentum
        pr_b2 = float(average_precision_score(y_true, df_data["score_b2_momentum"]))
        roc_b2 = float(roc_auc_score(y_true, df_data["score_b2_momentum"]))
        tp_b2 = int(((y_true == 1) & (df_data["pred_top25_b2"] == 1)).sum())
        lift_b2 = float(pr_b2 / br)
        ci_b2 = run_paired_bootstrap(df_data, score_col, flag_col, "score_b2_momentum", "pred_top25_b2")

        models_evaluated["B2_Momentum"] = {
            "name": "B2 Momentum (complaints / max(3mo_avg, 1))",
            "rows": n_total, "positives": n_pos, "base_rate": br,
            "flagged": int(df_data["pred_top25_b2"].sum()), "tp": tp_b2, "expected_tp": expected_tp_chance,
            "tp_rate_among_flagged": float(tp_b2 / int(df_data["pred_top25_b2"].sum())),
            "tp_lift": float(tp_b2 / expected_tp_chance),
            "pr_auc": pr_b2, "lift": lift_b2, "roc_auc": roc_b2,
            "paired_diff_vs_model": {
                "diff_pr_auc": pr_13 - pr_b2,
                "diff_pr_auc_ci_95": ci_b2["diff_pr_auc_ci_95"],
                "diff_lift": lift_13 - lift_b2,
                "diff_lift_ci_95": ci_b2["diff_lift_ci_95"],
                "diff_tp": tp_13 - tp_b2,
                "diff_tp_ci_95": ci_b2["diff_tp_ci_95"]
            }
        }

        # 4. B3 Chance
        ci_b3 = run_paired_bootstrap(df_data, score_col, flag_col, None, None, is_chance=True)
        models_evaluated["B3_Chance"] = {
            "name": "B3 Chance (analytic expectation)",
            "rows": n_total, "positives": n_pos, "base_rate": br,
            "flagged": k_tot, "tp": expected_tp_chance, "expected_tp": expected_tp_chance,
            "tp_rate_among_flagged": float(expected_tp_chance / k_tot),
            "tp_lift": 1.0,
            "pr_auc": br, "lift": 1.0, "roc_auc": 0.50,
            "paired_diff_vs_model": {
                "diff_pr_auc": pr_13 - br,
                "diff_pr_auc_ci_95": ci_b3["diff_pr_auc_ci_95"],
                "diff_lift": lift_13 - 1.0,
                "diff_lift_ci_95": ci_b3["diff_lift_ci_95"],
                "diff_tp": tp_13 - expected_tp_chance,
                "diff_tp_ci_95": ci_b3["diff_tp_ci_95"]
            }
        }

        # 5. Sensitivity Variant: 12 features (without population_density)
        score_12_col = "prob_12"
        flag_12_col = "pred_top25_12"
        pr_12 = float(average_precision_score(y_true, df_data[score_12_col]))
        roc_12 = float(roc_auc_score(y_true, df_data[score_12_col]))
        tp_12 = int(((y_true == 1) & (df_data[flag_12_col] == 1)).sum())
        lift_12 = float(pr_12 / br)
        ci_12 = run_paired_bootstrap(df_data, score_col, flag_col, score_12_col, flag_12_col)

        models_evaluated["Sensitivity_12feat_no_pop_density"] = {
            "name": "Sensitivity: XGBoost (12 feat, no pop density)",
            "rows": n_total, "positives": n_pos, "base_rate": br,
            "flagged": int(df_data[flag_12_col].sum()), "tp": tp_12, "expected_tp": expected_tp_chance,
            "tp_rate_among_flagged": float(tp_12 / int(df_data[flag_12_col].sum())),
            "tp_lift": float(tp_12 / expected_tp_chance),
            "pr_auc": pr_12, "lift": lift_12, "roc_auc": roc_12,
            "paired_diff_vs_model": {
                "diff_pr_auc": pr_13 - pr_12,
                "diff_pr_auc_ci_95": ci_12["diff_pr_auc_ci_95"],
                "diff_lift": lift_13 - lift_12,
                "diff_lift_ci_95": ci_12["diff_lift_ci_95"],
                "diff_tp": tp_13 - tp_12,
                "diff_tp_ci_95": ci_12["diff_tp_ci_95"]
            }
        }

        return models_evaluated

    # Run evaluations
    log("\n" + "=" * 80)
    log("PART C EVALUATION ON ROLLING-ORIGIN MONTHS (M7-M18)")
    log("=" * 80)
    eval_rolling = evaluate_suite(df_b, "Rolling-Origin M7-M18")

    log(f"{'Model/Baseline':<36} | {'TP':<6} | {'ExpTP':<6} | {'TPLift':<6} | {'PR-AUC':<8} | {'Lift':<6} | {'ROC':<6} | {'Paired dLift (95% CI)':<26}")
    log("-" * 115)
    for k, m in eval_rolling.items():
        diff_str = "-"
        if m["paired_diff_vs_model"] is not None:
            dl = m["paired_diff_vs_model"]["diff_lift"]
            ci = m["paired_diff_vs_model"]["diff_lift_ci_95"]
            diff_str = f"{dl:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"
        log(f"{m['name']:<36} | {m['tp']:<6.1f} | {m['expected_tp']:<6.1f} | {m['tp_lift']:<6.2f} | {m['pr_auc']:<8.4f} | {m['lift']:<6.2f} | {m['roc_auc']:<6.4f} | {diff_str:<26}")

    log("\n" + "=" * 80)
    log("PART C REFERENCE ROW: LOCKED TEST MONTHS (M19-M20)")
    log("('baselines added after the locked evaluation; formulas fixed before running; no tuning')")
    log("=" * 80)
    eval_locked = evaluate_suite(df_test_locked, "Locked Test M19-M20")

    log(f"{'Model/Baseline':<36} | {'TP':<6} | {'ExpTP':<6} | {'TPLift':<6} | {'PR-AUC':<8} | {'Lift':<6} | {'ROC':<6} | {'Paired dLift (95% CI)':<26}")
    log("-" * 115)
    for k, m in eval_locked.items():
        diff_str = "-"
        if m["paired_diff_vs_model"] is not None:
            dl = m["paired_diff_vs_model"]["diff_lift"]
            ci = m["paired_diff_vs_model"]["diff_lift_ci_95"]
            diff_str = f"{dl:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"
        log(f"{m['name']:<36} | {m['tp']:<6.1f} | {m['expected_tp']:<6.1f} | {m['tp_lift']:<6.2f} | {m['pr_auc']:<8.4f} | {m['lift']:<6.2f} | {m['roc_auc']:<6.4f} | {diff_str:<26}")

    # Save results
    part_c_payload = {
        "description": "Pre-registered naive baselines (B1 persistence, B2 momentum, B3 chance) and sensitivity variant (12 features)",
        "reference_note": "Baselines added after the locked evaluation; formulas fixed before running; no tuning. Primary claim stays Part B; Part C is descriptive.",
        "rolling_origin_eval_M7_M18": eval_rolling,
        "locked_test_reference_eval_M19_M20": eval_locked
    }

    out_json_path = SCRIPT_DIR / "baselines_and_sensitivity_results.json"
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(part_c_payload, f, indent=2)
    log(f"\nSaved: {out_json_path} (SHA-256: {file_sha256(out_json_path)})")

    # Save updated rolling origin predictions with baselines and sensitivity columns
    preds_full_path = SCRIPT_DIR / "rolling_origin_predictions_with_baselines.csv"
    df_b.to_csv(preds_full_path, index=False)
    log(f"Saved: {preds_full_path} (SHA-256: {file_sha256(preds_full_path)})")

    log("=" * 80)
    log("PART C COMPLETED SUCCESSFULLY")
    log("=" * 80)

if __name__ == "__main__":
    run_part_c()
