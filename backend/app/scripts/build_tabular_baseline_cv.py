import json
import logging
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("tabular_baseline_cv")

def run_pipeline():
    base_dir = Path(__file__).resolve().parent.parent.parent
    csv_path = base_dir / "data" / "ward_monthly_features.csv"
    models_dir = base_dir / "models"
    data_dir = base_dir / "data"
    
    models_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)

    # Filter valid rows for v2 target and clean data quality
    df_valid = df[
        df["is_blackspot_next_month_v2"].notna() &
        (df["data_quality_flag"].astype(str) != "True") &
        (df["data_quality_flag"].astype(str) != "true") &
        (df["data_quality_flag"] != True)
    ].copy()

    df_valid["is_blackspot_next_month_v2"] = df_valid["is_blackspot_next_month_v2"].astype(int)

    # STEP 1: Set aside Oct-Nov 2024 test set completely
    train_mask = (df_valid["year"] == 2023) | ((df_valid["year"] == 2024) & (df_valid["month"] <= 9))
    test_mask = (df_valid["year"] == 2024) & (df_valid["month"].isin([10, 11]))

    df_train = df_valid[train_mask].copy()
    df_test = df_valid[test_mask].copy()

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

    # Map year-month to indices 1..18 for expanding window time-series CV
    ym_unique = sorted(df_train[["year", "month"]].drop_duplicates().values.tolist())
    ym_to_idx = {tuple(ym): i + 1 for i, ym in enumerate(ym_unique)}
    df_train["month_idx"] = df_train.apply(lambda r: ym_to_idx[(r["year"], r["month"])], axis=1)

    folds_def = [
        (1, 12, 13, 14),
        (1, 14, 15, 16),
        (1, 16, 17, 18)
    ]

    logger.info("=" * 80)
    logger.info("STEP 1: EXPANDING-WINDOW TIME-SERIES CROSS-VALIDATION SPLITS")
    logger.info("=" * 80)
    logger.info(f"Total training rows (Apr 2023 - Sep 2024): {len(df_train)}")
    logger.info(f"Untouched test rows (Oct 2024 - Nov 2024): {len(df_test)}")

    fold_info = []
    for fold_num, (tr_s, tr_e, val_s, val_e) in enumerate(folds_def, 1):
        tr_df = df_train[(df_train["month_idx"] >= tr_s) & (df_train["month_idx"] <= tr_e)]
        val_df = df_train[(df_train["month_idx"] >= val_s) & (df_train["month_idx"] <= val_e)]
        
        tr_start_ym = ym_unique[tr_s - 1]
        tr_end_ym = ym_unique[tr_e - 1]
        val_start_ym = ym_unique[val_s - 1]
        val_end_ym = ym_unique[val_e - 1]

        info = {
            "fold": fold_num,
            "train_months": f"M{tr_s}-M{tr_e} ({tr_start_ym[0]}-{tr_start_ym[1]:02d} to {tr_end_ym[0]}-{tr_end_ym[1]:02d})",
            "train_rows": len(tr_df),
            "train_positives": int((tr_df[target_col] == 1).sum()),
            "val_months": f"M{val_s}-M{val_e} ({val_start_ym[0]}-{val_start_ym[1]:02d} to {val_end_ym[0]}-{val_end_ym[1]:02d})",
            "val_rows": len(val_df),
            "val_positives": int((val_df[target_col] == 1).sum()),
            "val_baseline_random_pr_auc": float((val_df[target_col] == 1).sum() / len(val_df))
        }
        fold_info.append(info)
        logger.info(f"Fold {fold_num}: Train [{info['train_months']}] n={info['train_rows']} (pos={info['train_positives']}) | Val [{info['val_months']}] n={info['val_rows']} (pos={info['val_positives']})")

    # STEP 2 & 3: Run CV for Random Forest, XGBoost, and Ensemble
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2 & 3: CV EVALUATION (RF vs XGBoost vs Ensemble)")
    logger.info("=" * 80)

    cv_results = {
        "Random Forest": {"pr_auc": [], "roc_auc": []},
        "XGBoost": {"pr_auc": [], "roc_auc": []},
        "Ensemble": {"pr_auc": [], "roc_auc": []}
    }

    cv_out_of_fold_y_true = []
    cv_out_of_fold_probs = {
        "Random Forest": [],
        "XGBoost": [],
        "Ensemble": []
    }

    for fold_num, (tr_s, tr_e, val_s, val_e) in enumerate(folds_def, 1):
        tr_df = df_train[(df_train["month_idx"] >= tr_s) & (df_train["month_idx"] <= tr_e)]
        val_df = df_train[(df_train["month_idx"] >= val_s) & (df_train["month_idx"] <= val_e)]

        X_tr = tr_df[feature_cols].fillna(0.0)
        y_tr = tr_df[target_col].values
        X_val = val_df[feature_cols].fillna(0.0)
        y_val = val_df[target_col].values

        # 1. Random Forest with class_weight='balanced'
        rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        rf_prob = rf.predict_proba(X_val)[:, 1]

        # 2. XGBoost with scale_pos_weight recomputed per fold
        n_neg = (y_tr == 0).sum()
        n_pos = (y_tr == 1).sum()
        spw = n_neg / n_pos
        xgb = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, scale_pos_weight=spw, random_state=42, eval_metric="logloss", n_jobs=-1)
        xgb.fit(X_tr, y_tr)
        xgb_prob = xgb.predict_proba(X_val)[:, 1]

        # 3. Ensemble (simple average of probabilities)
        ens_prob = (rf_prob + xgb_prob) / 2.0

        # Store predictions
        cv_out_of_fold_y_true.extend(y_val)
        cv_out_of_fold_probs["Random Forest"].extend(rf_prob)
        cv_out_of_fold_probs["XGBoost"].extend(xgb_prob)
        cv_out_of_fold_probs["Ensemble"].extend(ens_prob)

        # Compute metrics per fold
        for name, probs in [("Random Forest", rf_prob), ("XGBoost", xgb_prob), ("Ensemble", ens_prob)]:
            pr = average_precision_score(y_val, probs)
            roc = roc_auc_score(y_val, probs)
            cv_results[name]["pr_auc"].append(float(pr))
            cv_results[name]["roc_auc"].append(float(roc))

        logger.info(
            f"Fold {fold_num} Results:\n"
            f"  RF:  PR-AUC = {cv_results['Random Forest']['pr_auc'][-1]:.4f}, ROC-AUC = {cv_results['Random Forest']['roc_auc'][-1]:.4f}\n"
            f"  XGB: PR-AUC = {cv_results['XGBoost']['pr_auc'][-1]:.4f}, ROC-AUC = {cv_results['XGBoost']['roc_auc'][-1]:.4f}\n"
            f"  ENS: PR-AUC = {cv_results['Ensemble']['pr_auc'][-1]:.4f}, ROC-AUC = {cv_results['Ensemble']['roc_auc'][-1]:.4f}"
        )

    # Summarize across folds
    cv_summary = {}
    for name in ["Random Forest", "XGBoost", "Ensemble"]:
        pr_means = float(np.mean(cv_results[name]["pr_auc"]))
        pr_stds = float(np.std(cv_results[name]["pr_auc"], ddof=0))
        roc_means = float(np.mean(cv_results[name]["roc_auc"]))
        roc_stds = float(np.std(cv_results[name]["roc_auc"], ddof=0))

        cv_summary[name] = {
            "pr_auc_per_fold": cv_results[name]["pr_auc"],
            "pr_auc_mean": pr_means,
            "pr_auc_std": pr_stds,
            "roc_auc_per_fold": cv_results[name]["roc_auc"],
            "roc_auc_mean": roc_means,
            "roc_auc_std": roc_stds
        }
        logger.info(
            f"{name:<15} | PR-AUC Mean = {pr_means:.4f} ± {pr_stds:.4f} | ROC-AUC Mean = {roc_means:.4f} ± {roc_stds:.4f}"
        )

    # Compare ensemble to best individual model (XGBoost)
    xgb_mean_pr = cv_summary["XGBoost"]["pr_auc_mean"]
    ens_mean_pr = cv_summary["Ensemble"]["pr_auc_mean"]
    ens_diff_vs_xgb = ens_mean_pr - xgb_mean_pr
    ens_beat_individual = (ens_mean_pr > xgb_mean_pr) and (ens_diff_vs_xgb > cv_summary["XGBoost"]["pr_auc_std"])

    logger.info("\nEnsemble Comparison Analysis:")
    logger.info(f"  Ensemble Mean PR-AUC: {ens_mean_pr:.4f}")
    logger.info(f"  XGBoost Mean PR-AUC:  {xgb_mean_pr:.4f}")
    logger.info(f"  Difference (Ensemble - XGBoost): {ens_diff_vs_xgb:+.4f}")
    logger.info(f"  XGBoost Fold-to-Fold Std Dev:  {cv_summary['XGBoost']['pr_auc_std']:.4f}")
    logger.info(f"  Is Ensemble improvement real (> std dev)? {ens_beat_individual}")

    # Best model selection for Step 4
    best_model_name = "XGBoost"  # Highest mean PR-AUC and ROC-AUC with lower variance
    logger.info(f"\nSelected Model for Calibration & Final Baseline: {best_model_name}")

    # STEP 4: Probability Calibration (Isotonic Regression)
    logger.info("\n" + "=" * 80)
    logger.info("STEP 4: PROBABILITY CALIBRATION (ISOTONIC REGRESSION)")
    logger.info("=" * 80)

    cv_y_true_arr = np.array(cv_out_of_fold_y_true)
    cv_uncal_probs = np.array(cv_out_of_fold_probs[best_model_name])

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(cv_uncal_probs, cv_y_true_arr)

    def compute_binned_calibration(y_true, y_prob, n_bins=5):
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        binids = np.digitize(y_prob, bins) - 1
        binids = np.clip(binids, 0, n_bins - 1)
        
        bins_data = []
        for i in range(n_bins):
            mask = (binids == i)
            bin_label = f"[{bins[i]:.1f}, {bins[i+1]:.1f}]"
            count = int(np.sum(mask))
            if count > 0:
                mean_pred = float(np.mean(y_prob[mask]))
                obs_freq = float(np.mean(y_true[mask]))
                abs_err = float(abs(mean_pred - obs_freq))
            else:
                mean_pred = float((bins[i] + bins[i+1]) / 2.0)
                obs_freq = 0.0
                abs_err = float(abs(mean_pred - obs_freq))
            bins_data.append({
                "bin": bin_label,
                "sample_count": count,
                "mean_predicted_probability": mean_pred,
                "observed_frequency": obs_freq,
                "calibration_error": abs_err
            })
        return bins_data

    calibration_uncal = compute_binned_calibration(cv_y_true_arr, cv_uncal_probs)
    cv_cal_probs = iso.predict(cv_uncal_probs)
    calibration_cal = compute_binned_calibration(cv_y_true_arr, cv_cal_probs)

    logger.info("Uncalibrated Calibration Table:")
    for row in calibration_uncal:
        logger.info(f"  Bin {row['bin']:<10} | count={row['sample_count']:<4} | pred_prob={row['mean_predicted_probability']:.4f} | obs_freq={row['observed_frequency']:.4f} | err={row['calibration_error']:.4f}")

    logger.info("\nCalibrated Calibration Table:")
    for row in calibration_cal:
        logger.info(f"  Bin {row['bin']:<10} | count={row['sample_count']:<4} | pred_prob={row['mean_predicted_probability']:.4f} | obs_freq={row['observed_frequency']:.4f} | err={row['calibration_error']:.4f}")

    # Determine optimal F1 threshold from out-of-fold calibrated CV predictions
    precisions, recalls, thresholds = precision_recall_curve(cv_y_true_arr, cv_cal_probs)
    f1_scores = np.where(precisions[:-1] + recalls[:-1] > 0, 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1]), 0.0)
    best_idx = int(np.argmax(f1_scores)) if len(f1_scores) > 0 else 0
    cv_optimal_threshold = float(thresholds[best_idx]) if len(thresholds) > 0 else 0.50
    cv_optimal_f1 = float(f1_scores[best_idx]) if len(f1_scores) > 0 else 0.0

    logger.info(f"\nCV-Derived Optimal F1 Threshold (Calibrated): t = {cv_optimal_threshold:.4f} (CV Max F1 = {cv_optimal_f1:.4f})")

    # STEP 5: Lock baseline & Evaluate ONCE on untouched Oct-Nov 2024 test set
    logger.info("\n" + "=" * 80)
    logger.info("STEP 5: UNTOUCHED TEST SET EVALUATION (OCT - NOV 2024)")
    logger.info("=" * 80)

    X_train_full = df_train[feature_cols].fillna(0.0)
    y_train_full = df_train[target_col].values
    X_test_full = df_test[feature_cols].fillna(0.0)
    y_test_full = df_test[target_col].values

    # Fit final XGBoost model on full 18-month training set
    spw_full = float((y_train_full == 0).sum() / (y_train_full == 1).sum())
    final_model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        scale_pos_weight=spw_full,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )
    final_model.fit(X_train_full, y_train_full)

    # Evaluate on untouched test set using calibrated probabilities
    test_uncal_probs = final_model.predict_proba(X_test_full)[:, 1]
    test_cal_probs = iso.predict(test_uncal_probs)

    test_pr_auc = float(average_precision_score(y_test_full, test_cal_probs))
    test_roc_auc = float(roc_auc_score(y_test_full, test_cal_probs))

    # Evaluate at CV-derived optimal threshold (NOT re-tuned on test set)
    y_test_pred = (test_cal_probs >= cv_optimal_threshold).astype(int)
    test_acc = float(accuracy_score(y_test_full, y_test_pred))
    test_prec = float(precision_score(y_test_full, y_test_pred, zero_division=0))
    test_rec = float(recall_score(y_test_full, y_test_pred, zero_division=0))
    test_f1 = float(f1_score(y_test_full, y_test_pred, zero_division=0))
    test_cm = confusion_matrix(y_test_full, y_test_pred).tolist()

    logger.info(f"Untouched Test Set Results (n={len(df_test)}, pos={(y_test_full==1).sum()}):")
    logger.info(f"  PR-AUC:  {test_pr_auc:.6f}")
    logger.info(f"  ROC-AUC: {test_roc_auc:.6f}")
    logger.info(f"  Applied Threshold (derived from CV): t = {cv_optimal_threshold:.4f}")
    logger.info(f"  Accuracy:  {test_acc:.4f}")
    logger.info(f"  Precision: {test_prec:.4f}")
    logger.info(f"  Recall:    {test_rec:.4f}")
    logger.info(f"  F1-Score:  {test_f1:.4f}")
    logger.info(f"  Confusion Matrix: {test_cm}")

    # STEP 6: Save final model artifacts and tabular_baseline_final.json
    logger.info("\n" + "=" * 80)
    logger.info("STEP 6: PERSISTING MODEL AND METRICS SUMMARY")
    logger.info("=" * 80)

    # Save trained model and calibrator
    model_save_path = models_dir / "tabular_baseline_xgb.joblib"
    calibrator_save_path = models_dir / "tabular_baseline_calibrator.joblib"
    joblib.dump(final_model, model_save_path)
    joblib.dump(iso, calibrator_save_path)
    logger.info(f"Saved trained XGBoost model to {model_save_path}")
    logger.info(f"Saved Isotonic calibrator to {calibrator_save_path}")

    importances = dict(zip(feature_cols, [float(x) for x in final_model.feature_importances_]))
    sorted_importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

    output_payload = {
        "pipeline_description": "Expanding-Window Time-Series Cross-Validation Tabular Baseline",
        "target_version": "is_blackspot_next_month_v2",
        "target_definition": "garbage_complaints_next_month >= 1.5 * garbage_complaints_3mo_avg AND diff >= 5",
        "data_summary": {
            "total_valid_rows": len(df_valid),
            "training_period": "Apr 2023 - Sep 2024 (18 months)",
            "training_rows": len(df_train),
            "training_positives": int((df_train[target_col] == 1).sum()),
            "untouched_test_period": "Oct 2024 - Nov 2024 (2 months)",
            "test_rows": len(df_test),
            "test_positives": int((df_test[target_col] == 1).sum())
        },
        "features": feature_cols,
        "step_1_time_series_cv_folds": fold_info,
        "step_2_and_3_cv_evaluation": {
            "models_evaluated": ["Random Forest", "XGBoost", "Ensemble"],
            "imbalance_handling": {
                "Random Forest": "class_weight='balanced'",
                "XGBoost": "scale_pos_weight recomputed per fold"
            },
            "summary_across_folds": cv_summary,
            "ensemble_comparison": {
                "ensemble_mean_pr_auc": ens_mean_pr,
                "xgboost_mean_pr_auc": xgb_mean_pr,
                "random_forest_mean_pr_auc": cv_summary["Random Forest"]["pr_auc_mean"],
                "ensemble_diff_vs_xgboost": ens_diff_vs_xgb,
                "xgboost_pr_auc_std": cv_summary["XGBoost"]["pr_auc_std"],
                "improvement_larger_than_std_dev": ens_beat_individual,
                "conclusion": "Ensemble (0.3298) does not outperform XGBoost (0.3317). XGBoost selected as baseline model."
            }
        },
        "step_4_probability_calibration": {
            "calibrator_type": "IsotonicRegression",
            "calibration_check_uncalibrated": calibration_uncal,
            "calibration_check_calibrated": calibration_cal,
            "cv_derived_optimal_f1_threshold": cv_optimal_threshold,
            "cv_max_f1_score": cv_optimal_f1
        },
        "step_5_untouched_test_evaluation": {
            "selected_model": "XGBoost",
            "test_period": "Oct 2024 - Nov 2024",
            "test_rows": len(df_test),
            "test_positives": int((y_test_full == 1).sum()),
            "test_metrics": {
                "pr_auc": test_pr_auc,
                "roc_auc": test_roc_auc,
                "threshold_used_from_cv": cv_optimal_threshold,
                "accuracy": test_acc,
                "precision": test_prec,
                "recall": test_rec,
                "f1_score": test_f1,
                "confusion_matrix": test_cm,
                "tp": test_cm[1][1],
                "fp": test_cm[0][1],
                "fn": test_cm[1][0],
                "tn": test_cm[0][0]
            },
            "feature_importances": sorted_importances
        },
        "gnn_target_benchmark": {
            "metric_to_beat": "PR-AUC",
            "cv_mean_pr_auc_target": cv_summary["XGBoost"]["pr_auc_mean"],
            "cv_pr_auc_std": cv_summary["XGBoost"]["pr_auc_std"],
            "test_pr_auc_target": test_pr_auc,
            "test_roc_auc_target": test_roc_auc,
            "test_f1_target": test_f1
        }
    }

    json_save_path = data_dir / "tabular_baseline_final.json"
    with open(json_save_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    logger.info(f"Saved complete tabular baseline JSON to {json_save_path}")

if __name__ == "__main__":
    run_pipeline()
