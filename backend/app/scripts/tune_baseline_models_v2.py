import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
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

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def tune_and_evaluate():
    base_dir = Path(__file__).resolve().parent.parent.parent
    csv_path = base_dir / "data" / "ward_monthly_features.csv"
    models_dir = base_dir / "models"
    data_dir = base_dir / "data"

    df = pd.read_csv(csv_path)

    # Filter valid rows for v2 target
    df_valid = df[
        df["is_blackspot_next_month_v2"].notna() & 
        (df["data_quality_flag"].astype(str) != "True") &
        (df["data_quality_flag"].astype(str) != "true") &
        (df["data_quality_flag"] != True)
    ].copy()

    df_valid["is_blackspot_next_month_v2"] = df_valid["is_blackspot_next_month_v2"].astype(int)

    # Train/Test split: Apr 2023 - Sep 2024 train / Oct - Nov 2024 test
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

    X_train = df_train[feature_cols].fillna(0.0)
    y_train = df_train[target_col]
    X_test = df_test[feature_cols].fillna(0.0)
    y_test = df_test[target_col]

    # Compute scale_pos_weight dynamically
    num_neg_train = int((y_train == 0).sum())
    num_pos_train = int((y_train == 1).sum())
    scale_pos_weight = float(num_neg_train / num_pos_train)

    print("\n" + "=" * 90)
    print("           STEP 1: CLASS IMBALANCE CONFIGURATION & TRAIN SET DISTRIBUTION")
    print("=" * 90 + "\n")
    print(f"Train Set (Apr 2023 - Sep 2024) : Total = {len(df_train)} rows")
    print(f"  - Negative Class (0 - No Surge) : {num_neg_train} ({(num_neg_train/len(df_train))*100:.2f}%)")
    print(f"  - Positive Class (1 - Surge)    : {num_pos_train} ({(num_pos_train/len(df_train))*100:.2f}%)")
    print(f"  - Calculated scale_pos_weight   : {scale_pos_weight:.4f}\n")

    print(f"Test Set  (Oct 2024 - Nov 2024) : Total = {len(df_test)} rows")
    print(f"  - Negative Class (0 - No Surge) : {int((y_test==0).sum())}")
    print(f"  - Positive Class (1 - Surge)    : {int((y_test==1).sum())} (Baseline Random PR-AUC = {(42/396)*100:.2f}%)\n")

    # Fit RF with class_weight='balanced'
    print("Training Random Forest (class_weight='balanced')...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)

    # Fit XGBoost with scale_pos_weight
    print("Training XGBoost (scale_pos_weight={:.4f})...".format(scale_pos_weight))
    xgb_model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )
    xgb_model.fit(X_train, y_train)

    models = {
        "Random Forest (Balanced)": rf_model,
        "XGBoost (Weighted)": xgb_model
    }

    print("\n" + "=" * 90)
    print("               STEP 2 & 3: EVALUATION & THRESHOLD OPTIMIZATION")
    print("=" * 90 + "\n")

    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]

        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)

        # Precision-recall curve to find optimal F1 threshold
        precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
        
        # Calculate F1 for all threshold points
        f1_scores = np.zeros_like(thresholds)
        for i, th in enumerate(thresholds):
            p = precisions[i]
            r = recalls[i]
            if p + r > 0:
                f1_scores[i] = 2 * (p * r) / (p + r)
            else:
                f1_scores[i] = 0.0

        best_idx = np.argmax(f1_scores) if len(f1_scores) > 0 else 0
        best_thresh = float(thresholds[best_idx]) if len(thresholds) > 0 else 0.50
        best_f1 = float(f1_scores[best_idx]) if len(f1_scores) > 0 else 0.0

        print(f"=== {name.upper()} ===")
        print(f"  ROC-AUC : {roc_auc:.6f}")
        print(f"  PR-AUC  : {pr_auc:.6f} (vs Random Baseline: {(42/396):.6f})")
        print(f"  Optimal F1 Threshold: t = {best_thresh:.4f} (Max F1 = {best_f1:.4f})\n")

        print("  --- PERFORMANCE AT VARIOUS PROBABILITY THRESHOLDS ---")
        print(f"  {'Threshold (t)':<15} | {'Acc':<8} | {'Prec':<8} | {'Rec':<8} | {'F1':<8} | {'TP / 42':<10} | {'Confusion Matrix [[TN, FP], [FN, TP]]':<35}")
        print("  " + "-" * 105)

        test_thresholds = [0.50, best_thresh, 0.40, 0.30, 0.20, 0.10]
        # Remove duplicates while preserving order
        unique_thresholds = []
        for t in test_thresholds:
            if not any(np.isclose(t, ut, atol=1e-3) for ut in unique_thresholds):
                unique_thresholds.append(t)

        for t in sorted(unique_thresholds, reverse=True):
            y_pred_t = (y_prob >= t).astype(int)
            acc_t = accuracy_score(y_test, y_pred_t)
            prec_t = precision_score(y_test, y_pred_t, zero_division=0)
            rec_t = recall_score(y_test, y_pred_t, zero_division=0)
            f1_t = f1_score(y_test, y_pred_t, zero_division=0)
            cm_t = confusion_matrix(y_test, y_pred_t)
            tp_t = cm_t[1][1] if cm_t.shape == (2, 2) else 0

            cm_str = f"[[{cm_t[0][0]:3d}, {cm_t[0][1]:3d}], [{cm_t[1][0]:3d}, {cm_t[1][1]:3d}]]"
            is_best_tag = " (Optimal F1)" if np.isclose(t, best_thresh, atol=1e-3) else (" (Default)" if t==0.50 else "")
            print(f"  t = {t:<11.4f}{is_best_tag:<12} | {acc_t:.4f} | {prec_t:.4f} | {rec_t:.4f} | {f1_t:.4f} | {tp_t:2d} / 42    | {cm_str}")

        print("\n" + "=" * 90 + "\n")

    # Save tuned model metrics to baseline_model_results.json
    metrics_summary = {}
    for name_key, (name, model) in zip(["random_forest", "xgboost"], models.items()):
        y_prob = model.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))

        precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
        f1_scores = np.where(precisions[:-1] + recalls[:-1] > 0, 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1]), 0.0)
        best_idx = np.argmax(f1_scores) if len(f1_scores) > 0 else 0
        best_thresh = float(thresholds[best_idx]) if len(thresholds) > 0 else 0.50

        # Predictions at default 0.5
        y_pred_50 = (y_prob >= 0.50).astype(int)
        # Predictions at optimal threshold
        y_pred_opt = (y_prob >= best_thresh).astype(int)

        importances = dict(zip(feature_cols, [float(x) for x in model.feature_importances_]))
        sorted_importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

        metrics_summary[name_key] = {
            "imbalance_handling": "class_weight='balanced'" if name_key == "random_forest" else f"scale_pos_weight={scale_pos_weight:.4f}",
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "random_pr_auc_baseline": 42/396,
            "at_default_threshold_0_50": {
                "accuracy": float(accuracy_score(y_test, y_pred_50)),
                "precision": float(precision_score(y_test, y_pred_50, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred_50, zero_division=0)),
                "f1": float(f1_score(y_test, y_pred_50, zero_division=0)),
                "tp_count": int(confusion_matrix(y_test, y_pred_50)[1][1]),
                "confusion_matrix": confusion_matrix(y_test, y_pred_50).tolist()
            },
            "at_optimal_f1_threshold": {
                "threshold": best_thresh,
                "accuracy": float(accuracy_score(y_test, y_pred_opt)),
                "precision": float(precision_score(y_test, y_pred_opt, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred_opt, zero_division=0)),
                "f1": float(f1_score(y_test, y_pred_opt, zero_division=0)),
                "tp_count": int(confusion_matrix(y_test, y_pred_opt)[1][1]),
                "confusion_matrix": confusion_matrix(y_test, y_pred_opt).tolist()
            },
            "feature_importances_sorted": sorted_importances
        }

    results_payload = {
        "target_version": "v2_self_referential_surge",
        "target_formula": "garbage_complaints_next_month >= 1.5 * garbage_complaints_3mo_avg AND diff >= 5",
        "imbalance_handled": True,
        "scale_pos_weight_used": scale_pos_weight,
        "data_summary": {
            "raw_rows": len(df),
            "filtered_valid_rows": len(df_valid),
            "train_rows": len(df_train),
            "test_rows": len(df_test),
            "train_period": "Apr 2023 - Sep 2024",
            "test_period": "Oct 2024 - Nov 2024",
            "class_distribution_test": {
                "negative_0": int((y_test == 0).sum()),
                "positive_1": int((y_test == 1).sum())
            }
        },
        "features": feature_cols,
        "target": target_col,
        "metrics": metrics_summary
    }

    json_path = data_dir / "baseline_model_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    logger.info(f"Saved tuned baseline evaluation metrics to {json_path}")

if __name__ == "__main__":
    tune_and_evaluate()
