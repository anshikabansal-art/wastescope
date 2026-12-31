import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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

def train_and_evaluate_baselines_v2():
    base_dir = Path(__file__).resolve().parent.parent.parent
    csv_path = base_dir / "data" / "ward_monthly_features.csv"
    models_dir = base_dir / "models"
    data_dir = base_dir / "data"
    models_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    total_raw_rows = len(df)

    # Filter to valid training rows for is_blackspot_next_month_v2
    df_valid = df[
        df["is_blackspot_next_month_v2"].notna() & 
        (df["data_quality_flag"].astype(str) != "True") &
        (df["data_quality_flag"].astype(str) != "true") &
        (df["data_quality_flag"] != True)
    ].copy()

    df_valid["is_blackspot_next_month_v2"] = df_valid["is_blackspot_next_month_v2"].astype(int)
    filtered_row_count = len(df_valid)
    logger.info(f"Filtered valid row count for Target v2: {filtered_row_count} (Expected: 3956)")

    # Temporal Split:
    # Train: Apr 2023 - Sep 2024
    # Test: Oct 2024 - Nov 2024
    train_mask = (df_valid["year"] == 2023) | ((df_valid["year"] == 2024) & (df_valid["month"] <= 9))
    test_mask = (df_valid["year"] == 2024) & (df_valid["month"].isin([10, 11]))

    df_train = df_valid[train_mask].copy()
    df_test = df_valid[test_mask].copy()

    logger.info(f"Train split (Apr 2023 - Sep 2024): {len(df_train)} rows")
    logger.info(f"Test split  (Oct 2024 - Nov 2024): {len(df_test)} rows")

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

    X_train, y_train = df_train[feature_cols].fillna(0.0), df_train[target_col]
    X_test, y_test = df_test[feature_cols].fillna(0.0), df_test[target_col]

    logger.info(f"Training Random Forest classifier on target_v2...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)

    logger.info(f"Training XGBoost classifier on target_v2...")
    xgb_model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )
    xgb_model.fit(X_train, y_train)

    models = {
        "random_forest": rf_model,
        "xgboost": xgb_model
    }

    eval_results = {}
    metrics_summary = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_prob))
        cm = confusion_matrix(y_test, y_pred).tolist()

        importances = dict(zip(feature_cols, [float(x) for x in model.feature_importances_]))
        sorted_importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

        metrics_summary[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "roc_auc": roc_auc,
            "confusion_matrix": cm,
            "feature_importances_sorted": sorted_importances
        }

    rf_path = models_dir / "random_forest_baseline.joblib"
    xgb_path = models_dir / "xgboost_baseline.joblib"
    json_path = data_dir / "baseline_model_results.json"

    joblib.dump(rf_model, rf_path)
    joblib.dump(xgb_model, xgb_path)

    results_payload = {
        "target_version": "v2_self_referential_surge",
        "target_formula": "garbage_complaints_next_month >= 1.5 * garbage_complaints_3mo_avg AND diff >= 5",
        "data_summary": {
            "raw_rows": total_raw_rows,
            "filtered_valid_rows": filtered_row_count,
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

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    logger.info(f"Saved target_v2 models to {rf_path} and {xgb_path}")
    logger.info(f"Saved evaluation metrics to {json_path}")

if __name__ == "__main__":
    train_and_evaluate_baselines_v2()
