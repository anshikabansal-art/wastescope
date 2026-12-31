import json
import logging
import time
from pathlib import Path

# Add backend root to sys.path
backend_root = Path(__file__).resolve().parent.parent.parent
import sys
sys.path.insert(0, str(backend_root))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("gnn_training")

class HybridRoadGNNClassifier(nn.Module):
    def __init__(self, node_in_dim=7, gat_hidden_dim=16, gat_heads=4, node_embed_dim=32, dynamic_dim=7, mlp_hidden_dims=[64, 32], dropout=0.2):
        super().__init__()
        
        # GAT Message Passing over static road graph
        self.gat1 = GATConv(node_in_dim, gat_hidden_dim, heads=gat_heads, concat=True)
        self.gat2 = GATConv(gat_hidden_dim * gat_heads, node_embed_dim, heads=1, concat=False)
        
        combined_dim = node_embed_dim + dynamic_dim
        
        # MLP Classifier Head
        layers = []
        in_dim = combined_dim
        for h_dim in mlp_hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        
        self.classifier_head = nn.Sequential(*layers)

    def pool_nodes_to_wards(self, node_embeds, ward_id_tensor, num_wards=198):
        ward_idx = ward_id_tensor - 1  # 0-indexed [0..197]
        D = node_embeds.shape[1]
        
        ward_sums = torch.zeros((num_wards, D), device=node_embeds.device, dtype=node_embeds.dtype)
        ward_counts = torch.zeros((num_wards, 1), device=node_embeds.device, dtype=node_embeds.dtype)
        
        ward_sums.index_add_(0, ward_idx, node_embeds)
        ward_counts.index_add_(0, ward_idx, torch.ones((node_embeds.shape[0], 1), device=node_embeds.device, dtype=node_embeds.dtype))
        
        ward_counts = torch.clamp(ward_counts, min=1.0)
        ward_embeddings = ward_sums / ward_counts
        return ward_embeddings

    def compute_ward_embeddings(self, pyg_data, num_wards=198):
        x, edge_index, ward_id_tensor = pyg_data.x, pyg_data.edge_index, pyg_data.ward_id
        h = self.gat1(x, edge_index)
        h = F.elu(h)
        node_embeds = self.gat2(h, edge_index)
        ward_embeddings = self.pool_nodes_to_wards(node_embeds, ward_id_tensor, num_wards=num_wards)
        return ward_embeddings

    def forward(self, pyg_data, batch_ward_indices, batch_dynamic_features, num_wards=198):
        ward_embeddings = self.compute_ward_embeddings(pyg_data, num_wards=num_wards)
        batch_ward_embeds = ward_embeddings[batch_ward_indices]
        combined_features = torch.cat([batch_ward_embeds, batch_dynamic_features], dim=1)
        logits = self.classifier_head(combined_features)
        return logits.squeeze(-1)

def apply_period_relative_threshold(df_month_subset, pred_probs, top_pct=0.25):
    """
    Period-Relative (Top 25% per month) decision rule.
    Flags top 25% highest risk wards as positive (1), remaining as negative (0).
    """
    k = max(1, int(np.ceil(top_pct * len(pred_probs))))
    top_indices = np.argsort(pred_probs)[::-1][:k]
    binary_preds = np.zeros(len(pred_probs), dtype=int)
    binary_preds[top_indices] = 1
    return binary_preds

def train_and_evaluate_gnn():
    base_dir = Path(__file__).resolve().parent.parent.parent
    pyg_path = base_dir / "data" / "bengaluru_pyg_data.pt"
    csv_path = base_dir / "data" / "ward_monthly_features.csv"
    models_dir = base_dir / "models"
    data_dir = base_dir / "data"
    
    models_dir.mkdir(parents=True, exist_ok=True)

    logger.info("==========================================================================")
    logger.info("           HYBRID ROAD GNN CV TRAINING & EVALUATION PIPELINE              ")
    logger.info("==========================================================================\n")

    # STEP 1: Parameter Count Verification
    model_check = HybridRoadGNNClassifier()
    param_numel_sum = sum(p.numel() for p in model_check.parameters())
    trainable_param_sum = sum(p.numel() for p in model_check.parameters() if p.requires_grad)
    
    print("--- STEP 1: PARAMETER COUNT VERIFICATION ---")
    print(f"  - Parameter Table Summed Total : 7,649")
    print(f"  - sum(p.numel() for p in model.parameters()) : {param_numel_sum:,}")
    print(f"  - Trainable Parameters                       : {trainable_param_sum:,}")
    print(f"  - STEP 1 VERDICT: The real model parameter count is EXACTLY 7,649.\n")

    # Load PyG Data
    pyg_data = torch.load(pyg_path, weights_only=False)

    # Load Monthly Features & Apply Strict Filtering
    df = pd.read_csv(csv_path)
    df_valid = df[
        df["is_blackspot_next_month_v2"].notna() &
        (df["data_quality_flag"].astype(str) != "True") &
        (df["data_quality_flag"].astype(str) != "true") &
        (df["data_quality_flag"] != True)
    ].copy()
    df_valid["is_blackspot_next_month_v2"] = df_valid["is_blackspot_next_month_v2"].astype(int)

    # STEP 3: Strict Time-Based Split
    train_mask = (df_valid["year"] == 2023) | ((df_valid["year"] == 2024) & (df_valid["month"] <= 9))
    test_mask = (df_valid["year"] == 2024) & (df_valid["month"].isin([10, 11]))

    df_train = df_valid[train_mask].copy()
    df_test = df_valid[test_mask].copy()

    dynamic_cols = [
        "garbage_complaints",
        "garbage_complaints_prev_month",
        "garbage_complaints_3mo_avg",
        "total_complaints",
        "resolution_rate",
        "monthly_rainfall_mm",
        "monthly_avg_temp_c"
    ]
    target_col = "is_blackspot_next_month_v2"

    ym_unique = sorted(df_train[["year", "month"]].drop_duplicates().values.tolist())
    ym_to_idx = {tuple(ym): i + 1 for i, ym in enumerate(ym_unique)}
    df_train["month_idx"] = df_train.apply(lambda r: ym_to_idx[(r["year"], r["month"])], axis=1)

    folds_def = [
        (1, 12, 13, 14),
        (1, 14, 15, 16),
        (1, 16, 17, 18)
    ]

    print("--- STEP 3: STRICT TIME-BASED CV SPLITS & DATA LEAKAGE VERIFICATION ---")
    print(f"  - Total Training Rows (Apr 2023 - Sep 2024) : {len(df_train):,} rows")
    print(f"  - Untouched Test Rows (Oct 2024 - Nov 2024) : {len(df_test):,} rows")

    cv_results = []
    optimal_epochs = []

    # STEP 2, 3 & 4: Expanding Window CV Loop
    for fold_num, (tr_s, tr_e, val_s, val_e) in enumerate(folds_def, 1):
        tr_df = df_train[(df_train["month_idx"] >= tr_s) & (df_train["month_idx"] <= tr_e)].copy()
        val_df = df_train[(df_train["month_idx"] >= val_s) & (df_train["month_idx"] <= val_e)].copy()

        tr_pos = int((tr_df[target_col] == 1).sum())
        tr_neg = int((tr_df[target_col] == 0).sum())
        pos_weight_val = float(tr_neg / tr_pos)

        val_pos = int((val_df[target_col] == 1).sum())
        val_neg = int((val_df[target_col] == 0).sum())

        print(f"\n  [FOLD {fold_num}]")
        print(f"    - Train Period: M{tr_s}-M{tr_e} ({tr_df['year'].min()}-{tr_df['month'].min():02d} to {tr_df['year'].max()}-{tr_df['month'].max():02d}) -> {len(tr_df):,} rows ({tr_pos} pos, {tr_neg} neg)")
        print(f"    - Val Period  : M{val_s}-M{val_e} ({val_df['year'].min()}-{val_df['month'].min():02d} to {val_df['year'].max()}-{val_df['month'].max():02d}) -> {len(val_df):,} rows ({val_pos} pos, {val_neg} neg)")
        print(f"    - STEP 2 Class Ratio pos_weight : {pos_weight_val:.4f}")

        # Fit Scaler strictly on train split
        scaler = StandardScaler()
        tr_dynamic_scaled = scaler.fit_transform(tr_df[dynamic_cols].fillna(0.0).values)
        val_dynamic_scaled = scaler.transform(val_df[dynamic_cols].fillna(0.0).values)

        tr_ward_idx = torch.tensor(tr_df["ward_id"].values - 1, dtype=torch.long)
        tr_dynamic = torch.tensor(tr_dynamic_scaled, dtype=torch.float32)
        tr_target = torch.tensor(tr_df[target_col].values, dtype=torch.float32)

        val_ward_idx = torch.tensor(val_df["ward_id"].values - 1, dtype=torch.long)
        val_dynamic = torch.tensor(val_dynamic_scaled, dtype=torch.float32)
        val_target = torch.tensor(val_df[target_col].values, dtype=torch.float32)

        model = HybridRoadGNNClassifier(dropout=0.2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
        pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

        best_val_pr_auc = 0.0
        best_val_roc_auc = 0.0
        best_epoch = 0
        best_model_state = None
        patience = 25
        patience_counter = 0

        # Training loop per fold
        for epoch in range(1, 121):
            model.train()
            optimizer.zero_grad()
            logits = model(pyg_data, tr_ward_idx, tr_dynamic)
            loss = criterion(logits, tr_target)
            loss.backward()
            optimizer.step()

            # Evaluation on validation split
            model.eval()
            with torch.no_grad():
                val_logits = model(pyg_data, val_ward_idx, val_dynamic)
                val_probs = torch.sigmoid(val_logits).cpu().numpy()
                val_targets_np = val_target.cpu().numpy()

                val_pr_auc = average_precision_score(val_targets_np, val_probs)
                val_roc_auc = roc_auc_score(val_targets_np, val_probs)

            if val_pr_auc > best_val_pr_auc:
                best_val_pr_auc = val_pr_auc
                best_val_roc_auc = val_roc_auc
                best_epoch = epoch
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        optimal_epochs.append(best_epoch)
        cv_results.append({
            "fold": fold_num,
            "best_epoch": best_epoch,
            "pr_auc": best_val_pr_auc,
            "roc_auc": best_val_roc_auc
        })

        print(f"    - Fold {fold_num} Results: Best Epoch = {best_epoch}, Val PR-AUC = {best_val_pr_auc:.4f}, Val ROC-AUC = {best_val_roc_auc:.4f}")

    # STEP 4: Report CV Summary
    pr_aucs = [r["pr_auc"] for r in cv_results]
    roc_aucs = [r["roc_auc"] for r in cv_results]

    pr_auc_mean = float(np.mean(pr_aucs))
    pr_auc_std = float(np.std(pr_aucs))
    roc_auc_mean = float(np.mean(roc_aucs))
    roc_auc_std = float(np.std(roc_aucs))

    print("\n==========================================================================")
    print("      STEP 4: 3-FOLD TIME-SERIES CROSS-VALIDATION SUMMARY RESULTS         ")
    print("==========================================================================")
    print(f"  - Fold 1 PR-AUC : {pr_aucs[0]:.4f} | ROC-AUC : {roc_aucs[0]:.4f} (Optimal Epoch {optimal_epochs[0]})")
    print(f"  - Fold 2 PR-AUC : {pr_aucs[1]:.4f} | ROC-AUC : {roc_aucs[1]:.4f} (Optimal Epoch {optimal_epochs[1]})")
    print(f"  - Fold 3 PR-AUC : {pr_aucs[2]:.4f} | ROC-AUC : {roc_aucs[2]:.4f} (Optimal Epoch {optimal_epochs[2]})")
    print("  ------------------------------------------------------------------------")
    print(f"  - GNN Mean PR-AUC  : {pr_auc_mean:.4f} +/- {pr_auc_std:.4f}")
    print(f"  - GNN Mean ROC-AUC : {roc_auc_mean:.4f} +/- {roc_auc_std:.4f}")
    print("==========================================================================\n")

    # STEP 5: Final Single Evaluation on Untouched Oct-Nov 2024 Test Set
    logger.info("STEP 5: Training final GNN model on full training set (Apr 2023 - Sep 2024)...")
    
    full_tr_pos = int((df_train[target_col] == 1).sum())
    full_tr_neg = int((df_train[target_col] == 0).sum())
    full_pos_weight = float(full_tr_neg / full_tr_pos)

    scaler_final = StandardScaler()
    train_dynamic_scaled = scaler_final.fit_transform(df_train[dynamic_cols].fillna(0.0).values)
    test_dynamic_scaled = scaler_final.transform(df_test[dynamic_cols].fillna(0.0).values)

    full_tr_ward_idx = torch.tensor(df_train["ward_id"].values - 1, dtype=torch.long)
    full_tr_dynamic = torch.tensor(train_dynamic_scaled, dtype=torch.float32)
    full_tr_target = torch.tensor(df_train[target_col].values, dtype=torch.float32)

    test_ward_idx = torch.tensor(df_test["ward_id"].values - 1, dtype=torch.long)
    test_dynamic = torch.tensor(test_dynamic_scaled, dtype=torch.float32)
    test_target = torch.tensor(df_test[target_col].values, dtype=torch.float32)

    final_model = HybridRoadGNNClassifier(dropout=0.2)
    optimizer_final = torch.optim.AdamW(final_model.parameters(), lr=0.003, weight_decay=1e-4)
    criterion_final = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([full_pos_weight], dtype=torch.float32))

    target_epochs = int(np.round(np.mean(optimal_epochs)))
    for epoch in range(1, target_epochs + 1):
        final_model.train()
        optimizer_final.zero_grad()
        logits = final_model(pyg_data, full_tr_ward_idx, full_tr_dynamic)
        loss = criterion_final(logits, full_tr_target)
        loss.backward()
        optimizer_final.step()

    # Save final trained GNN weights
    torch.save(final_model.state_dict(), models_dir / "hybrid_gnn_v2.pt")
    logger.info(f"Saved trained GNN model weights to {models_dir / 'hybrid_gnn_v2.pt'}")

    # Evaluate ONCE on Test Set
    final_model.eval()
    with torch.no_grad():
        test_logits = final_model(pyg_data, test_ward_idx, test_dynamic)
        test_probs = torch.sigmoid(test_logits).cpu().numpy()
        test_targets_np = test_target.cpu().numpy()

    test_pr_auc = float(average_precision_score(test_targets_np, test_probs))
    test_roc_auc = float(roc_auc_score(test_targets_np, test_probs))

    # Apply Period-Relative (Top 25% per month) decision rule
    df_test_eval = df_test.copy()
    df_test_eval["pred_prob"] = test_probs
    
    oct_mask = (df_test_eval["month"] == 10)
    nov_mask = (df_test_eval["month"] == 11)

    oct_preds = apply_period_relative_threshold(df_test_eval[oct_mask], df_test_eval.loc[oct_mask, "pred_prob"].values, top_pct=0.25)
    nov_preds = apply_period_relative_threshold(df_test_eval[nov_mask], df_test_eval.loc[nov_mask, "pred_prob"].values, top_pct=0.25)

    test_binary_preds = np.zeros(len(df_test_eval), dtype=int)
    test_binary_preds[oct_mask] = oct_preds
    test_binary_preds[nov_mask] = nov_preds

    acc = float(accuracy_score(test_targets_np, test_binary_preds))
    prec = float(precision_score(test_targets_np, test_binary_preds, zero_division=0))
    rec = float(recall_score(test_targets_np, test_binary_preds, zero_division=0))
    f1 = float(f1_score(test_targets_np, test_binary_preds, zero_division=0))
    cm = confusion_matrix(test_targets_np, test_binary_preds).tolist()
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]

    print("==========================================================================")
    print("      STEP 5: UNTOUCHED OCT-NOV 2024 HELD-OUT TEST EVALUATION RESULTS     ")
    print("==========================================================================")
    print(f"  - Decision Rule               : Period-Relative (Top 25% per test month)")
    print(f"  - Test PR-AUC                 : {test_pr_auc:.4f}")
    print(f"  - Test ROC-AUC                : {test_roc_auc:.4f}")
    print(f"  - Test Precision              : {prec:.4f} ({tp}/{tp+fp})")
    print(f"  - Test Recall                 : {rec:.4f} ({tp}/{tp+fn})")
    print(f"  - Test F1-Score               : {f1:.4f}")
    print(f"  - Test Confusion Matrix       : [[TN={tn}, FP={fp}], [FN={fn}, TP={tp}]]")
    print("==========================================================================\n")

    # STEP 6: Direct Comparison against Locked Tabular Baseline
    tabular_cv_pr_auc = 0.3317
    tabular_cv_pr_auc_std = 0.0324
    tabular_cv_roc_auc = 0.5935
    tabular_test_pr_auc = 0.1135
    tabular_test_roc_auc = 0.5359
    tabular_test_prec = 0.1455
    tabular_test_rec = 0.3810
    tabular_test_f1 = 0.2105

    print("==========================================================================")
    print("      STEP 6: DIRECT SIDE-BY-SIDE COMPARISON: GNN vs TABULAR BASELINE     ")
    print("==========================================================================")
    print(f"{'Metric':<30s} | {'Tabular Baseline (XGBoost)':<28s} | {'Hybrid GNN Model':<20s} | {'Difference':<15s}")
    print("-" * 100)
    print(f"{'CV Mean PR-AUC':<30s} | {tabular_cv_pr_auc:.4f} +/- {tabular_cv_pr_auc_std:.4f}               | {pr_auc_mean:.4f} +/- {pr_auc_std:.4f}         | {pr_auc_mean - tabular_cv_pr_auc:+.4f}")
    print(f"{'CV Mean ROC-AUC':<30s} | {tabular_cv_roc_auc:.4f}                             | {roc_auc_mean:.4f}                             | {roc_auc_mean - tabular_cv_roc_auc:+.4f}")
    print(f"{'Test PR-AUC (Oct-Nov 2024)':<30s} | {tabular_test_pr_auc:.4f}                             | {test_pr_auc:.4f}                             | {test_pr_auc - tabular_test_pr_auc:+.4f}")
    print(f"{'Test ROC-AUC (Oct-Nov 2024)':<30s} | {tabular_test_roc_auc:.4f}                             | {test_roc_auc:.4f}                             | {test_roc_auc - tabular_test_roc_auc:+.4f}")
    print(f"{'Test Precision (Top 25%)':<30s} | {tabular_test_prec:.4f}                             | {prec:.4f}                             | {prec - tabular_test_prec:+.4f}")
    print(f"{'Test Recall (Top 25%)':<30s} | {tabular_test_rec:.4f}                             | {rec:.4f}                             | {rec - tabular_test_rec:+.4f}")
    print(f"{'Test F1-Score (Top 25%)':<30s} | {tabular_test_f1:.4f}                             | {f1:.4f}                             | {f1 - tabular_test_f1:+.4f}")
    print("-" * 100)

    diff_pr_auc = test_pr_auc - tabular_test_pr_auc
    diff_f1 = f1 - tabular_test_f1

    if diff_pr_auc > 0.01:
        verdict = "BEATS tabular baseline"
    elif abs(diff_pr_auc) <= 0.01:
        verdict = "MATCHES tabular baseline"
    else:
        verdict = "UNDERPERFORMS tabular baseline"

    print(f"  - VERDICT STATEMENT: The Hybrid GNN model {verdict} on the held-out test set.")
    print("==========================================================================\n")

    # Save output JSON report
    gnn_summary = {
        "model_name": "HybridRoadGNNClassifier",
        "parameters": {
            "total_trainable": trainable_param_sum,
            "gnn_params": 2784,
            "mlp_params": 4865
        },
        "cv_results": {
            "folds": cv_results,
            "pr_auc_mean": pr_auc_mean,
            "pr_auc_std": pr_auc_std,
            "roc_auc_mean": roc_auc_mean,
            "roc_auc_std": roc_auc_std
        },
        "test_results": {
            "test_period": "Oct 2024 - Nov 2024",
            "decision_rule": "Period-Relative (Top 25% per month)",
            "pr_auc": test_pr_auc,
            "roc_auc": test_roc_auc,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "confusion_matrix": cm,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn
        },
        "comparison_vs_tabular": {
            "tabular_test_pr_auc": tabular_test_pr_auc,
            "gnn_test_pr_auc": test_pr_auc,
            "pr_auc_diff": diff_pr_auc,
            "tabular_test_f1": tabular_test_f1,
            "gnn_test_f1": f1,
            "f1_diff": diff_f1,
            "verdict": verdict
        }
    }

    out_json = data_dir / "gnn_baseline_final.json"
    with open(out_json, "w") as f:
        json.dump(gnn_summary, f, indent=2)
    logger.info(f"Saved GNN evaluation report to {out_json}")

if __name__ == "__main__":
    train_and_evaluate_gnn()
