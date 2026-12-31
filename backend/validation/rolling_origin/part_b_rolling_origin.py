import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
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

def run_part_b():
    log("=" * 80)
    log("STARTING PART B: ROLLING-ORIGIN BACKTEST (EXPLORATORY, 12 MONTHS M7-M18)")
    log("=" * 80)

    # Pre-registered reading rule statement (written before looking at results)
    pre_registered_rule = (
        "PRE-REGISTERED READING RULE: 'evidence of skill' only if permutation p < 0.05 "
        "AND the lower bound of the pooled-lift bootstrap CI > 1.0. "
        "Otherwise write 'not distinguishable from chance'. "
        "The XGBoost settings were chosen in earlier work whose validation months overlap M13-M18, "
        "so these months are NOT clean out-of-sample months and any positive result is optimistic; "
        "M7-M12 are the cleaner months (report pooled results for M7-M12 and M13-M18 separately)."
    )
    log(pre_registered_rule + "\n")

    # 1. Load data and apply frozen valid filter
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

    log(f"Total valid dataset rows: {len(df_valid)}")
    log("Frozen Feature Columns (13):")
    for fc in feature_cols:
        log(f"  - {fc}")

    # Verify locked test is untouched (M19-M20)
    test_rows_df = df_valid[df_valid["month_idx"].isin([19, 20])]
    log(f"\nLocked test set (M19-M20) set aside untouched: {len(test_rows_df)} rows, pos={(test_rows_df[target_col]==1).sum()}")

    # 2. Rolling-origin backtest for t in 7..18
    monthly_records = []
    eval_predictions = []

    log("\n" + "=" * 80)
    log("ROLLING-ORIGIN TRAIN/EVALUATION PER MONTH (M7..M18)")
    log("=" * 80)
    log(f"{'EvalMo':<7} | {'Year-Mo':<8} | {'TrainMo':<9} | {'TrRows':<6} | {'TrPos':<6} | {'EvRows':<6} | {'EvPos':<6} | {'BaseRate':<8} | {'PR-AUC':<8} | {'Lift':<6} | {'ROC':<6} | {'Flagged':<7} | {'TP':<4} | {'ExpTP':<6}")
    log("-" * 122)

    for t in range(7, 19):
        # Train strictly on M1..M(t-1)
        tr_df = df_valid[df_valid["month_idx"].between(1, t - 1)].copy()
        ev_df = df_valid[df_valid["month_idx"] == t].copy()

        tr_start_ym = ym_unique[0]
        tr_end_ym = ym_unique[t - 2]
        ev_ym = ym_unique[t - 1]
        ev_ym_str = f"{ev_ym[0]:04d}-{ev_ym[1]:02d}"

        X_tr = tr_df[feature_cols].fillna(0.0)
        y_tr = tr_df[target_col].values
        X_ev = ev_df[feature_cols].fillna(0.0)
        y_ev = ev_df[target_col].values

        n_neg = (y_tr == 0).sum()
        n_pos = (y_tr == 1).sum()
        spw = float(n_neg / n_pos)

        # Exact frozen XGBoost parameters
        xgb = XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            scale_pos_weight=spw,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1
        )
        xgb.fit(X_tr, y_tr)
        probs = xgb.predict_proba(X_ev)[:, 1]

        # Top 25% rule
        n_ev = len(ev_df)
        k_flagged = max(1, int(np.ceil(0.25 * n_ev)))
        top_k_indices = np.argsort(-probs, kind="stable")[:k_flagged]
        pred_top25 = np.zeros(n_ev, dtype=int)
        pred_top25[top_k_indices] = 1

        ev_pos_cnt = int(y_ev.sum())
        base_rate = float(ev_pos_cnt / n_ev)
        tp = int(((y_ev == 1) & (pred_top25 == 1)).sum())
        expected_tp = float((k_flagged / n_ev) * ev_pos_cnt)

        pr_auc = float(average_precision_score(y_ev, probs))
        roc_auc = float(roc_auc_score(y_ev, probs)) if (ev_pos_cnt > 0 and ev_pos_cnt < n_ev) else 0.5
        lift = float(pr_auc / base_rate) if base_rate > 0 else 0.0

        m_rec = {
            "month_idx": t,
            "month_label": f"M{t}",
            "year_month": ev_ym_str,
            "train_months": f"M1-M{t-1}",
            "train_rows": len(tr_df),
            "train_positives": int(n_pos),
            "eval_rows": n_ev,
            "eval_positives": ev_pos_cnt,
            "base_rate": base_rate,
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "k_flagged": k_flagged,
            "tp": tp,
            "expected_tp": expected_tp,
            "lift": lift,
            "is_clean_period": (t <= 12)
        }
        monthly_records.append(m_rec)

        # Keep predictions for pooling and baselines
        ev_df_copy = ev_df.copy()
        ev_df_copy["prob"] = probs
        ev_df_copy["pred_top25"] = pred_top25
        eval_predictions.append(ev_df_copy)

        log(
            f"M{t:<5} | {ev_ym_str:<8} | M1-M{t-1:<4} | {len(tr_df):<6} | {n_pos:<6} | {n_ev:<6} | {ev_pos_cnt:<6} | "
            f"{base_rate:<8.4f} | {pr_auc:<8.4f} | {lift:<6.2f} | {roc_auc:<6.4f} | {k_flagged:<7} | {tp:<4} | {expected_tp:<6.2f}"
        )

    df_eval_pooled = pd.concat(eval_predictions, ignore_index=True)

    # 3. Pooled statistics
    def compute_summary(df_sub, label):
        n_rows = len(df_sub)
        n_pos = int((df_sub[target_col] == 1).sum())
        br = float(n_pos / n_rows) if n_rows > 0 else 0.0
        n_flagged = int(df_sub["pred_top25"].sum())
        tp = int(((df_sub[target_col] == 1) & (df_sub["pred_top25"] == 1)).sum())
        exp_tp = float((n_flagged / n_rows) * n_pos) if n_rows > 0 else 0.0

        y_true = df_sub[target_col].values
        scores = df_sub["prob"].values

        pr_auc = float(average_precision_score(y_true, scores))
        roc_auc = float(roc_auc_score(y_true, scores))
        lift = float(pr_auc / br) if br > 0 else 0.0
        tp_rate = float(tp / n_flagged) if n_flagged > 0 else 0.0

        # Mean monthly metrics
        unique_m = sorted(df_sub["month_idx"].unique())
        m_prs = [average_precision_score(df_sub[df_sub["month_idx"] == m][target_col], df_sub[df_sub["month_idx"] == m]["prob"]) for m in unique_m]
        m_rocs = [roc_auc_score(df_sub[df_sub["month_idx"] == m][target_col], df_sub[df_sub["month_idx"] == m]["prob"]) for m in unique_m]

        return {
            "period": label,
            "months_count": len(unique_m),
            "rows": n_rows,
            "positives": n_pos,
            "base_rate": br,
            "flagged": n_flagged,
            "tp": tp,
            "expected_tp": exp_tp,
            "tp_rate_among_flagged": tp_rate,
            "pooled_pr_auc": pr_auc,
            "mean_monthly_pr_auc": float(np.mean(m_prs)),
            "std_monthly_pr_auc": float(np.std(m_prs, ddof=0)),
            "pooled_roc_auc": roc_auc,
            "mean_monthly_roc_auc": float(np.mean(m_rocs)),
            "std_monthly_roc_auc": float(np.std(m_rocs, ddof=0)),
            "pooled_lift": lift,
            "top25_tp_lift": float(tp / exp_tp) if exp_tp > 0 else 0.0
        }

    summary_all = compute_summary(df_eval_pooled, "Pooled M7-M18 (12 months)")
    summary_clean = compute_summary(df_eval_pooled[df_eval_pooled["month_idx"] <= 12], "Cleaner Sub-period M7-M12 (6 months)")
    summary_overlap = compute_summary(df_eval_pooled[df_eval_pooled["month_idx"] > 12], "Overlap Tuning Sub-period M13-M18 (6 months)")

    log("\n" + "=" * 80)
    log("POOLED BACKTEST RESULTS")
    log("=" * 80)
    for s in [summary_all, summary_clean, summary_overlap]:
        log(f"--- {s['period']} ---")
        log(f"  Rows: {s['rows']} | Positives: {s['positives']} | Base Rate: {s['base_rate']:.4f}")
        log(f"  Flagged (Top 25%): {s['flagged']} | Observed TP: {s['tp']} | Expected TP: {s['expected_tp']:.2f}")
        log(f"  TP Rate among Flagged: {s['tp_rate_among_flagged']:.4f} | TP Lift: {s['top25_tp_lift']:.2f}x")
        log(f"  Pooled PR-AUC: {s['pooled_pr_auc']:.4f} | Mean Monthly PR-AUC: {s['mean_monthly_pr_auc']:.4f} ± {s['std_monthly_pr_auc']:.4f}")
        log(f"  Pooled Lift (PR-AUC / BaseRate): {s['pooled_lift']:.4f}x")
        log(f"  Pooled ROC-AUC: {s['pooled_roc_auc']:.4f} | Mean Monthly ROC-AUC: {s['mean_monthly_roc_auc']:.4f} ± {s['std_monthly_roc_auc']:.4f}")

    # 4. Uncertainty Quantification
    # (a) Ward-cluster bootstrap (2,000 resamples, seed 42)
    log("\n" + "=" * 80)
    log("WARD-CLUSTER BOOTSTRAP (2,000 RESAMPLES, SEED 42)")
    log("=" * 80)

    unique_wards = df_eval_pooled["ward_id"].unique()
    n_wards = len(unique_wards)
    log(f"Total unique wards across evaluation set: {n_wards}")

    # Pre-index rows per ward
    ward_to_indices = {w: df_eval_pooled.index[df_eval_pooled["ward_id"] == w].values for w in unique_wards}

    rng_boot = np.random.default_rng(42)
    boot_lifts = []
    boot_tp_rates = []
    boot_pr_aucs = []
    boot_roc_aucs = []
    boot_tps = []
    boot_tp_lifts = []

    y_arr = df_eval_pooled[target_col].values
    prob_arr = df_eval_pooled["prob"].values
    flag_arr = df_eval_pooled["pred_top25"].values

    t0_boot = time.time()
    for _ in range(2000):
        selected_wards = rng_boot.choice(unique_wards, size=n_wards, replace=True)
        # gather row indices
        sampled_indices = np.concatenate([ward_to_indices[w] for w in selected_wards])

        sub_y = y_arr[sampled_indices]
        sub_prob = prob_arr[sampled_indices]
        sub_flag = flag_arr[sampled_indices]

        sub_pos = sub_y.sum()
        sub_total = len(sub_y)

        if sub_pos > 0 and sub_pos < sub_total:
            b_pr = average_precision_score(sub_y, sub_prob)
            b_roc = roc_auc_score(sub_y, sub_prob)
            b_br = sub_pos / sub_total
            b_lift = b_pr / b_br
            b_flagged = sub_flag.sum()
            b_tp = ((sub_y == 1) & (sub_flag == 1)).sum()
            b_tp_rate = b_tp / b_flagged if b_flagged > 0 else 0.0
            b_exp_tp = (b_flagged / sub_total) * sub_pos
            b_tp_lift = b_tp / b_exp_tp if b_exp_tp > 0 else 0.0

            boot_lifts.append(b_lift)
            boot_tp_rates.append(b_tp_rate)
            boot_pr_aucs.append(b_pr)
            boot_roc_aucs.append(b_roc)
            boot_tps.append(b_tp)
            boot_tp_lifts.append(b_tp_lift)

    t1_boot = time.time()
    log(f"Bootstrap finished in {t1_boot - t0_boot:.2f}s ({len(boot_lifts)} valid replicates)")

    lift_ci_low, lift_ci_high = np.percentile(boot_lifts, [2.5, 97.5])
    tp_rate_ci_low, tp_rate_ci_high = np.percentile(boot_tp_rates, [2.5, 97.5])
    pr_ci_low, pr_ci_high = np.percentile(boot_pr_aucs, [2.5, 97.5])
    roc_ci_low, roc_ci_high = np.percentile(boot_roc_aucs, [2.5, 97.5])
    tp_lift_ci_low, tp_lift_ci_high = np.percentile(boot_tp_lifts, [2.5, 97.5])

    bootstrap_results = {
        "resamples": 2000,
        "seed": 42,
        "pooled_lift": {
            "point": summary_all["pooled_lift"],
            "ci_95": [float(lift_ci_low), float(lift_ci_high)]
        },
        "pooled_tp_rate": {
            "point": summary_all["tp_rate_among_flagged"],
            "ci_95": [float(tp_rate_ci_low), float(tp_rate_ci_high)]
        },
        "pooled_tp_lift": {
            "point": summary_all["top25_tp_lift"],
            "ci_95": [float(tp_lift_ci_low), float(tp_lift_ci_high)]
        },
        "pooled_pr_auc": {
            "point": summary_all["pooled_pr_auc"],
            "ci_95": [float(pr_ci_low), float(pr_ci_high)]
        },
        "pooled_roc_auc": {
            "point": summary_all["pooled_roc_auc"],
            "ci_95": [float(roc_ci_low), float(roc_ci_high)]
        }
    }

    log(f"Pooled Lift (PR-AUC / BaseRate) : {summary_all['pooled_lift']:.4f} [95% CI: {lift_ci_low:.4f}, {lift_ci_high:.4f}]")
    log(f"Pooled TP Rate among Flagged   : {summary_all['tp_rate_among_flagged']:.4f} [95% CI: {tp_rate_ci_low:.4f}, {tp_rate_ci_high:.4f}]")
    log(f"Pooled Top 25% TP Lift         : {summary_all['top25_tp_lift']:.4f} [95% CI: {tp_lift_ci_low:.4f}, {tp_lift_ci_high:.4f}]")
    log(f"Pooled PR-AUC                  : {summary_all['pooled_pr_auc']:.4f} [95% CI: {pr_ci_low:.4f}, {pr_ci_high:.4f}]")
    log(f"Pooled ROC-AUC                 : {summary_all['pooled_roc_auc']:.4f} [95% CI: {roc_ci_low:.4f}, {roc_ci_high:.4f}]")

    # (b) Within-month permutation test (5,000 permutations, seed 42)
    log("\n" + "=" * 80)
    log("WITHIN-MONTH PERMUTATION TEST (5,000 PERMUTATIONS, SEED 42)")
    log("=" * 80)

    month_indices = df_eval_pooled["month_idx"].values
    unique_eval_months = sorted(np.unique(month_indices))
    assert unique_eval_months == list(range(7, 19)), f"Unexpected months: {unique_eval_months}"

    # Month index slices
    month_slices = {m: np.where(month_indices == m)[0] for m in unique_eval_months}

    # Precompute sorted order for each month to allow high-precision, rapid AP computation
    month_orders = {}
    month_pos_counts = {}
    for m in unique_eval_months:
        ix = month_slices[m]
        p_sub = prob_arr[ix]
        ord_m = np.argsort(-p_sub, kind="mergesort")
        month_orders[m] = ix[ord_m]
        month_pos_counts[m] = int(y_arr[ix].sum())

    obs_pooled_tp = summary_all["tp"]
    obs_mean_pr = summary_all["mean_monthly_pr_auc"]
    obs_pooled_pr = summary_all["pooled_pr_auc"]

    n_perms = 5000
    rng_perm = np.random.default_rng(42)

    perm_tp_ge = 0
    perm_mean_pr_ge = 0
    perm_pooled_pr_ge = 0

    t0_perm = time.time()
    for i in range(n_perms):
        perm_y = np.empty_like(y_arr)
        for m in unique_eval_months:
            ix = month_slices[m]
            perm_y[ix] = rng_perm.permutation(y_arr[ix])

        if i == 0:
            # Assertions matching stat_significance_test.py
            for m in unique_eval_months:
                ix = month_slices[m]
                assert perm_y[ix].sum() == y_arr[ix].sum(), f"Month M{m} positive count mismatch on first perm!"
            assert len(perm_y) == len(y_arr), "Length mismatch"

        # 1. Permuted pooled TP
        p_tp = int(((perm_y == 1) & (flag_arr == 1)).sum())
        if p_tp >= obs_pooled_tp:
            perm_tp_ge += 1

        # 2. Permuted mean monthly PR-AUC
        m_aps = []
        for m in unique_eval_months:
            sorted_idx = month_orders[m]
            y_sorted = perm_y[sorted_idx]
            pos_c = month_pos_counts[m]
            if pos_c == 0:
                m_aps.append(0.0)
            else:
                cum_pos = np.cumsum(y_sorted)
                ranks = np.arange(1, len(y_sorted) + 1)
                precisions = cum_pos / ranks
                ap = np.sum(precisions[y_sorted == 1]) / pos_c
                m_aps.append(ap)
        p_mean_pr = float(np.mean(m_aps))
        if p_mean_pr >= obs_mean_pr:
            perm_mean_pr_ge += 1

        # 3. Permuted pooled PR-AUC
        p_pooled_pr = average_precision_score(perm_y, prob_arr)
        if p_pooled_pr >= obs_pooled_pr:
            perm_pooled_pr_ge += 1

    t1_perm = time.time()
    log(f"Permutation test finished in {t1_perm - t0_perm:.2f}s")

    pval_tp = (perm_tp_ge + 1) / (n_perms + 1)
    pval_mean_pr = (perm_mean_pr_ge + 1) / (n_perms + 1)
    pval_pooled_pr = (perm_pooled_pr_ge + 1) / (n_perms + 1)

    log(f"Permutations with Pooled TP >= {obs_pooled_tp}: {perm_tp_ge} / {n_perms} (p = {pval_tp:.5f})")
    log(f"Permutations with Mean Monthly PR-AUC >= {obs_mean_pr:.4f}: {perm_mean_pr_ge} / {n_perms} (p = {pval_mean_pr:.5f})")
    log(f"Permutations with Pooled PR-AUC >= {obs_pooled_pr:.4f}: {perm_pooled_pr_ge} / {n_perms} (p = {pval_pooled_pr:.5f})")

    # Evaluate pre-registered rule
    # Rule: "evidence of skill" only if permutation p < 0.05 AND lower bound of pooled-lift bootstrap CI > 1.0. Otherwise "not distinguishable from chance".
    # Check both p-values (mean monthly PR-AUC and pooled TP)
    skill_proven_mean_pr = (pval_mean_pr < 0.05) and (lift_ci_low > 1.0)
    skill_proven_tp = (pval_tp < 0.05) and (lift_ci_low > 1.0)
    skill_verdict = (
        "evidence of skill"
        if (skill_proven_mean_pr or skill_proven_tp)
        else "not distinguishable from chance"
    )

    log("\n" + "=" * 80)
    log("PRE-REGISTERED READING RULE EVALUATION")
    log("=" * 80)
    log(f"Criterion 1: Permutation p < 0.05")
    log(f"  p(Mean Monthly PR-AUC) = {pval_mean_pr:.5f} -> {pval_mean_pr < 0.05}")
    log(f"  p(Pooled TP)           = {pval_tp:.5f} -> {pval_tp < 0.05}")
    log(f"  p(Pooled PR-AUC)       = {pval_pooled_pr:.5f} -> {pval_pooled_pr < 0.05}")
    log(f"Criterion 2: Lower bound of pooled-lift bootstrap CI > 1.0")
    log(f"  Lift 95% CI lower bound = {lift_ci_low:.4f} -> {lift_ci_low > 1.0}")
    log(f"FINAL PRE-REGISTERED VERDICT: \"{skill_verdict}\"")

    # Save output files
    results_payload = {
        "pre_registered_rule": pre_registered_rule,
        "rule_verdict": skill_verdict,
        "verdict_details": {
            "p_mean_monthly_pr_auc": pval_mean_pr,
            "p_pooled_tp": pval_tp,
            "p_pooled_pr_auc": pval_pooled_pr,
            "pooled_lift_point": summary_all["pooled_lift"],
            "pooled_lift_bootstrap_ci_95": [float(lift_ci_low), float(lift_ci_high)],
            "passed_p_check": bool(pval_mean_pr < 0.05 or pval_tp < 0.05),
            "passed_ci_check": bool(lift_ci_low > 1.0)
        },
        "monthly_evaluations": monthly_records,
        "pooled_summary": {
            "all_12_months_M7_M18": summary_all,
            "cleaner_period_M7_M12": summary_clean,
            "overlap_period_M13_M18": summary_overlap
        },
        "bootstrap_results": bootstrap_results,
        "permutation_results": {
            "permutations": n_perms,
            "seed": 42,
            "obs_pooled_tp": obs_pooled_tp,
            "perm_tp_ge": perm_tp_ge,
            "pval_tp": pval_tp,
            "obs_mean_monthly_pr_auc": obs_mean_pr,
            "perm_mean_pr_ge": perm_mean_pr_ge,
            "pval_mean_monthly_pr_auc": pval_mean_pr,
            "obs_pooled_pr_auc": obs_pooled_pr,
            "perm_pooled_pr_ge": perm_pooled_pr_ge,
            "pval_pooled_pr_auc": pval_pooled_pr
        }
    }

    results_json_path = SCRIPT_DIR / "rolling_origin_results.json"
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    log(f"\nSaved: {results_json_path} (SHA-256: {file_sha256(results_json_path)})")

    monthly_csv_path = SCRIPT_DIR / "rolling_origin_monthly.csv"
    pd.DataFrame(monthly_records).to_csv(monthly_csv_path, index=False)
    log(f"Saved: {monthly_csv_path} (SHA-256: {file_sha256(monthly_csv_path)})")

    preds_csv_path = SCRIPT_DIR / "rolling_origin_predictions.csv"
    save_cols = [
        "ward_id", "year", "month", "month_idx", target_col, "prob", "pred_top25",
        "garbage_complaints", "garbage_complaints_prev_month", "garbage_complaints_3mo_avg",
        "total_complaints", "resolution_rate", "monthly_rainfall_mm", "monthly_avg_temp_c",
        "population_density"
    ]
    df_eval_pooled[save_cols].to_csv(preds_csv_path, index=False)
    log(f"Saved: {preds_csv_path} (SHA-256: {file_sha256(preds_csv_path)})")

    log("=" * 80)
    log("PART B COMPLETED SUCCESSFULLY")
    log("=" * 80)

if __name__ == "__main__":
    run_part_b()

