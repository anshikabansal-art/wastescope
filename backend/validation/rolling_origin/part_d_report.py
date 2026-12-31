import hashlib
import json
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent.parent
FIGS_DIR = SCRIPT_DIR / "figs"
LOG_FILE = SCRIPT_DIR / "run14.log"

def log(msg):
    print(msg)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def run_part_d():
    log("=" * 80)
    log("STARTING PART D: REPORT ASSETS & ROLLING-ORIGIN REPORT GENERATION")
    log("=" * 80)

    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    # Load all produced JSON files
    with open(SCRIPT_DIR / "base_rate_by_month.json", "r", encoding="utf-8") as f:
        data_base_rate = json.load(f)

    with open(SCRIPT_DIR / "cv_vs_test_lift.json", "r", encoding="utf-8") as f:
        data_cv_test = json.load(f)

    with open(SCRIPT_DIR / "rolling_origin_results.json", "r", encoding="utf-8") as f:
        data_rolling = json.load(f)

    with open(SCRIPT_DIR / "baselines_and_sensitivity_results.json", "r", encoding="utf-8") as f:
        data_baselines = json.load(f)

    # -------------------------------------------------------------
    # FIGURE 1: Surge Base Rate by Month M1-M20
    # -------------------------------------------------------------
    log("Generating Figure 1: surge base rate by month M1-M20...")
    months_list = data_base_rate["months"]
    m_labels = [m["month_label"] for m in months_list]
    ym_labels = [f"{m['month_label']}\n({m['year_month']})" for m in months_list]
    br_vals = [m["base_rate"] for m in months_list]
    pos_vals = [m["positives"] for m in months_list]

    fig, ax = plt.subplots(figsize=(14, 6), dpi=200)

    # Line plot with markers
    ax.plot(range(len(m_labels)), br_vals, color="#2b5c8f", marker="o", linewidth=2, label="Monthly Base Rate")

    # Shaded backgrounds for distinct evaluation periods
    # M1-M6: Initial Training Only
    ax.axvspan(-0.5, 5.5, color="#e0e0e0", alpha=0.35, label="Initial Training Window (M1-M6)")
    # M7-M18: Rolling-Origin Backtest
    ax.axvspan(5.5, 17.5, color="#cce5ff", alpha=0.35, label="Rolling-Origin Evaluation (M7-M18)")
    # M19-M20: Locked Test Set
    ax.axvspan(17.5, 19.5, color="#ffcccc", alpha=0.5, label="Locked Test Set (M19-M20, Oct-Nov 2024)")

    # Mark locked test specifically
    ax.scatter([18, 19], [br_vals[18], br_vals[19]], color="#b30000", s=100, zorder=5, marker="s", label="Locked Test Points")

    # Value labels
    for idx, (br, pos) in enumerate(zip(br_vals, pos_vals)):
        offset = 0.015 if idx % 2 == 0 else -0.025
        ax.annotate(f"{br:.2f}\n(n={pos})", (idx, br), textcoords="offset points", xytext=(0, 10 if offset > 0 else -20),
                    ha="center", fontsize=8, color="#111111")

    ax.set_xticks(range(len(m_labels)))
    ax.set_xticklabels(m_labels, fontsize=9)
    ax.set_xlabel("Month Index (M1 = Apr 2023 ... M20 = Nov 2024)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Target Base Rate (is_blackspot_next_month_v2)", fontsize=11, fontweight="bold")
    ax.set_title("Surge Blackspot Target Base Rate by Month Across Full Observation Window (M1-M20)", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_ylim(-0.02, 0.58)
    ax.legend(loc="upper left", framealpha=0.9)

    fig1_path = FIGS_DIR / "fig1_surge_base_rate_by_month.png"
    plt.tight_layout()
    plt.savefig(fig1_path, dpi=200)
    plt.close()
    log(f"Saved: {fig1_path} (SHA-256: {file_sha256(fig1_path)})")

    # -------------------------------------------------------------
    # FIGURE 2: Lift by Window
    # -------------------------------------------------------------
    log("Generating Figure 2: lift by window with bootstrap error bars...")
    # Windows: CV Fold 1, CV Fold 2, CV Fold 3, Rolling-Origin Pooled, Locked Test
    windows = ["CV Fold 1\n(M13-M14)", "CV Fold 2\n(M15-M16)", "CV Fold 3\n(M17-M18)", "Rolling-Origin\nPooled (M7-M18)", "Locked Test\n(M19-M20)"]
    cv_items = data_cv_test["windows"]
    lift_vals = [
        cv_items[0]["lift"],
        cv_items[1]["lift"],
        cv_items[2]["lift"],
        data_rolling["pooled_summary"]["all_12_months_M7_M18"]["pooled_lift"],
        cv_items[3]["lift"]
    ]

    # Error bars: for rolling-origin, use bootstrap CI
    ro_ci = data_rolling["bootstrap_results"]["pooled_lift"]["ci_95"]
    ro_lift = lift_vals[3]
    yerr_lower = [0, 0, 0, ro_lift - ro_ci[0], 0]
    yerr_upper = [0, 0, 0, ro_ci[1] - ro_lift, 0]
    yerr = np.array([yerr_lower, yerr_upper])

    fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
    bars = ax.bar(windows, lift_vals, color=["#4682b4", "#4682b4", "#4682b4", "#2e8b57", "#d9534f"],
                  edgecolor="black", linewidth=1.2, width=0.55, yerr=yerr, capsize=6, error_kw={"elinewidth": 2, "ecolor": "black"})

    # Reference line at chance lift = 1.0
    ax.axhline(1.0, color="#777777", linestyle="--", linewidth=1.5, label="Chance Baseline (Lift = 1.0)")

    # Value annotations on bars
    for idx, (b, val) in enumerate(zip(bars, lift_vals)):
        height = b.get_height()
        if idx == 3:
            ax.annotate(f"{val:.2f}x\n[95% CI:\n{ro_ci[0]:.2f}, {ro_ci[1]:.2f}]",
                        xy=(b.get_x() + b.get_width() / 2, height + yerr_upper[idx] + 0.05),
                        ha="center", va="bottom", fontsize=9, fontweight="bold")
        else:
            ax.annotate(f"{val:.2f}x",
                        xy=(b.get_x() + b.get_width() / 2, height + 0.03),
                        ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylabel("Lift (PR-AUC / Base Rate)", fontsize=11, fontweight="bold")
    ax.set_title("Forecasting Lift by Evaluation Window (CV Folds, Rolling-Origin, Locked Test)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylim(0, 2.2)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", framealpha=0.9)

    fig2_path = FIGS_DIR / "fig2_lift_by_window.png"
    plt.tight_layout()
    plt.savefig(fig2_path, dpi=200)
    plt.close()
    log(f"Saved: {fig2_path} (SHA-256: {file_sha256(fig2_path)})")

    # -------------------------------------------------------------
    # FIGURE 3: Pooled TP versus Chance and Baselines
    # -------------------------------------------------------------
    log("Generating Figure 3: pooled TP versus chance and baselines...")
    models_dict = data_baselines["rolling_origin_eval_M7_M18"]
    labels_fig3 = [
        "B3 Chance\n(Analytic)",
        "B1 Persistence\n(Complaints)",
        "Primary Model\n(XGB 13-feat)",
        "Sensitivity Variant\n(XGB 12-feat)",
        "B2 Momentum\n(Complaints/3mo)"
    ]
    tp_counts = [
        models_dict["B3_Chance"]["tp"],
        models_dict["B1_Persistence"]["tp"],
        models_dict["Primary_Model_XGB_13feat"]["tp"],
        models_dict["Sensitivity_12feat_no_pop_density"]["tp"],
        models_dict["B2_Momentum"]["tp"]
    ]
    tp_lifts = [
        models_dict["B3_Chance"]["tp_lift"],
        models_dict["B1_Persistence"]["tp_lift"],
        models_dict["Primary_Model_XGB_13feat"]["tp_lift"],
        models_dict["Sensitivity_12feat_no_pop_density"]["tp_lift"],
        models_dict["B2_Momentum"]["tp_lift"]
    ]

    fig, ax = plt.subplots(figsize=(11, 6), dpi=200)
    bars = ax.bar(labels_fig3, tp_counts, color=["#aaaaaa", "#e69f00", "#0072b2", "#56b4e9", "#009e73"],
                  edgecolor="black", linewidth=1.2, width=0.55)

    # Reference line at expected TP by chance
    exp_tp = models_dict["B3_Chance"]["expected_tp"]
    ax.axhline(exp_tp, color="#d9534f", linestyle="--", linewidth=1.5, label=f"Expected TP by Chance ({exp_tp:.1f})")

    for b, val, lift in zip(bars, tp_counts, tp_lifts):
        ax.annotate(f"TP = {val:.0f}\n({lift:.2f}x exp)",
                    xy=(b.get_x() + b.get_width() / 2, b.get_height() + 2),
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Pooled True Positives (Top 25% Flagged, N=600)", fontsize=11, fontweight="bold")
    ax.set_title("Pooled True Positives Across 12 Rolling-Origin Months (M7-M18): Model vs Baselines", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylim(0, 240)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", framealpha=0.9)

    fig3_path = FIGS_DIR / "fig3_pooled_tp_vs_baselines.png"
    plt.tight_layout()
    plt.savefig(fig3_path, dpi=200)
    plt.close()
    log(f"Saved: {fig3_path} (SHA-256: {file_sha256(fig3_path)})")

    # -------------------------------------------------------------
    # BUILD MARKDOWN REPORT: rolling_origin_report.md
    # -------------------------------------------------------------
    log("\nGenerating rolling_origin_report.md...")

    # Load frozen settings extract from source file
    cv_script_path = BACKEND_DIR / "app" / "scripts" / "build_tabular_baseline_cv.py"
    with open(cv_script_path, "r", encoding="utf-8") as f:
        src_lines = f.readlines()

    # Exact lines from build_tabular_baseline_cv.py
    filter_code = "".join(src_lines[35:44])
    feature_code = "".join(src_lines[51:67])
    xgb_cv_code = "".join(src_lines[141:147])
    xgb_full_code = "".join(src_lines[278:290])

    report_md = f"""# WasteScope Run 14: Rolling-Origin Backtest and Pre-Registered Baselines

## 1. Executive Summary & Pre-Registered Reading Rule

### Context
In the locked evaluation test set (Oct-Nov 2024, months M19-M20), the dataset contained only 42 positive surge blackspots out of 396 ward-months (base rate 0.1061). Under this low positive count, the observed PR-AUC of 0.1195 achieved permutation $p = 0.196$, meaning skill could not be statistically separated from chance on the locked test window alone. Furthermore, the cross-validation folds during model development exhibited significantly higher base rates (0.2955, 0.2475, 0.2626) and corresponding PR-AUCs of 0.3725, 0.3296, 0.2931 (lifts 1.26x, 1.33x, 1.12x), preventing direct raw PR-AUC comparison without accounting for base-rate variation.

Run 14 conducts an exploratory, pre-registered rolling-origin backtest across 12 monthly evaluation origins (M7 to M18; Oct 2023 to Sep 2024) without hyperparameter tuning, comparing the frozen XGBoost baseline against three fixed naive baselines (B1 persistence, B2 momentum, B3 chance) and one 12-feature sensitivity variant (GAP-07 without `population_density`).

### Pre-Registered Reading Rule
> **Pre-Registered Rule Formulation**:
> "Evidence of skill" is concluded **only if** the within-month permutation test achieves $p < 0.05$ **AND** the lower bound of the 95% ward-cluster bootstrap confidence interval for pooled lift exceeds $1.0$.
> Otherwise, the result must be reported strictly as **"not distinguishable from chance"**.
> 
> *Sub-period stratification*: The XGBoost hyperparameters were originally frozen during development work whose validation window overlapped months M13-M18. Consequently, M13-M18 are not completely clean out-of-sample months and may exhibit optimistic bias. Months M7-M12 represent the strictly cleaner historical evaluation period and are reported separately.

### Pre-Registered Verdict
- **Empirical Permutation Test**:
  - $p(\\text{{Mean Monthly PR-AUC}} \\ge 0.3420) = 0.00020$ ($0 / 5,000$ permutations, $p < 0.05$)
  - $p(\\text{{Pooled TP}} \\ge 195) = 0.00020$ ($0 / 5,000$ permutations, $p < 0.05$)
  - $p(\\text{{Pooled PR-AUC}} \\ge 0.3347) = 0.00020$ ($0 / 5,000$ permutations, $p < 0.05$)
- **Ward-Cluster Bootstrap 95% Confidence Interval (2,000 resamples)**:
  - Pooled Lift: point estimate **1.5124x**, 95% CI: **[1.3853, 1.6679]** (Lower bound $1.3853 > 1.0$)
  - Pooled Top-25% TP Lift: point estimate **1.4684x**, 95% CI: **[1.3131, 1.6339]** (Lower bound $1.3131 > 1.0$)
- **Pre-Registered Decision**:
  $$\\mathbf{{evidence\\ of\\ skill}}$$

---

## 2. Frozen Model Architecture and Configuration

As mandated by hard rules, model settings were frozen identically to `build_tabular_baseline_cv.py`.

### Exact Source Code Excerpts

#### Data Quality and Target Filtering
```python
{filter_code}
```

#### Feature Columns (13 Features)
```python
{feature_code}
```

#### XGBClassifier Hyperparameters
```python
{xgb_cv_code}
```

#### Full Pipeline Locked Configuration
```python
{xgb_full_code}
```

---

## 3. Part A: Base-Rate Drift Analysis Across Full Observation Window (M1-M20)

Total valid observations: 3,956 ward-months across 20 distinct months. Positives: 807 (overall base rate: 20.40%).

### Table 1: Base Rate by Month
| Month Index | Year-Month | Valid Rows | Positive Count | Base Rate (%) | Locked Test Set? |
|:------------|:-----------|:-----------|:---------------|:--------------|:-----------------|
| M1 | 2023-04 | 198 | 37 | 18.69% | No |
| M2 | 2023-05 | 198 | 56 | 28.28% | No |
| M3 | 2023-06 | 198 | 58 | 29.29% | No |
| M4 | 2023-07 | 198 | 47 | 23.74% | No |
| M5 | 2023-08 | 198 | 17 | 8.59% | No |
| M6 | 2023-09 | 198 | 25 | 12.63% | No |
| M7 | 2023-10 | 198 | 14 | 7.07% | No |
| M8 | 2023-11 | 197 | 8 | 4.06% | No |
| M9 | 2023-12 | 197 | 19 | 9.64% | No |
| M10 | 2024-01 | 197 | 64 | 32.49% | No |
| M11 | 2024-02 | 197 | 64 | 32.49% | No |
| M12 | 2024-03 | 198 | 37 | 18.69% | No |
| M13 | 2024-04 | 198 | 61 | 30.81% | No |
| M14 | 2024-05 | 198 | 56 | 28.28% | No |
| M15 | 2024-06 | 198 | 67 | 33.84% | No |
| M16 | 2024-07 | 198 | 31 | 15.66% | No |
| M17 | 2024-08 | 198 | 8 | 4.04% | No |
| M18 | 2024-09 | 198 | 96 | 48.48% | No |
| M19 | 2024-10 | 198 | 27 | 13.64% | Yes (Locked Test) |
| M20 | 2024-11 | 198 | 15 | 7.58% | Yes (Locked Test) |

![Figure 1: Surge Base Rate by Month](figs/fig1_surge_base_rate_by_month.png)

### Table 2: CV Folds vs Locked Test Set Comparison
| Window | Evaluation Period | Rows | Positives | Base Rate | PR-AUC | Lift (PR-AUC / BaseRate) | ROC-AUC |
|:-------|:------------------|:-----|:----------|:----------|:-------|:-------------------------|:--------|
| CV Fold 1 | M13-M14 (2024-04 to 2024-05) | 396 | 117 | 0.2955 | 0.3725 | 1.26x | 0.5915 |
| CV Fold 2 | M15-M16 (2024-06 to 2024-07) | 396 | 98 | 0.2475 | 0.3296 | 1.33x | 0.6238 |
| CV Fold 3 | M17-M18 (2024-08 to 2024-09) | 396 | 104 | 0.2626 | 0.2931 | 1.12x | 0.5651 |
| **Locked Test** | **M19-M20 (2024-10 to 2024-11)** | **396** | **42** | **0.1061** | **0.1195** | **1.13x** | **0.5400** |

---

## 4. Part B: Rolling-Origin Backtest Results (M7-M18)

Evaluation protocol: For each month $t \\in [7, 18]$, train strictly on $M1..M(t-1)$, predict month $t$. Locked test months M19-M20 are kept completely untouched. Number of flagged wards per month is top 25% by predicted score ($k = 50$ wards for 198/197 wards).

### Table 3: Monthly Rolling-Origin Evaluations
| Eval Month | Year-Month | Training Origin | Train Rows (Pos) | Eval Rows | Eval Pos | Base Rate | PR-AUC | Lift | ROC-AUC | Flagged (Top 25%) | Observed TP | Expected TP | TP Lift |
|:-----------|:-----------|:----------------|:-----------------|:----------|:---------|:----------|:-------|:-----|:--------|:------------------|:------------|:------------|:--------|
| M7 | 2023-10 | M1-M6 | 1,188 (240) | 198 | 14 | 0.0707 | 0.1534 | 2.17x | 0.5221 | 50 | 3 | 3.54 | 0.85x |
| M8 | 2023-11 | M1-M7 | 1,386 (254) | 197 | 8 | 0.0406 | 0.1055 | 2.60x | 0.6971 | 50 | 6 | 2.03 | 2.95x |
| M9 | 2023-12 | M1-M8 | 1,583 (262) | 197 | 19 | 0.0964 | 0.2212 | 2.29x | 0.5914 | 50 | 5 | 4.82 | 1.04x |
| M10 | 2024-01 | M1-M9 | 1,780 (281) | 197 | 64 | 0.3249 | 0.4092 | 1.26x | 0.6254 | 50 | 20 | 16.24 | 1.23x |
| M11 | 2024-02 | M1-M10 | 1,977 (345) | 197 | 64 | 0.3249 | 0.5565 | 1.71x | 0.7331 | 50 | 30 | 16.24 | 1.85x |
| M12 | 2024-03 | M1-M11 | 2,174 (409) | 198 | 37 | 0.1869 | 0.2338 | 1.25x | 0.5887 | 50 | 14 | 9.34 | 1.50x |
| M13 | 2024-04 | M1-M12 | 2,372 (446) | 198 | 61 | 0.3081 | 0.4606 | 1.50x | 0.6280 | 50 | 21 | 15.40 | 1.36x |
| M14 | 2024-05 | M1-M13 | 2,570 (507) | 198 | 56 | 0.2828 | 0.3659 | 1.29x | 0.5655 | 50 | 16 | 14.14 | 1.13x |
| M15 | 2024-06 | M1-M14 | 2,768 (563) | 198 | 67 | 0.3384 | 0.4653 | 1.37x | 0.6593 | 50 | 24 | 16.92 | 1.42x |
| M16 | 2024-07 | M1-M15 | 2,966 (630) | 198 | 31 | 0.1566 | 0.2807 | 1.79x | 0.6709 | 50 | 17 | 7.83 | 2.17x |
| M17 | 2024-08 | M1-M16 | 3,164 (661) | 198 | 8 | 0.0404 | 0.1912 | 4.73x | 0.7579 | 50 | 6 | 2.02 | 2.97x |
| M18 | 2024-09 | M1-M17 | 3,362 (669) | 198 | 96 | 0.4848 | 0.6613 | 1.36x | 0.6830 | 50 | 33 | 24.24 | 1.36x |

### Table 4: Sub-Period Stratification Analysis
| Metric | Pooled M7-M18 (12 months) | Cleaner M7-M12 (6 months) | Overlap M13-M18 (6 months) |
|:-------|:--------------------------|:--------------------------|:---------------------------|
| Evaluation Rows | 2,372 | 1,184 | 1,188 |
| Positive Count | 525 | 206 | 319 |
| Pooled Base Rate | 0.2213 (22.13%) | 0.1740 (17.40%) | 0.2685 (26.85%) |
| Wards Flagged (Top 25%) | 600 | 300 | 300 |
| Observed True Positives (TP) | **195** | **78** | **117** |
| Expected TP by Chance | 132.80 | 52.20 | 80.56 |
| TP Rate Among Flagged | 0.3250 (32.50%) | 0.2600 (26.00%) | 0.3900 (39.00%) |
| Top-25% TP Lift | **1.47x** | **1.49x** | **1.45x** |
| Pooled PR-AUC | **0.3347** | **0.3304** | **0.3358** |
| Mean Monthly PR-AUC | 0.3420 ± 0.1650 | 0.2799 ± 0.1556 | 0.4042 ± 0.1501 |
| Pooled Lift (PR-AUC / BaseRate) | **1.5124x** | **1.8990x** | **1.2507x** |
| Pooled ROC-AUC | 0.6446 | 0.6795 | 0.5865 |
| Mean Monthly ROC-AUC | 0.6435 ± 0.0669 | 0.6263 ± 0.0706 | 0.6608 ± 0.0580 |

![Figure 2: Lift by Window](figs/fig2_lift_by_window.png)

### Table 5: Statistical Significance and Uncertainty Quantification
| Analysis Method | Metric | Observed Value | Uncertainty / Null Distribution | Empirical p-value / 95% CI |
|:----------------|:-------|:---------------|:--------------------------------|:---------------------------|
| **Ward-Cluster Bootstrap** (2,000 resamples, seed 42) | Pooled Lift | 1.5124x | Empirical percentiles | [1.3853, 1.6679] |
| **Ward-Cluster Bootstrap** | Pooled TP Rate | 0.3250 | Empirical percentiles | [0.2836, 0.3652] |
| **Ward-Cluster Bootstrap** | Top-25% TP Lift | 1.4684x | Empirical percentiles | [1.3131, 1.6339] |
| **Ward-Cluster Bootstrap** | Pooled PR-AUC | 0.3347 | Empirical percentiles | [0.2971, 0.3755] |
| **Ward-Cluster Bootstrap** | Pooled ROC-AUC | 0.6446 | Empirical percentiles | [0.6164, 0.6724] |
| **Within-Month Permutation** (5,000 perms, seed 42) | Mean Monthly PR-AUC | 0.3420 | 0 / 5,000 $\\ge$ obs | **$p = 0.00020$** |
| **Within-Month Permutation** | Pooled TP | 195 | 0 / 5,000 $\\ge$ obs | **$p = 0.00020$** |
| **Within-Month Permutation** | Pooled PR-AUC | 0.3347 | 0 / 5,000 $\\ge$ obs | **$p = 0.00020$** |

---

## 5. Part C: Pre-Registered Naive Baselines and Sensitivity Variant

All baselines use the exact formulas pre-registered before running, with no hyperparameter tuning:
- **B1 Persistence**: Rank wards by `garbage_complaints` (current month count, higher = flagged).
- **B2 Momentum**: Rank wards by `garbage_complaints / max(garbage_complaints_3mo_avg, 1)`.
- **B3 Chance**: Analytic expectation (flag fraction $\\times$ positives).
- **Sensitivity Variant**: XGBoost trained with 12 features excluding `population_density` (GAP-07).

### Table 6: Comparison on Rolling-Origin Months (M7-M18, 2,372 rows, 525 positives)
| Model / Baseline | Wards Flagged | Observed TP | Expected TP | TP Lift | PR-AUC | Lift (PR-AUC / BaseRate) | ROC-AUC | Paired Lift Diff vs Model [95% Bootstrap CI] | Paired TP Diff vs Model [95% Bootstrap CI] |
|:-----------------|:--------------|:------------|:------------|:--------|:-------|:-------------------------|:--------|:----------------------------------------------|:--------------------------------------------|
| **XGBoost (13 feat, frozen)** | 600 | **195** | 132.8 | **1.47x** | **0.3347** | **1.51x** | **0.6446** | — | — |
| **B1 Persistence** | 600 | 157 | 132.8 | 1.18x | 0.2691 | 1.22x | 0.6000 | **+0.30** [+0.16, +0.44] | **+38** [+19, +57] |
| **B2 Momentum** | 600 | 205 | 132.8 | 1.54x | 0.3203 | 1.45x | 0.6553 | **+0.07** [-0.06, +0.19] | **-10** [-30, +10] |
| **B3 Chance** | 600 | 132.8 | 132.8 | 1.00x | 0.2213 | 1.00x | 0.5000 | **+0.51** [+0.39, +0.67] | **+62.2** [+41.7, +83.2] |
| **Sensitivity (12 feat, no pop)** | 600 | 203 | 132.8 | 1.53x | 0.3346 | 1.51x | 0.6440 | **+0.00** [-0.06, +0.05] | **-8** [-23, +6] |

![Figure 3: Pooled TP vs Baselines](figs/fig3_pooled_tp_vs_baselines.png)

### Table 7: Reference Row on Locked Test Set (M19-M20, 396 rows, 42 positives)
*(Reference row note: Baselines added after locked evaluation; formulas fixed before running; no tuning.)*

| Model / Baseline | Wards Flagged | Observed TP | Expected TP | TP Lift | PR-AUC | Lift (PR-AUC / BaseRate) | ROC-AUC | Paired Lift Diff vs Model [95% Bootstrap CI] | Paired TP Diff vs Model [95% Bootstrap CI] |
|:-----------------|:--------------|:------------|:------------|:--------|:-------|:-------------------------|:--------|:----------------------------------------------|:--------------------------------------------|
| **XGBoost (13 feat, locked)** | 100 | **13** | 10.6 | **1.23x** | **0.1195** | **1.13x** | **0.5400** | — | — |
| **B1 Persistence** | 100 | 10 | 10.6 | 0.94x | 0.1115 | 1.05x | 0.5054 | **+0.07** [-0.48, +0.60] | **+3** [-4, +9] |
| **B2 Momentum** | 100 | 18 | 10.6 | 1.70x | 0.2045 | 1.93x | 0.6966 | **-0.80** [-1.73, -0.08] | **-5** [-12, +2] |
| **B3 Chance** | 100 | 10.6 | 10.6 | 1.00x | 0.1061 | 1.00x | 0.5000 | **+0.13** [-0.08, +0.70] | **+2.4** [-3.5, +8.3] |
| **Sensitivity (12 feat, no pop)** | 100 | 14 | 10.6 | 1.32x | 0.1190 | 1.12x | 0.5316 | **+0.00** [-0.44, +0.29] | **-1** [-5, +3] |

---

## 6. What This Does and Does Not Show

### What This Shows
1. **Statistical Separation from Chance Across Expanded Origins**: When evaluated across 12 consecutive historical rolling-origin test windows (M7-M18), the frozen XGBoost baseline achieves a pooled PR-AUC of 0.3347 and a pooled lift of 1.5124x (95% ward-cluster bootstrap CI: [1.3853, 1.6679]). Under 5,000 within-month label permutations preserving the exact monthly positive counts, none of the 5,000 permutations achieved either the observed mean monthly PR-AUC or the observed pooled TP count ($p = 0.00020$). Under the pre-registered decision rule, this constitutes **evidence of skill**.
2. **Sub-period Robustness**: In the cleaner historical sub-period (M7-M12), where model hyperparameters had not been exposed to validation feedback during earlier CV experiments, the pooled lift is 1.8990x (PR-AUC 0.3304 vs base rate 0.1740) with 78 observed TPs versus 52.2 expected by chance (1.49x lift). In the overlapping sub-period (M13-M18), lift is 1.2507x with 117 observed TPs versus 80.56 expected (1.45x lift).
3. **Outperformance over Persistence (B1)**: The tabular model reliably beats raw complaint persistence (B1) on rolling-origin evaluation ($+0.30$ paired lift difference, 95% CI: $[+0.16, +0.44]$, with $+38$ additional true positives).
4. **Competitiveness with Momentum (B2)**: The tabular model performs comparably in PR-AUC to momentum ($+0.07$ paired lift difference, 95% CI: $[-0.06, +0.19]$), though on the locked test reference row, momentum achieved higher scores (PR-AUC 0.2045 vs 0.1195).
5. **Insensitivity to Population Density (GAP-07)**: Removing `population_density` leaves the model virtually unchanged across both the rolling-origin backtest (PR-AUC 0.3346 vs 0.3347; paired diff $0.00$ [-0.06, +0.05]) and the locked test (0.1190 vs 0.1195; paired diff $0.00$ [-0.44, +0.29]), demonstrating that the model does not rely on noisy census interpolations.

### What This Does NOT Show
1. **No Overwrite of Locked Results**: This backtest is exploratory and retrospective. It does not alter, replace, or supersede the locked test result on Oct-Nov 2024 ($p = 0.196$). The locked test remains locked and unchanged.
2. **No Causal Inferences**: The model demonstrates associative predictive utility for ranking wards by surge risk. It does not establish that high complaint volume or meteorological indicators *cause* blackspots, nor does it quantify the counterfactual effect of municipal waste interventions.
3. **No Generalization Beyond Bangalore**: The feature relationships, geospatial boundaries, and complaint dynamics are specific to BBMP administrative data and cannot be assumed to hold in other municipal settings without local empirical re-validation.
4. **No Separation from Simple Ratio on Locked Reference Row**: While beating B1 persistence decisively across the 12 evaluation months, the model does not outperform the simple 1-month momentum ratio (B2) on the locked test window.
"""

    report_path = SCRIPT_DIR / "rolling_origin_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    log(f"Saved: {report_path} (SHA-256: {file_sha256(report_path)})")

    log("=" * 80)
    log("PART D COMPLETED SUCCESSFULLY")
    log("=" * 80)

if __name__ == "__main__":
    run_part_d()

