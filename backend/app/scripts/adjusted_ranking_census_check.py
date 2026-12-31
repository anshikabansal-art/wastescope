"""Side-by-side adjusted complaint ranking check using 2011 Census population.

Does NOT modify the API or dashboard. Prints numeric results only.
"""
import asyncio
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import spearmanr

from app.scripts.population_vs_census import fetch_db_wards_and_complaints, load_census_csv
from app.services.adjusted_ranking_service import compute_adjusted_ranking
from app.services.profile_service import window_months_ending


def _jaccard(a: set, b: set) -> float:
    u = a | b
    return float(len(a & b)) / float(len(u)) if u else 0.0


async def compute_census_ranking_check_async(
    csv_path: str | Path,
    database_url: str = None,
) -> str:
    census_by_no = load_census_csv(csv_path)
    ward_rows_est, df_all = await fetch_db_wards_and_complaints(database_url)

    # Same compute_adjusted_ranking rule, substituting census population as population_density with area=1.0
    ward_rows_census: List[Dict[str, Any]] = []
    for wr in ward_rows_est:
        cpop = census_by_no.get(wr["ward_no"], {}).get("census_pop")
        ward_rows_census.append({
            "ward_id": wr["ward_id"],
            "ward_name": wr["ward_name"],
            "population_density": float(cpop) if (cpop is not None and cpop > 0) else None,
            "area_km2_32643": 1.0,
        })

    win_2607 = set(window_months_ending(2026, 7, 12))
    win_a = {(2025, m) for m in range(1, 10)}
    win_b = {(2025, m) for m in range(10, 13)} | {(2026, m) for m in range(1, 8)}

    df_2607 = df_all[df_all.apply(lambda r: (int(r["year"]), int(r["month"])) in win_2607, axis=1)]
    df_a = df_all[df_all.apply(lambda r: (int(r["year"]), int(r["month"])) in win_a, axis=1)]
    df_b = df_all[df_all.apply(lambda r: (int(r["year"]), int(r["month"])) in win_b, axis=1)]

    c_2607 = compute_adjusted_ranking(ward_rows_census, df_2607, target_month_str="2026-07")
    c_a = compute_adjusted_ranking(ward_rows_census, df_a, target_month_str="2025-09")
    c_b = compute_adjusted_ranking(ward_rows_census, df_b, target_month_str="2026-07")

    e_a = compute_adjusted_ranking(ward_rows_est, df_a, target_month_str="2025-09")
    e_b = compute_adjusted_ranking(ward_rows_est, df_b, target_month_str="2026-07")

    top5_c_2607 = sorted(
        [w for w in c_2607["wards"] if w["eligible"]],
        key=lambda w: w["adjusted_rank"],
    )[:5]

    ca_map = {w["ward_id"]: w for w in c_a["wards"]}
    cb_map = {w["ward_id"]: w for w in c_b["wards"]}
    ea_map = {w["ward_id"]: w for w in e_a["wards"]}
    eb_map = {w["ward_id"]: w for w in e_b["wards"]}

    # Census-eligible in both A and B for A-vs-B rate Spearman
    both_c_ids = sorted(w for w in ca_map if ca_map[w]["eligible"] and cb_map[w]["eligible"])
    rho_census_rate_ab = float(
        spearmanr(
            [ca_map[w]["rate_per_1000"] for w in both_c_ids],
            [cb_map[w]["rate_per_1000"] for w in both_c_ids],
        ).statistic
    )

    # Inside A and inside B: raw vs census-rate Spearman (among census-eligible wards in that window)
    elig_ca_ids = sorted(w for w in ca_map if ca_map[w]["eligible"])
    elig_cb_ids = sorted(w for w in cb_map if cb_map[w]["eligible"])
    rho_raw_vs_crate_a = float(
        spearmanr(
            [ca_map[w]["raw"] for w in elig_ca_ids],
            [ca_map[w]["rate_per_1000"] for w in elig_ca_ids],
        ).statistic
    )
    rho_raw_vs_crate_b = float(
        spearmanr(
            [cb_map[w]["raw"] for w in elig_cb_ids],
            [cb_map[w]["rate_per_1000"] for w in elig_cb_ids],
        ).statistic
    )

    # Jaccard overlap of top quarter by census-rate vs estimate-rate inside A and inside B
    # Computed over each ranking's eligible top quarter, and also over the common-eligible subset
    elig_ea_ids = sorted(w for w in ea_map if ea_map[w]["eligible"])
    elig_eb_ids = sorted(w for w in eb_map if eb_map[w]["eligible"])

    def _top_quarter_set(wmap: dict, wids: list, key: str) -> set:
        k = max(1, len(wids) // 4)
        ranked = sorted(wids, key=lambda wid: (-float(wmap[wid][key]), wid))
        return set(ranked[:k])

    j_a_full = _jaccard(
        _top_quarter_set(ca_map, elig_ca_ids, "rate_per_1000"),
        _top_quarter_set(ea_map, elig_ea_ids, "rate_per_1000"),
    )
    j_b_full = _jaccard(
        _top_quarter_set(cb_map, elig_cb_ids, "rate_per_1000"),
        _top_quarter_set(eb_map, elig_eb_ids, "rate_per_1000"),
    )

    common_a = sorted(set(elig_ca_ids) & set(elig_ea_ids))
    common_b = sorted(set(elig_cb_ids) & set(elig_eb_ids))
    j_a_common = _jaccard(
        _top_quarter_set(ca_map, common_a, "rate_per_1000"),
        _top_quarter_set(ea_map, common_a, "rate_per_1000"),
    )
    j_b_common = _jaccard(
        _top_quarter_set(cb_map, common_b, "rate_per_1000"),
        _top_quarter_set(eb_map, common_b, "rate_per_1000"),
    )

    lines = [
        f"census_2026_07_eligible_count: {c_2607['eligible_count']}",
        f"census_2026_07_excluded_count: {c_2607['excluded_count']}",
        f"census_2026_07_excluded_by_reason: {c_2607['excluded_by_reason']}",
        "top_5_by_census_rate_2026_07:",
    ]
    for w in top5_c_2607:
        lines.append(
            f"  ward_id={w['ward_id']}, name={w['ward_name']}, rate_per_1000={w['rate_per_1000']:.4f}, raw={w['raw']}, census_pop={int(w['estimated_population'])}"
        )
    lines.extend([
        f"wards_census_eligible_both_a_and_b: {len(both_c_ids)}",
        f"spearman_census_rate_a_vs_b: {rho_census_rate_ab:.6f}",
        f"wards_census_eligible_a: {len(elig_ca_ids)}",
        f"spearman_raw_vs_census_rate_a: {rho_raw_vs_crate_a:.6f}",
        f"wards_census_eligible_b: {len(elig_cb_ids)}",
        f"spearman_raw_vs_census_rate_b: {rho_raw_vs_crate_b:.6f}",
        f"jaccard_top_quarter_census_vs_estimate_a_all_eligible: {j_a_full:.6f}",
        f"jaccard_top_quarter_census_vs_estimate_b_all_eligible: {j_b_full:.6f}",
        f"common_eligible_a: {len(common_a)}",
        f"jaccard_top_quarter_census_vs_estimate_a_common_eligible: {j_a_common:.6f}",
        f"common_eligible_b: {len(common_b)}",
        f"jaccard_top_quarter_census_vs_estimate_b_common_eligible: {j_b_common:.6f}",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    csv_arg = sys.argv[1] if len(sys.argv) > 1 else "data/external/census2011_ward_population.csv"
    print(asyncio.run(compute_census_ranking_check_async(csv_arg)), end="")
