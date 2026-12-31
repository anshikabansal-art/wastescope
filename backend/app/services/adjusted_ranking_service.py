"""Population-adjusted complaint ranking (complaints per 1,000 residents, 2011 Census).

Fixed rules (do not tune post-hoc):
- Window: 12 months ending in target month M (or any supplied window dataframe)
- raw = sum of garbage_complaints in window
- population_2011 = 2011 census ward population from ward_census_2011
- rate_per_1000 = 1000 * raw / population_2011
- Eligible iff:
    1. population_2011 is present (else "missing population")
    2. population_2011 >= 5000 (else "population too small")
    3. raw >= 30 (else "too few complaints")
    4. no data_quality_flag in the window (else "flagged")
- Ties receive average rank via scipy.stats.rankdata(-values, method="average")
- rank_change = adjusted_rank - raw_rank_eligible (among eligible wards only)
"""
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import rankdata

POPULATION_MIN_THRESHOLD = 5000.0
RAW_MIN_THRESHOLD = 30
EXCLUSION_REASONS = (
    "population too small",
    "too few complaints",
    "flagged",
    "missing population",
)
ADJUSTED_RANKING_NOTE = (
    "Population is the 2011 census count, which is old; outer wards have grown since. "
    "Complaints reflect reporting as well as waste. "
    "This is not a measure of how much garbage there is."
)


def _is_dq_true(val: Any) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    return s in {"true", "t", "1", "yes"}


def _fmt_rank(val: float) -> float | int:
    if float(val).is_integer():
        return int(round(val))
    return round(float(val), 6)


def compute_adjusted_ranking(
    ward_rows: List[Dict[str, Any]],
    df_monthly_window: pd.DataFrame,
    target_month_str: str = "",
    window_months: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute raw and 2011-census-population-adjusted complaint rankings for every ward."""
    wards_sorted = sorted(ward_rows, key=lambda r: int(r["ward_id"]))

    raw_map: Dict[int, int] = {}
    dq_map: Dict[int, bool] = {}
    if not df_monthly_window.empty:
        for wid, grp in df_monthly_window.groupby("ward_id"):
            wid_int = int(wid)
            raw_map[wid_int] = int(round(float(grp["garbage_complaints"].fillna(0).sum())))
            if "data_quality_flag" in grp.columns:
                dq_map[wid_int] = any(_is_dq_true(v) for v in grp["data_quality_flag"].tolist())
            else:
                dq_map[wid_int] = False

    records: List[Dict[str, Any]] = []
    for wr in wards_sorted:
        wid = int(wr["ward_id"])
        wname = str(wr["ward_name"])
        pop_val = wr.get("population_2011")
        has_pop = pop_val is not None and not (isinstance(pop_val, float) and np.isnan(pop_val))
        pop_num = int(round(float(pop_val))) if has_pop else None

        raw_val = raw_map.get(wid, 0)
        is_flagged = dq_map.get(wid, False)

        rate = (1000.0 * float(raw_val) / float(pop_num)) if (pop_num is not None and pop_num > 0) else None

        reason: Optional[str] = None
        if pop_num is None:
            reason = "missing population"
        elif float(pop_num) < POPULATION_MIN_THRESHOLD:
            reason = "population too small"
        elif raw_val < RAW_MIN_THRESHOLD:
            reason = "too few complaints"
        elif is_flagged:
            reason = "flagged"

        records.append({
            "ward_id": wid,
            "ward_name": wname,
            "raw": int(raw_val),
            "population_2011": pop_num,
            "rate_per_1000": round(rate, 4) if rate is not None else None,
            "_rate_exact": rate,
            "eligible": reason is None,
            "exclusion_reason": reason,
        })

    n_total = len(records)
    if n_total > 0:
        all_raw_arr = np.array([float(r["raw"]) for r in records], dtype=float)
        all_raw_ranks = rankdata(-all_raw_arr, method="average")
        for idx, rec in enumerate(records):
            rec["raw_rank"] = _fmt_rank(float(all_raw_ranks[idx]))

    eligible_indices = [i for i, r in enumerate(records) if r["eligible"]]
    n_eligible = len(eligible_indices)

    if n_eligible > 0:
        elig_rates = np.array([float(records[i]["_rate_exact"]) for i in eligible_indices], dtype=float)
        elig_raws = np.array([float(records[i]["raw"]) for i in eligible_indices], dtype=float)
        adj_ranks = rankdata(-elig_rates, method="average")
        raw_elig_ranks = rankdata(-elig_raws, method="average")
        for pos, rec_idx in enumerate(eligible_indices):
            ar = float(adj_ranks[pos])
            rr = float(raw_elig_ranks[pos])
            records[rec_idx]["adjusted_rank"] = _fmt_rank(ar)
            records[rec_idx]["raw_rank_eligible"] = _fmt_rank(rr)
            records[rec_idx]["rank_change"] = _fmt_rank(ar - rr)

    excluded_by_reason: Dict[str, int] = {k: 0 for k in EXCLUSION_REASONS}
    wards_out: List[Dict[str, Any]] = []
    for rec in records:
        if not rec["eligible"] and rec["exclusion_reason"] in excluded_by_reason:
            excluded_by_reason[rec["exclusion_reason"]] += 1
            rec["adjusted_rank"] = None
            rec["raw_rank_eligible"] = None
            rec["rank_change"] = None
        wards_out.append({
            "ward_id": rec["ward_id"],
            "ward_name": rec["ward_name"],
            "raw": rec["raw"],
            "raw_rank": rec.get("raw_rank"),
            "population_2011": rec["population_2011"],
            "rate_per_1000": rec["rate_per_1000"],
            "adjusted_rank": rec["adjusted_rank"],
            "raw_rank_eligible": rec["raw_rank_eligible"],
            "rank_change": rec["rank_change"],
            "eligible": rec["eligible"],
            "exclusion_reason": rec["exclusion_reason"],
        })

    return {
        "month": target_month_str,
        "window_months": window_months or [],
        "total_wards": n_total,
        "eligible_count": n_eligible,
        "excluded_count": n_total - n_eligible,
        "excluded_by_reason": excluded_by_reason,
        "note": ADJUSTED_RANKING_NOTE,
        "wards": wards_out,
    }
