"""Ward profile calculation: chronic class (12-month top-25% persistence) and complaint problem type.

Fixed thresholds (do not tune post-hoc):
- Top quarter per month: top 25% of 198 wards ranked by garbage_complaints DESC, ward_id ASC.
- Chronic class over 12 months:
    - < 12 months history -> 'insufficient history' (no class)
    - >= 9 top months -> 'chronic'
    - 5..8 top months -> 'recurring'
    - 1..4 top months -> 'occasional' (plus 'spike_only' tag if max >= 3 * max(median, 1))
    - 0 top months -> 'none'
- Problem type over same 12 months from ward_month_subcategory:
    - Groups: missed_pickup, dumping, sweeping (remainder -> other)
    - Share = group / all_waste_complaints
    - Excess = ward_share - city_share
    - Fewer than 30 waste complaints -> 'too few complaints'
    - Largest excess >= 0.08 -> group label; else 'typical mix'
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROFILE_NOTICE = (
    "Based on complaint counts, which reflect reporting as well as waste. "
    "Not a confirmed blackspot."
)

GROUP_MISSED_PICKUP = "Garbage vehicle not arrived"
GROUP_DUMPING = {"Garbage dump", "Garbage dumping in vacant sites"}
GROUP_SWEEPING = "Sweeping not done"

PROBLEM_GROUP_LABELS = {
    "missed_pickup": "missed pickup",
    "dumping": "dumping",
    "sweeping": "sweeping",
}

MIN_COMPLAINTS_FOR_PROBLEM_TYPE = 30
EXCESS_THRESHOLD = 0.08


def map_subcategory_to_group(sub_category: str) -> str:
    s = str(sub_category).strip()
    if s == GROUP_MISSED_PICKUP:
        return "missed_pickup"
    if s in GROUP_DUMPING:
        return "dumping"
    if s == GROUP_SWEEPING:
        return "sweeping"
    return "other"


def window_months_ending(year: int, month: int, length: int = 12) -> List[Tuple[int, int]]:
    """Return `length` (year, month) pairs in chronological order ending at (year, month)."""
    res: List[Tuple[int, int]] = []
    y, m = year, month
    for _ in range(length):
        res.append((y, m))
        m -= 1
        if m == 0:
            y -= 1
            m = 12
    res.reverse()
    return res


def classify_chronic_from_counts(
    monthly_counts: List[float],
    top_months: int,
    required_months: int = 12,
) -> Dict[str, Any]:
    """Classify a single ward given its monthly garbage complaint counts and top-quarter count."""
    if len(monthly_counts) < required_months:
        return {
            "chronic_class": None,
            "chronic_status": "insufficient history",
            "top_months": None,
            "tags": [],
            "is_spike_only": False,
        }

    if top_months >= 9:
        c_cls = "chronic"
    elif top_months >= 5:
        c_cls = "recurring"
    elif top_months >= 1:
        c_cls = "occasional"
    else:
        c_cls = "none"

    tags: List[str] = []
    is_spike_only = False
    if c_cls == "occasional" and monthly_counts:
        med = max(float(np.median(monthly_counts)), 1.0)
        mx = float(np.max(monthly_counts))
        if mx >= 3.0 * med:
            tags.append("spike_only")
            is_spike_only = True

    return {
        "chronic_class": c_cls,
        "chronic_status": c_cls,
        "top_months": int(top_months),
        "tags": tags,
        "is_spike_only": is_spike_only,
    }


def compute_ward_profiles(
    df_monthly: pd.DataFrame,
    df_subcat: pd.DataFrame,
    target_year: int,
    target_month: int,
    required_months: int = 12,
) -> Dict[str, Any]:
    """Compute chronic class and problem type for all wards in the window ending (target_year, target_month)."""
    target_periods = window_months_ending(target_year, target_month, length=required_months)
    target_set = set(target_periods)

    if df_monthly.empty:
        return {
            "month": f"{target_year}-{target_month:02d}",
            "window_start": f"{target_periods[0][0]}-{target_periods[0][1]:02d}",
            "window_end": f"{target_year}-{target_month:02d}",
            "notice": PROFILE_NOTICE,
            "city_shares": {"missed_pickup": 0.0, "dumping": 0.0, "sweeping": 0.0, "other": 0.0},
            "total_wards": 0,
            "wards": [],
        }

    w_df = df_monthly[
        df_monthly.apply(lambda r: (int(r["year"]), int(r["month"])) in target_set, axis=1)
    ].copy()

    # All wards present in the monthly data (preserving ward names)
    ward_meta = (
        df_monthly[["ward_id", "ward_name"]]
        .drop_duplicates(subset=["ward_id"])
        .sort_values("ward_id")
    )
    ward_ids = [int(r.ward_id) for r in ward_meta.itertuples(index=False)]
    ward_names = {int(r.ward_id): str(r.ward_name) for r in ward_meta.itertuples(index=False)}

    # Count top-25% months per ward
    distinct_months_present = sorted({(int(r.year), int(r.month)) for r in w_df[["year", "month"]].drop_duplicates().itertuples(index=False)})
    top_counts: Dict[int, int] = {wid: 0 for wid in ward_ids}
    ward_month_vals: Dict[int, List[float]] = {wid: [] for wid in ward_ids}

    for (yr, mo), g in w_df.groupby(["year", "month"]):
        g_clean = g.copy()
        g_clean["gc"] = g_clean["garbage_complaints"].fillna(0).astype(float)
        g_sorted = g_clean.sort_values(["gc", "ward_id"], ascending=[False, True])
        top_k = max(1, len(g_sorted) // 4)
        top_ids = set(g_sorted.head(top_k)["ward_id"].astype(int))
        for r in g_sorted.itertuples(index=False):
            wid = int(r.ward_id)
            ward_month_vals[wid].append(float(r.gc))
            if wid in top_ids:
                top_counts[wid] += 1

    # Aggregate sub-categories over the exact same window
    sub_counts: Dict[int, Dict[str, int]] = {
        wid: {"missed_pickup": 0, "dumping": 0, "sweeping": 0, "other": 0}
        for wid in ward_ids
    }
    if df_subcat is not None and not df_subcat.empty:
        s_df = df_subcat[
            df_subcat.apply(lambda r: (int(r["year"]), int(r["month"])) in target_set, axis=1)
        ]
        for r in s_df.itertuples(index=False):
            wid = int(r.ward_id)
            if wid not in sub_counts:
                continue
            grp = map_subcategory_to_group(r.sub_category)
            sub_counts[wid][grp] += int(r.complaints)

    city_totals = {"missed_pickup": 0, "dumping": 0, "sweeping": 0, "other": 0}
    for wid in ward_ids:
        for grp in city_totals:
            city_totals[grp] += sub_counts[wid][grp]
    city_all_waste = sum(city_totals.values())

    if city_all_waste > 0:
        city_shares = {
            grp: round(city_totals[grp] / city_all_waste, 6)
            for grp in ("missed_pickup", "dumping", "sweeping", "other")
        }
    else:
        city_shares = {"missed_pickup": 0.0, "dumping": 0.0, "sweeping": 0.0, "other": 0.0}

    wards_out: List[Dict[str, Any]] = []
    window_complete = len(distinct_months_present) >= required_months

    for wid in ward_ids:
        vals = ward_month_vals[wid] if window_complete else ward_month_vals[wid]
        chronic_info = classify_chronic_from_counts(
            monthly_counts=vals if window_complete else vals[: max(0, required_months - 1)],
            top_months=top_counts[wid],
            required_months=required_months,
        )

        wc = sub_counts[wid]
        all_waste = sum(wc.values())
        if all_waste > 0:
            shares = {
                "missed_pickup": round(wc["missed_pickup"] / all_waste, 6),
                "dumping": round(wc["dumping"] / all_waste, 6),
                "sweeping": round(wc["sweeping"] / all_waste, 6),
                "other": round(wc["other"] / all_waste, 6),
            }
            # Preserve exact sum=1.0 against rounding drift in other when needed
            raw_shares = {g: wc[g] / all_waste for g in ("missed_pickup", "dumping", "sweeping", "other")}
        else:
            shares = {"missed_pickup": 0.0, "dumping": 0.0, "sweeping": 0.0, "other": 0.0}
            raw_shares = shares

        raw_city = {
            g: (city_totals[g] / city_all_waste if city_all_waste > 0 else 0.0)
            for g in ("missed_pickup", "dumping", "sweeping")
        }
        excess = {
            g: round(raw_shares[g] - raw_city[g], 6)
            for g in ("missed_pickup", "dumping", "sweeping")
        }

        if all_waste < MIN_COMPLAINTS_FOR_PROBLEM_TYPE:
            problem_label = "too few complaints"
        else:
            raw_excess = {g: raw_shares[g] - raw_city[g] for g in ("missed_pickup", "dumping", "sweeping")}
            best_g = max(("missed_pickup", "dumping", "sweeping"), key=lambda g: (raw_excess[g], g))
            if raw_excess[best_g] >= EXCESS_THRESHOLD:
                problem_label = PROBLEM_GROUP_LABELS[best_g]
            else:
                problem_label = "typical mix"

        wards_out.append({
            "ward_id": wid,
            "ward_name": ward_names[wid],
            "chronic_class": chronic_info["chronic_class"],
            "chronic_status": chronic_info["chronic_status"],
            "top_months": chronic_info["top_months"],
            "months_observed": len(vals),
            "tags": chronic_info["tags"],
            "is_spike_only": chronic_info["is_spike_only"],
            "problem_type": problem_label,
            "waste_complaints_12mo": all_waste,
            "shares": shares,
            "excess": excess,
            "notice": PROFILE_NOTICE,
        })

    return {
        "month": f"{target_year}-{target_month:02d}",
        "window_start": f"{target_periods[0][0]}-{target_periods[0][1]:02d}",
        "window_end": f"{target_year}-{target_month:02d}",
        "months_available": len(distinct_months_present),
        "notice": PROFILE_NOTICE,
        "city_shares": city_shares,
        "total_wards": len(wards_out),
        "wards": wards_out,
    }
