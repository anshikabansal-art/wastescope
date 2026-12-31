"""Compare WorldPop 2020 gridded population estimates against 2011 Census ward data.

Reads data/external/census2011_ward_population.csv strictly as plain CSV data,
matches 1..198 wards by Ward_No (ignoring any blank/Total summary row), and
prints numeric comparison metrics only (no conclusions).
"""
import asyncio
import csv
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.services.adjusted_ranking_service import compute_adjusted_ranking
from app.services.profile_service import window_months_ending

DEFAULT_DATABASE_URL = "postgresql+asyncpg://wastescope:wastescope@localhost:5432/wastescope"


def _norm_name(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip()).lower()


def load_census_csv(csv_path: str | Path) -> Dict[int, Dict[str, Any]]:
    """Parse OpenCity BBMP Ward-wise CSV into {ward_no: {...}}, ignoring non-ward rows."""
    by_no: Dict[int, Dict[str, Any]] = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_no = str(row.get("Ward_No", "") or "").strip()
            if not raw_no:
                continue
            try:
                wno = int(float(raw_no))
            except ValueError:
                continue
            raw_pop = str(row.get("Population (2011)", "") or "").replace(",", "").strip()
            pop_val: Optional[int]
            if not raw_pop:
                pop_val = None
            else:
                try:
                    pop_val = int(round(float(raw_pop)))
                except ValueError:
                    pop_val = None
            by_no[wno] = {
                "ward_no": wno,
                "ward_name_csv": str(row.get("Ward Name", "") or "").strip(),
                "census_pop": pop_val,
            }
    return by_no


async def fetch_db_wards_and_complaints(database_url: str = None) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    db_url = database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    eng = create_async_engine(db_url, echo=False)
    try:
        async with eng.connect() as conn:
            w_res = await conn.execute(text("""
                SELECT
                    w.id AS ward_id,
                    w.ward_no,
                    w.ward_name,
                    wf.population_density,
                    ST_Area(ST_Transform(w.boundary, 32643)) / 1000000.0 AS area_km2_32643
                FROM ward w
                LEFT JOIN ward_features wf ON w.id = wf.ward_id
                ORDER BY w.id ASC
            """))
            ward_rows = [
                {
                    "ward_id": int(r[0]),
                    "ward_no": int(r[1]) if r[1] is not None else int(r[0]),
                    "ward_name": str(r[2]),
                    "population_density": float(r[3]) if r[3] is not None else None,
                    "area_km2_32643": float(r[4]) if r[4] is not None else 0.0,
                }
                for r in w_res.fetchall()
            ]
            m_res = await conn.execute(text("""
                SELECT ward_id, year, month, garbage_complaints, data_quality_flag
                FROM ward_monthly_features
                WHERE (year = 2025) OR (year = 2026 AND month <= 7)
                ORDER BY year ASC, month ASC, ward_id ASC
            """))
            df_all = pd.DataFrame(
                m_res.fetchall(),
                columns=["ward_id", "year", "month", "garbage_complaints", "data_quality_flag"],
            )
    finally:
        await eng.dispose()
    return ward_rows, df_all


async def compute_population_vs_census_async(
    csv_path: str | Path,
    database_url: str = None,
) -> str:
    census_by_no = load_census_csv(csv_path)
    ward_rows, df_all = await fetch_db_wards_and_complaints(database_url)

    exact_name_matches = 0
    number_only_matches = 0
    blank_or_zero: List[Tuple[int, str, Any]] = []

    merged: List[Dict[str, Any]] = []
    for wr in ward_rows:
        wno = wr["ward_no"]
        cinfo = census_by_no.get(wno, {})
        cname = cinfo.get("ward_name_csv", "")
        cpop = cinfo.get("census_pop")
        if cinfo:
            if _norm_name(wr["ward_name"]) == _norm_name(cname):
                exact_name_matches += 1
            else:
                number_only_matches += 1
        if cpop is None or cpop <= 0:
            blank_or_zero.append((wr["ward_id"], wr["ward_name"], cpop))

        dens = wr["population_density"]
        est_pop = (float(dens) * wr["area_km2_32643"]) if dens is not None else None
        merged.append({
            **wr,
            "ward_name_csv": cname,
            "census_pop": cpop,
            "est_pop": est_pop,
        })

    total_census = sum(m["census_pop"] for m in merged if m["census_pop"] is not None)
    total_est = sum(m["est_pop"] for m in merged if m["est_pop"] is not None)

    valid_pairs = [m for m in merged if m["census_pop"] and m["est_pop"] is not None]
    census_arr = np.array([m["census_pop"] for m in valid_pairs], dtype=float)
    est_arr = np.array([m["est_pop"] for m in valid_pairs], dtype=float)
    ratios = est_arr / census_arr

    rho_pop = float(spearmanr(census_arr, est_arr).statistic)
    med_ratio = float(np.median(ratios))
    ratio_lt_05 = int(np.sum(ratios < 0.5))
    ratio_gt_2 = int(np.sum(ratios > 2.0))

    # Adjusted ranking for 2026-07 (12-mo window 2025-08..2026-07) using estimated population
    win_2607 = set(window_months_ending(2026, 7, 12))
    win_a = {(2025, m) for m in range(1, 10)}
    win_b = {(2025, m) for m in range(10, 13)} | {(2026, m) for m in range(1, 8)}

    df_2607 = df_all[df_all.apply(lambda r: (int(r["year"]), int(r["month"])) in win_2607, axis=1)]
    df_a = df_all[df_all.apply(lambda r: (int(r["year"]), int(r["month"])) in win_a, axis=1)]
    df_b = df_all[df_all.apply(lambda r: (int(r["year"]), int(r["month"])) in win_b, axis=1)]

    adj_2607 = compute_adjusted_ranking(ward_rows, df_2607, target_month_str="2026-07")
    merged_by_id = {m["ward_id"]: m for m in merged}

    small_36 = [
        w for w in adj_2607["wards"]
        if w.get("exclusion_reason") == "population too small"
    ]
    top5_rate = sorted(
        [w for w in adj_2607["wards"] if w["eligible"]],
        key=lambda w: w["adjusted_rank"],
    )[:5]

    raw_2607_map = df_2607.groupby("ward_id")["garbage_complaints"].sum().to_dict()
    raw_a_map = df_a.groupby("ward_id")["garbage_complaints"].sum().to_dict()
    raw_b_map = df_b.groupby("ward_id")["garbage_complaints"].sum().to_dict()

    wids_valid = [m["ward_id"] for m in valid_pairs]
    c_vec = np.array([merged_by_id[w]["census_pop"] for w in wids_valid], dtype=float)
    rho_c_raw_2607 = float(spearmanr(c_vec, [raw_2607_map.get(w, 0) for w in wids_valid]).statistic)
    rho_c_raw_a = float(spearmanr(c_vec, [raw_a_map.get(w, 0) for w in wids_valid]).statistic)
    rho_c_raw_b = float(spearmanr(c_vec, [raw_b_map.get(w, 0) for w in wids_valid]).statistic)

    lines: List[str] = [
        f"wards_matched_by_ward_no: {exact_name_matches + number_only_matches}",
        f"matched_by_exact_normalized_name: {exact_name_matches}",
        f"matched_by_ward_no_only: {number_only_matches}",
        f"blank_or_zero_census_count: {len(blank_or_zero)}",
        f"total_census_population_2011: {total_census}",
        f"total_estimated_population: {total_est:.2f}",
        f"spearman_census_vs_estimate: {rho_pop:.6f}",
        f"median_estimate_over_census: {med_ratio:.6f}",
        f"ratio_below_0_5_count: {ratio_lt_05}",
        f"ratio_above_2_0_count: {ratio_gt_2}",
        f"spearman_census_vs_raw_2026_07_12mo: {rho_c_raw_2607:.6f}",
        f"spearman_census_vs_raw_window_a: {rho_c_raw_a:.6f}",
        f"spearman_census_vs_raw_window_b: {rho_c_raw_b:.6f}",
        "",
        f"top_5_by_estimate_rate_2026_07 (count={len(top5_rate)}):",
    ]
    for w in top5_rate:
        m = merged_by_id[w["ward_id"]]
        lines.append(
            f"  ward_id={w['ward_id']}, name={w['ward_name']}, estimate={m['est_pop']:.2f}, census={m['census_pop']}"
        )

    lines.append("")
    lines.append(f"small_population_excluded_2026_07 (count={len(small_36)}):")
    for w in sorted(small_36, key=lambda x: x["ward_id"]):
        m = merged_by_id[w["ward_id"]]
        lines.append(
            f"  ward_id={w['ward_id']}, name={w['ward_name']}, estimate={m['est_pop']:.2f}, census={m['census_pop']}"
        )

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    csv_arg = sys.argv[1] if len(sys.argv) > 1 else "data/external/census2011_ward_population.csv"
    print(asyncio.run(compute_population_vs_census_async(csv_arg)), end="")
