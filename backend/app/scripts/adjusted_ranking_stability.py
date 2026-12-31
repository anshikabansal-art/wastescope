"""Stability check for raw vs 2011-census population-adjusted complaint rankings.

Window A: 2025-01 to 2025-09
Window B: 2025-10 to 2026-07

Prints numbers only (no conclusions).
"""
import asyncio
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.services.adjusted_ranking_service import compute_adjusted_ranking

DEFAULT_DATABASE_URL = "postgresql+asyncpg://wastescope:wastescope@localhost:5432/wastescope"


def _jaccard(a: set, b: set) -> float:
    u = a | b
    return float(len(a & b)) / float(len(u)) if u else 0.0


async def compute_adjusted_ranking_stability_async(database_url: str = None) -> str:
    db_url = database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    eng = create_async_engine(db_url, echo=False)
    try:
        async with eng.connect() as conn:
            w_res = await conn.execute(text("""
                SELECT
                    w.id AS ward_id,
                    w.ward_name,
                    wc.population_2011
                FROM ward w
                LEFT JOIN ward_census_2011 wc ON w.id = wc.ward_id
                ORDER BY w.id ASC
            """))
            ward_rows: List[Dict[str, Any]] = [
                {
                    "ward_id": int(r[0]),
                    "ward_name": str(r[1]),
                    "population_2011": int(r[2]) if r[2] is not None else None,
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

    win_a = {(2025, m) for m in range(1, 10)}
    win_b = {(2025, m) for m in range(10, 13)} | {(2026, m) for m in range(1, 8)}

    df_a = df_all[df_all.apply(lambda r: (int(r["year"]), int(r["month"])) in win_a, axis=1)]
    df_b = df_all[df_all.apply(lambda r: (int(r["year"]), int(r["month"])) in win_b, axis=1)]

    res_a = compute_adjusted_ranking(ward_rows, df_a, target_month_str="2025-09")
    res_b = compute_adjusted_ranking(ward_rows, df_b, target_month_str="2026-07")

    map_a = {int(w["ward_id"]): w for w in res_a["wards"]}
    map_b = {int(w["ward_id"]): w for w in res_b["wards"]}

    used_ids = sorted(
        wid for wid in map_a.keys()
        if map_a[wid]["eligible"] and map_b[wid]["eligible"]
    )
    n_used = len(used_ids)

    raw_a = np.array([map_a[w]["raw"] for w in used_ids], dtype=float)
    raw_b = np.array([map_b[w]["raw"] for w in used_ids], dtype=float)
    rate_a = np.array([map_a[w]["rate_per_1000"] for w in used_ids], dtype=float)
    rate_b = np.array([map_b[w]["rate_per_1000"] for w in used_ids], dtype=float)
    log_pop = np.log(np.array([map_a[w]["population_2011"] for w in used_ids], dtype=float))

    rho_raw_ab = float(spearmanr(raw_a, raw_b).statistic)
    rho_rate_ab = float(spearmanr(rate_a, rate_b).statistic)
    rho_raw_rate_a = float(spearmanr(raw_a, rate_a).statistic)
    rho_raw_rate_b = float(spearmanr(raw_b, rate_b).statistic)
    rho_logpop_raw_a = float(spearmanr(log_pop, raw_a).statistic)
    rho_logpop_raw_b = float(spearmanr(log_pop, raw_b).statistic)

    top_k = max(1, n_used // 4)
    top_raw_a = {used_ids[i] for i in np.argsort(-raw_a, kind="mergesort")[:top_k]}
    top_rate_a = {used_ids[i] for i in np.argsort(-rate_a, kind="mergesort")[:top_k]}
    top_raw_b = {used_ids[i] for i in np.argsort(-raw_b, kind="mergesort")[:top_k]}
    top_rate_b = {used_ids[i] for i in np.argsort(-rate_b, kind="mergesort")[:top_k]}

    jaccard_a = _jaccard(top_raw_a, top_rate_a)
    jaccard_b = _jaccard(top_raw_b, top_rate_b)

    r_raw_a = rankdata(-raw_a, method="average")
    r_rate_a = rankdata(-rate_a, method="average")
    r_raw_b = rankdata(-raw_b, method="average")
    r_rate_b = rankdata(-rate_b, method="average")

    shift25_a = int(np.sum(np.abs(r_rate_a - r_raw_a) >= 25.0))
    shift25_b = int(np.sum(np.abs(r_rate_b - r_raw_b) >= 25.0))

    lines = [
        f"wards_used_eligible_both: {n_used}",
        f"spearman_raw_a_vs_b: {rho_raw_ab:.6f}",
        f"spearman_rate_a_vs_b: {rho_rate_ab:.6f}",
        f"spearman_raw_vs_rate_a: {rho_raw_rate_a:.6f}",
        f"spearman_raw_vs_rate_b: {rho_raw_rate_b:.6f}",
        f"spearman_log_pop_vs_raw_a: {rho_logpop_raw_a:.6f}",
        f"spearman_log_pop_vs_raw_b: {rho_logpop_raw_b:.6f}",
        f"top_quarter_k: {top_k}",
        f"jaccard_top_quarter_raw_vs_rate_a: {jaccard_a:.6f}",
        f"jaccard_top_quarter_raw_vs_rate_b: {jaccard_b:.6f}",
        f"rank_change_ge_25_a: {shift25_a}",
        f"rank_change_ge_25_b: {shift25_b}",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(asyncio.run(compute_adjusted_ranking_stability_async()), end="")
