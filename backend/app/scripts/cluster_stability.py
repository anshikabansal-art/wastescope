"""Spatial cluster stability across two non-overlapping 3-month windows (2025-09 and 2026-07).

Prints numbers only (no conclusions).
"""
import asyncio
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.services.cluster_service import compute_spatial_clusters
from app.services.profile_service import window_months_ending

DEFAULT_DATABASE_URL = "postgresql+asyncpg://wastescope:wastescope@localhost:5432/wastescope"


def jaccard_index(a: set, b: set) -> float:
    union = a | b
    if not union:
        return 0.0
    return float(len(a & b)) / float(len(union))


async def compute_cluster_stability_async(
    database_url: str = None,
    n_draws: int = 1000,
    seed: int = 42,
) -> str:
    db_url = database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    eng = create_async_engine(db_url, echo=False)
    try:
        async with eng.connect() as conn:
            w_res = await conn.execute(text("SELECT id, ward_name FROM ward ORDER BY id ASC"))
            ward_rows: List[Tuple[int, str]] = [(int(r[0]), str(r[1])) for r in w_res.fetchall()]

            a_res = await conn.execute(text("SELECT ward_id, neighbor_id FROM ward_adjacency ORDER BY ward_id ASC, neighbor_id ASC"))
            adj_map: Dict[int, List[int]] = {wid: [] for wid, _ in ward_rows}
            for w1, w2 in a_res.fetchall():
                adj_map.setdefault(int(w1), []).append(int(w2))

            m_res = await conn.execute(text("""
                SELECT ward_id, year, month, garbage_complaints
                FROM ward_monthly_features
                WHERE (year = 2025 AND month IN (7, 8, 9))
                   OR (year = 2026 AND month IN (5, 6, 7))
                ORDER BY year ASC, month ASC, ward_id ASC
            """))
            df_all = pd.DataFrame(m_res.fetchall(), columns=["ward_id", "year", "month", "garbage_complaints"])
    finally:
        await eng.dispose()

    win1 = set(window_months_ending(2025, 9, 3))
    win2 = set(window_months_ending(2026, 7, 3))

    df1 = df_all[df_all.apply(lambda r: (int(r["year"]), int(r["month"])) in win1, axis=1)]
    df2 = df_all[df_all.apply(lambda r: (int(r["year"]), int(r["month"])) in win2, axis=1)]

    res1 = compute_spatial_clusters(
        ward_rows=ward_rows,
        adj_map=adj_map,
        df_monthly_3mo=df1,
        target_month_str="2025-09",
        window_months=["2025-07", "2025-08", "2025-09"],
    )
    res2 = compute_spatial_clusters(
        ward_rows=ward_rows,
        adj_map=adj_map,
        df_monthly_3mo=df2,
        target_month_str="2026-07",
        window_months=["2026-05", "2026-06", "2026-07"],
    )

    hh1 = {int(w["ward_id"]) for w in res1["wards"] if w["cluster_type"] == "high-high"}
    hh2 = {int(w["ward_id"]) for w in res2["wards"] if w["cluster_type"] == "high-high"}
    obs_jaccard = jaccard_index(hh1, hh2)

    pool = np.array([int(w["ward_id"]) for w in res2["wards"]], dtype=np.int64)
    k1, k2 = len(hh1), len(hh2)
    rng = np.random.default_rng(seed)
    rand_j = np.zeros(n_draws, dtype=float)
    for d in range(n_draws):
        s1 = set(rng.choice(pool, size=k1, replace=False).tolist()) if k1 > 0 else set()
        s2 = set(rng.choice(pool, size=k2, replace=False).tolist()) if k2 > 0 else set()
        rand_j[d] = jaccard_index(s1, s2)

    lines = [
        f"window_1: 2025-07..2025-09",
        f"window_1_global_i: {res1['global_morans_i']:.6f}",
        f"window_1_global_p: {res1['global_p_value']:.4f}",
        f"window_1_high_high_count: {k1}",
        f"window_2: 2026-05..2026-07",
        f"window_2_global_i: {res2['global_morans_i']:.6f}",
        f"window_2_global_p: {res2['global_p_value']:.4f}",
        f"window_2_high_high_count: {k2}",
        f"high_high_jaccard_observed: {obs_jaccard:.6f}",
        f"high_high_jaccard_random_draws: {n_draws}",
        f"high_high_jaccard_random_mean: {float(np.mean(rand_j)):.6f}",
        f"high_high_jaccard_random_sd: {float(np.std(rand_j, ddof=1)):.6f}",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(asyncio.run(compute_cluster_stability_async()), end="")
