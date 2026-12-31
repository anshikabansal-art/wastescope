"""Check monthly garbage-complaint series and extreme spikes in 2025-08..2026-07.

Report-only script (no exclusions or changes):
- Prints 12 monthly counts (2025-08..2026-07) for wards 85, 81, 54, 149, 84, 50, 150.
- Lists every ward-month across all 198 wards where complaints >= 100 AND
  complaints > 5 * median(other 11 months of that ward).
"""
import asyncio
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.services.profile_service import window_months_ending

DEFAULT_DATABASE_URL = "postgresql+asyncpg://wastescope:wastescope@localhost:5432/wastescope"
FOCUS_WARDS = [85, 81, 54, 149, 84, 50, 150]


async def compute_window_spike_check_async(database_url: str = None) -> str:
    db_url = database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    win = window_months_ending(2026, 7, 12)
    win_strs = [f"{y}-{m:02d}" for y, m in win]

    eng = create_async_engine(db_url, echo=False)
    try:
        async with eng.connect() as conn:
            clauses = " OR ".join(f"(mf.year = :y{i} AND mf.month = :m{i})" for i in range(len(win)))
            params = {}
            for i, (y, m) in enumerate(win):
                params[f"y{i}"] = y
                params[f"m{i}"] = m
            res = await conn.execute(text(f"""
                SELECT w.id AS ward_id, w.ward_name, mf.year, mf.month, mf.garbage_complaints
                FROM ward w
                JOIN ward_monthly_features mf ON w.id = mf.ward_id
                WHERE {clauses}
                ORDER BY w.id ASC, mf.year ASC, mf.month ASC
            """), params)
            df = pd.DataFrame(res.fetchall(), columns=["ward_id", "ward_name", "year", "month", "garbage_complaints"])
    finally:
        await eng.dispose()

    lines: List[str] = ["### 12-month counts (2025-08 to 2026-07) for selected wards", f"months: {', '.join(win_strs)}"]
    for wid in FOCUS_WARDS:
        wdf = df[df["ward_id"] == wid].sort_values(["year", "month"])
        wname = str(wdf["ward_name"].iloc[0]) if not wdf.empty else f"Ward {wid}"
        counts_map = {(int(r.year), int(r.month)): int(r.garbage_complaints) for r in wdf.itertuples(index=False)}
        vals = [str(counts_map.get(ym, 0)) for ym in win]
        lines.append(f"ward {wid} ({wname}): [{', '.join(vals)}]")

    lines.append("")
    lines.append("### Spikes: garbage_complaints >= 100 AND > 5 * median(other 11 months)")
    flagged: List[Tuple[int, str, str, int, float, float]] = []
    for wid, grp in df.groupby("ward_id"):
        grp_s = grp.sort_values(["year", "month"])
        wname = str(grp_s["ward_name"].iloc[0])
        vals = grp_s["garbage_complaints"].astype(int).tolist()
        periods = [f"{int(y)}-{int(m):02d}" for y, m in zip(grp_s["year"], grp_s["month"])]
        for idx, (per, cnt) in enumerate(zip(periods, vals)):
            if cnt < 100:
                continue
            others = vals[:idx] + vals[idx + 1 :]
            med_other = float(np.median(others)) if others else 0.0
            if cnt > 5.0 * med_other:
                ratio = (cnt / med_other) if med_other > 0 else float("inf")
                flagged.append((int(wid), wname, per, cnt, med_other, ratio))

    if not flagged:
        lines.append("none")
    else:
        for wid, wname, per, cnt, med_other, ratio in flagged:
            ratio_str = f"{ratio:.2f}x" if np.isfinite(ratio) else "inf"
            lines.append(f"ward {wid} ({wname}) {per}: count={cnt}, other_11_median={med_other:.1f}, ratio={ratio_str}")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(asyncio.run(compute_window_spike_check_async()), end="")
