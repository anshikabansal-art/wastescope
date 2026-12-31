"""Backtest the unusually_large spike tag across 2025-01 to 2026-07 (numbers and emails only)."""
import asyncio
import os
from typing import Any, Dict, List

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.api.alert_routes import _load_monthly_features_df, _load_subcategory_df
from app.services.alert_service import AlertContentBuilder

DEFAULT_DATABASE_URL = "postgresql+asyncpg://wastescope:wastescope@localhost:5432/wastescope"


def _iter_months(start_ym: str = "2025-01", end_ym: str = "2026-07") -> List[tuple]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    out = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


async def run_backtest_async() -> str:
    db_url = os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    eng = create_async_engine(db_url, echo=False)
    try:
        async with AsyncSession(eng) as db:
            df_all = await _load_monthly_features_df(db)
            df_subcat = await _load_subcategory_df(db)
    finally:
        await eng.dispose()

    builder = AlertContentBuilder()
    months = _iter_months("2025-01", "2026-07")

    monthly_rows: List[Dict[str, Any]] = []
    tagged_rows: List[Dict[str, Any]] = []
    email_snapshots: Dict[str, Dict[str, Any]] = {}

    for y, m in months:
        ym = f"{y:04d}-{m:02d}"
        res = builder.compute_jump_alert(year=y, month=m, df_all=df_all, df_subcat=df_subcat)
        monthly_rows.append(
            {
                "month": ym,
                "alerting_wards": int(res.get("total_qualifying", 0)),
                "tagged_wards": int(res.get("tagged_qualifying_count", 0)),
                "city_wide": bool(res.get("city_wide_rise", False)),
            }
        )
        for w in res.get("qualifying_wards", []):
            if w.get("unusually_large"):
                tagged_rows.append(
                    {
                        "ward_id": int(w["ward_id"]),
                        "ward_name": str(w["ward_name"]),
                        "month": ym,
                        "count": int(w["c"]),
                        "median": float(w["m"]) if w.get("m") is not None else None,
                    }
                )
        if ym in ("2026-07", "2025-08"):
            body = res.get("body", "") or ""
            email_snapshots[ym] = {
                "subject": res.get("subject", "") or "",
                "body": body,
                "body_chars": len(body),
                "body_lines": len(body.splitlines()) if body else 0,
            }

    lines: List[str] = []
    lines.append("MONTHLY_ALERT_AND_SPIKE_TAG_COUNTS (2025-01 to 2026-07)")
    lines.append("month | alerting_wards | tagged_wards | city_wide")
    for row in monthly_rows:
        lines.append(
            f"{row['month']} | {row['alerting_wards']} | {row['tagged_wards']} | {str(row['city_wide']).lower()}"
        )

    lines.append("")
    lines.append(f"TAGGED_WARD_MONTHS (total={len(tagged_rows)})")
    lines.append("ward_id | ward_name | month | count | median")
    for t in tagged_rows:
        med_str = f"{t['median']:g}" if t["median"] is not None else "NULL"
        lines.append(
            f"{t['ward_id']} | {t['ward_name']} | {t['month']} | {t['count']} | {med_str}"
        )

    for ym in ("2026-07", "2025-08"):
        snap = email_snapshots[ym]
        lines.append("")
        lines.append(f"EMAIL_{ym}")
        lines.append(f"subject: {snap['subject']}")
        lines.append(f"body_chars: {snap['body_chars']}")
        lines.append(f"body_lines: {snap['body_lines']}")
        lines.append("body_start")
        lines.append(snap["body"])
        lines.append("body_end")

    return "\n".join(lines) + "\n"


def main():
    print(asyncio.run(run_backtest_async()), end="")


if __name__ == "__main__":
    main()
