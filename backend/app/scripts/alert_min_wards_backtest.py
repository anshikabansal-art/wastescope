"""Replay ALERT_MIN_WARDS_FOR_EMAIL=3 across 2025-01 to 2026-07 against prior backtest counts."""
import argparse
import asyncio
import os
import sys
from typing import Any, Dict, List, Tuple

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.api.alert_routes import _load_monthly_features_df, _load_sent_email_wards_by_period, _load_subcategory_df
from app.services.alert_service import AlertContentBuilder

DEFAULT_DATABASE_URL = "postgresql+asyncpg://wastescope:wastescope@localhost:5432/wastescope"


def _iter_months(start_ym: str = "2025-01", end_ym: str = "2026-07") -> List[Tuple[int, int]]:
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


def _parse_old_backtest(raw: str) -> Tuple[Dict[str, int], int]:
    """Parse old alerting_wards per month and count months with alerting_wards > 0."""
    old_map: Dict[str, int] = {}
    old_send_months = 0
    in_table = False
    for line in raw.splitlines():
        s = line.strip().lstrip("\ufeff")
        if s.startswith("month | alerting_wards"):
            in_table = True
            continue
        if in_table:
            if not s or not s[0].isdigit():
                break
            parts = [p.strip() for p in s.split("|")]
            if len(parts) >= 2:
                ym = parts[0]
                old_q = int(parts[1])
                old_map[ym] = old_q
                if old_q > 0:
                    old_send_months += 1
    return old_map, old_send_months


async def run_replay_async(old_raw: str) -> str:
    old_map, old_send_months = _parse_old_backtest(old_raw)

    db_url = os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    eng = create_async_engine(db_url, echo=False)
    try:
        async with AsyncSession(eng) as db:
            df_all = await _load_monthly_features_df(db)
            df_subcat = await _load_subcategory_df(db)
            # Replay compares dry-run/threshold rule against prior backtest across 2025-01..2026-07;
            # include sent DB rows only if any exist for those periods (2024-12 has 0 impact on 2025-01).
            sent_map = await _load_sent_email_wards_by_period(db)
    finally:
        await eng.dispose()

    builder = AlertContentBuilder()
    months = _iter_months("2025-01", "2026-07")

    rows: List[Dict[str, Any]] = []
    previews: Dict[str, Dict[str, Any]] = {}

    for y, m in months:
        ym = f"{y:04d}-{m:02d}"
        res = builder.compute_jump_alert(
            year=y,
            month=m,
            df_all=df_all,
            df_subcat=df_subcat,
            sent_email_ward_ids_by_period=sent_map,
        )
        q_new = int(res.get("total_qualifying", 0))
        q_old = old_map.get(ym)
        rows.append(
            {
                "month": ym,
                "Q": q_new,
                "would_send": bool(res.get("would_send", False)),
                "tagged_wards": int(res.get("tagged_qualifying_count", 0)),
                "city_wide": bool(res.get("city_wide_rise", False)),
                "old_Q": q_old,
                "delta_Q": (q_new - q_old) if q_old is not None else None,
            }
        )
        if ym in ("2026-07", "2025-08"):
            previews[ym] = {
                "would_send": bool(res.get("would_send", False)),
                "preview_text": res.get("email_preview_text", ""),
                "body": res.get("body", ""),
                "subject": res.get("subject", ""),
            }

    new_send_months = sum(1 for r in rows if r["would_send"])
    lines: List[str] = []
    lines.append("MIN_WARDS_REPLAY (2025-01 to 2026-07, ALERT_MIN_WARDS_FOR_EMAIL=3)")
    lines.append(f"months_total: {len(rows)}")
    lines.append(f"months_would_send_new: {new_send_months}")
    lines.append(f"months_sent_old: {old_send_months}")
    lines.append("month | Q | would_send | tagged_wards | city_wide | old_Q | delta_Q")
    for r in rows:
        old_s = str(r["old_Q"]) if r["old_Q"] is not None else "N/A"
        delta_s = f"{r['delta_Q']:+d}" if r["delta_Q"] is not None else "N/A"
        lines.append(
            f"{r['month']} | {r['Q']} | {str(r['would_send']).lower()} | {r['tagged_wards']} | "
            f"{str(r['city_wide']).lower()} | {old_s} | {delta_s}"
        )

    for ym in ("2026-07", "2025-08"):
        p = previews[ym]
        lines.append("")
        lines.append(f"PREVIEW_{ym} (would_send={str(p['would_send']).lower()})")
        lines.append(p["preview_text"])

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-stdin", action="store_true", help="Read old backtest table from stdin")
    args = parser.parse_args()
    old_raw = sys.stdin.read() if args.old_stdin else ""
    print(asyncio.run(run_replay_async(old_raw)), end="")


if __name__ == "__main__":
    main()
