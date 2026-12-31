#!/usr/bin/env python3
"""Idempotent loader for ward_month_subcategory counts (2023-01 to 2026-07)."""
import asyncio
import csv
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

DEFAULT_DATABASE_URL = "postgresql+asyncpg://wastescope:wastescope@localhost:5432/wastescope"


def _parse_int_nonneg(val: Any) -> Tuple[bool, Optional[int]]:
    if val is None or str(val).strip() == "":
        return False, None
    try:
        f = float(str(val).strip())
        if not math.isfinite(f) or f != int(f) or int(f) < 0:
            return False, None
        return True, int(f)
    except Exception:
        return False, None


async def load_subcategory_counts_async(
    csv_path: str,
    database_url: Optional[str] = None,
) -> Dict[str, int]:
    db_url = database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    engine = create_async_engine(db_url, echo=False)
    inserted = 0
    updated = 0
    rejected = 0
    valid_rows: List[Dict[str, Any]] = []

    try:
        async with engine.begin() as conn:
            res = await conn.execute(text("SELECT id FROM ward"))
            valid_ward_ids = {int(r[0]) for r in res.fetchall()}

            existing_res = await conn.execute(
                text("SELECT ward_id, year, month, sub_category FROM ward_month_subcategory")
            )
            existing_keys = {(int(r[0]), int(r[1]), int(r[2]), str(r[3])) for r in existing_res.fetchall()}

            with open(path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    ok_w, wid = _parse_int_nonneg(row.get("ward_id"))
                    ok_y, yr = _parse_int_nonneg(row.get("year"))
                    ok_m, mo = _parse_int_nonneg(row.get("month"))
                    ok_c, cnt = _parse_int_nonneg(row.get("complaints"))
                    sub_cat = (row.get("sub_category") or "").strip()
                    if not (ok_w and wid in valid_ward_ids):
                        rejected += 1
                        continue
                    if not (ok_y and yr is not None and 2023 <= yr <= 2100):
                        rejected += 1
                        continue
                    if not (ok_m and mo is not None and 1 <= mo <= 12):
                        rejected += 1
                        continue
                    if not (ok_c and cnt is not None) or not sub_cat:
                        rejected += 1
                        continue

                    key = (wid, yr, mo, sub_cat)
                    if key in existing_keys:
                        updated += 1
                    else:
                        inserted += 1
                        existing_keys.add(key)

                    valid_rows.append({
                        "ward_id": wid,
                        "year": yr,
                        "month": mo,
                        "sub_category": sub_cat,
                        "complaints": cnt,
                    })

            if valid_rows:
                upsert_sql = text("""
                    INSERT INTO ward_month_subcategory (ward_id, year, month, sub_category, complaints)
                    VALUES (:ward_id, :year, :month, :sub_category, :complaints)
                    ON CONFLICT (ward_id, year, month, sub_category) DO UPDATE SET
                        complaints = EXCLUDED.complaints
                """)
                batch_size = 2000
                for i in range(0, len(valid_rows), batch_size):
                    await conn.execute(upsert_sql, valid_rows[i:i + batch_size])

            mismatch_res = await conn.execute(text("""
                WITH sub_agg AS (
                    SELECT ward_id, year, month, SUM(complaints) AS sub_sum
                    FROM ward_month_subcategory
                    GROUP BY ward_id, year, month
                )
                SELECT
                    COUNT(*) AS total_cells,
                    COUNT(*) FILTER (WHERE COALESCE(s.sub_sum, 0) <> COALESCE(wmf.garbage_complaints, 0)) AS mismatches,
                    COUNT(*) FILTER (WHERE wmf.year >= 2025 AND COALESCE(s.sub_sum, 0) <> COALESCE(wmf.garbage_complaints, 0)) AS ext_mismatches
                FROM ward_monthly_features wmf
                LEFT JOIN sub_agg s
                  ON s.ward_id = wmf.ward_id AND s.year = wmf.year AND s.month = wmf.month
            """))
            m_row = mismatch_res.fetchone()
            total_cells = int(m_row[0]) if m_row else 0
            mismatches = int(m_row[1]) if m_row else 0
            ext_mismatches = int(m_row[2]) if m_row else 0
    finally:
        await engine.dispose()

    return {
        "inserted": inserted,
        "updated": updated,
        "rejected": rejected,
        "total_cells": total_cells,
        "mismatches": mismatches,
        "ext_mismatches": ext_mismatches,
    }
