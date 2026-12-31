#!/usr/bin/env python3
"""Idempotent loader for extension ward monthly features (2025-01 onwards)."""
import asyncio
import csv
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

DEFAULT_DATABASE_URL = "postgresql+asyncpg://wastescope:wastescope@localhost:5432/wastescope"


def _parse_int_nonneg(val: Any) -> Tuple[bool, Optional[int]]:
    if val is None or str(val).strip() == "":
        return True, None
    s = str(val).strip()
    try:
        f = float(s)
        if not math.isfinite(f) or f != int(f) or int(f) < 0:
            return False, None
        return True, int(f)
    except Exception:
        return False, None


def _parse_float_opt(val: Any) -> Tuple[bool, Optional[float]]:
    if val is None or str(val).strip() == "":
        return True, None
    try:
        f = float(str(val).strip())
        if not math.isfinite(f):
            return False, None
        return True, f
    except Exception:
        return False, None


def _parse_bool_opt(val: Any) -> Optional[bool]:
    if val is None or str(val).strip() == "":
        return None
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


async def load_ward_months_async(csv_path: str, database_url: Optional[str] = None) -> Dict[str, int]:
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

            with open(path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    ok_wid, wid = _parse_int_nonneg(row.get("ward_id"))
                    ok_yr, yr = _parse_int_nonneg(row.get("year"))
                    ok_mo, mo = _parse_int_nonneg(row.get("month"))
                    if not (ok_wid and wid in valid_ward_ids):
                        rejected += 1
                        continue
                    if not (ok_yr and yr is not None and 2025 <= yr <= 2100):
                        # Strictly refuse to change or insert any 2023 or 2024 row
                        rejected += 1
                        continue
                    if not (ok_mo and mo is not None and 1 <= mo <= 12):
                        rejected += 1
                        continue

                    ok_tot, tot = _parse_int_nonneg(row.get("total_complaints"))
                    ok_garb, garb = _parse_int_nonneg(row.get("garbage_complaints"))
                    ok_prev, prev_garb = _parse_int_nonneg(row.get("garbage_complaints_prev_month"))
                    ok_next, next_garb = _parse_int_nonneg(row.get("garbage_complaints_next_month"))
                    if not (ok_tot and tot is not None and ok_garb and garb is not None and ok_prev and ok_next):
                        rejected += 1
                        continue

                    ok_res, res_rate = _parse_float_opt(row.get("resolution_rate"))
                    ok_avg3, avg_3mo = _parse_float_opt(row.get("garbage_complaints_3mo_avg"))
                    ok_rain, rain = _parse_float_opt(row.get("monthly_rainfall_mm"))
                    ok_temp, temp = _parse_float_opt(row.get("monthly_avg_temp_c"))
                    ok_popd, pop_d = _parse_float_opt(row.get("population_density"))
                    ok_roadd, road_d = _parse_float_opt(row.get("road_density_km_per_km2"))
                    ok_poid, poi_d = _parse_float_opt(row.get("commercial_poi_density_per_km2"))
                    ok_wfd, wf_d = _parse_float_opt(row.get("waste_facility_density_per_km2"))
                    ok_ndvi, ndvi = _parse_float_opt(row.get("ndvi_mean"))
                    ok_ndbi, ndbi = _parse_float_opt(row.get("ndbi_mean"))
                    ok_b1, b1 = _parse_int_nonneg(row.get("is_blackspot_next_month"))
                    ok_b2, b2 = _parse_int_nonneg(row.get("is_blackspot_next_month_v2"))

                    if not all([ok_res, ok_avg3, ok_rain, ok_temp, ok_popd, ok_roadd, ok_poid, ok_wfd, ok_ndvi, ok_ndbi, ok_b1, ok_b2]):
                        rejected += 1
                        continue

                    dq_flag = _parse_bool_opt(row.get("data_quality_flag"))
                    dq_note_raw = row.get("data_quality_note")
                    dq_note = dq_note_raw.strip() if dq_note_raw and dq_note_raw.strip() != "" else None

                    valid_rows.append({
                        "ward_id": wid,
                        "year": yr,
                        "month": mo,
                        "total_complaints": tot,
                        "garbage_complaints": garb,
                        "resolution_rate": res_rate,
                        "garbage_complaints_prev_month": prev_garb,
                        "garbage_complaints_3mo_avg": avg_3mo,
                        "monthly_rainfall_mm": rain,
                        "monthly_avg_temp_c": temp,
                        "population_density": pop_d,
                        "road_density_km_per_km2": road_d,
                        "commercial_poi_density_per_km2": poi_d,
                        "waste_facility_density_per_km2": wf_d,
                        "ndvi_mean": ndvi,
                        "ndbi_mean": ndbi,
                        "garbage_complaints_next_month": next_garb,
                        "is_blackspot_next_month": b1,
                        "is_blackspot_next_month_v2": b2,
                        "momentum_pct": None,
                        "backlog_trend": None,
                        "data_quality_flag": dq_flag,
                        "data_quality_note": dq_note,
                    })

            if valid_rows:
                upsert_sql = text("""
                    INSERT INTO ward_monthly_features (
                        ward_id, year, month, total_complaints, garbage_complaints,
                        resolution_rate, garbage_complaints_prev_month, garbage_complaints_3mo_avg,
                        monthly_rainfall_mm, monthly_avg_temp_c, population_density,
                        road_density_km_per_km2, commercial_poi_density_per_km2,
                        waste_facility_density_per_km2, ndvi_mean, ndbi_mean,
                        garbage_complaints_next_month, is_blackspot_next_month,
                        is_blackspot_next_month_v2, momentum_pct, backlog_trend,
                        data_quality_flag, data_quality_note
                    ) VALUES (
                        :ward_id, :year, :month, :total_complaints, :garbage_complaints,
                        :resolution_rate, :garbage_complaints_prev_month, :garbage_complaints_3mo_avg,
                        :monthly_rainfall_mm, :monthly_avg_temp_c, :population_density,
                        :road_density_km_per_km2, :commercial_poi_density_per_km2,
                        :waste_facility_density_per_km2, :ndvi_mean, :ndbi_mean,
                        :garbage_complaints_next_month, :is_blackspot_next_month,
                        :is_blackspot_next_month_v2, :momentum_pct, :backlog_trend,
                        :data_quality_flag, :data_quality_note
                    )
                    ON CONFLICT (ward_id, year, month) DO UPDATE SET
                        total_complaints = EXCLUDED.total_complaints,
                        garbage_complaints = EXCLUDED.garbage_complaints,
                        resolution_rate = EXCLUDED.resolution_rate,
                        garbage_complaints_prev_month = EXCLUDED.garbage_complaints_prev_month,
                        garbage_complaints_3mo_avg = EXCLUDED.garbage_complaints_3mo_avg,
                        monthly_rainfall_mm = EXCLUDED.monthly_rainfall_mm,
                        monthly_avg_temp_c = EXCLUDED.monthly_avg_temp_c,
                        population_density = EXCLUDED.population_density,
                        road_density_km_per_km2 = EXCLUDED.road_density_km_per_km2,
                        commercial_poi_density_per_km2 = EXCLUDED.commercial_poi_density_per_km2,
                        waste_facility_density_per_km2 = EXCLUDED.waste_facility_density_per_km2,
                        ndvi_mean = EXCLUDED.ndvi_mean,
                        ndbi_mean = EXCLUDED.ndbi_mean,
                        garbage_complaints_next_month = EXCLUDED.garbage_complaints_next_month,
                        is_blackspot_next_month = EXCLUDED.is_blackspot_next_month,
                        is_blackspot_next_month_v2 = EXCLUDED.is_blackspot_next_month_v2,
                        data_quality_flag = EXCLUDED.data_quality_flag,
                        data_quality_note = EXCLUDED.data_quality_note
                    WHERE ward_monthly_features.year >= 2025
                    RETURNING (xmax = 0) AS is_insert
                """)
                for r in valid_rows:
                    res = await conn.execute(upsert_sql, r)
                    flag_row = res.fetchone()
                    if flag_row and flag_row[0]:
                        inserted += 1
                    else:
                        updated += 1

                # Deterministic momentum_pct (migration 018) for year >= 2025 only
                await conn.execute(text("""
                    UPDATE ward_monthly_features
                    SET momentum_pct = (garbage_complaints - garbage_complaints_3mo_avg)
                                       / GREATEST(garbage_complaints_3mo_avg, 5.0)
                    WHERE year >= 2025
                      AND garbage_complaints_3mo_avg IS NOT NULL
                """))

                # Deterministic backlog_trend (migration 015) for year >= 2025 only
                await conn.execute(text("""
                    WITH lagged AS (
                        SELECT
                            id,
                            year,
                            total_complaints,
                            LAG(total_complaints, 1) OVER (PARTITION BY ward_id ORDER BY year, month) AS prev_total,
                            resolution_rate - LAG(resolution_rate, 1) OVER (PARTITION BY ward_id ORDER BY year, month) AS b_trend
                        FROM ward_monthly_features
                    )
                    UPDATE ward_monthly_features wmf
                    SET backlog_trend = CASE
                        WHEN lagged.prev_total IS NULL THEN NULL
                        WHEN lagged.total_complaints < 10 THEN NULL
                        WHEN lagged.prev_total < 10 THEN NULL
                        ELSE lagged.b_trend
                    END
                    FROM lagged
                    WHERE wmf.id = lagged.id
                      AND wmf.year >= 2025
                """))
    finally:
        await engine.dispose()

    return {"inserted": inserted, "updated": updated, "rejected": rejected}
