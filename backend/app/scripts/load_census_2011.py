"""Idempotent loader for 2011 Census ward population into ward_census_2011.

Reads strictly as plain CSV data by Ward_No, ignores any blank/non-numeric row
(such as the bottom Total summary row), and stores only ward_id, ward_no,
population_2011, area_sqkm, and the fixed source attribution text.
"""
import asyncio
import csv
import io
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

DEFAULT_DATABASE_URL = "postgresql+asyncpg://wastescope:wastescope@localhost:5432/wastescope"
CENSUS_SOURCE_TEXT = "OpenCity BBMP Ward-wise Public Goods (Census 2011); licence not verified"


def parse_census_csv_text(csv_text: str) -> List[Dict[str, Any]]:
    """Parse OpenCity BBMP CSV text, ignoring non-ward rows such as Total."""
    records: List[Dict[str, Any]] = []
    seen_ward_nos = set()
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    for row in reader:
        raw_no = str(row.get("Ward_No", "") or "").strip()
        if not raw_no:
            continue
        try:
            wno = int(float(raw_no))
        except ValueError:
            continue
        if wno in seen_ward_nos:
            continue
        raw_pop = str(row.get("Population (2011)", "") or "").replace(",", "").strip()
        if not raw_pop:
            continue
        pop_val = int(round(float(raw_pop)))

        raw_area = str(row.get("Area (sq km)", "") or "").replace(",", "").strip()
        area_val = float(raw_area) if raw_area else None

        seen_ward_nos.add(wno)
        records.append({
            "ward_no": wno,
            "population_2011": pop_val,
            "area_sqkm": area_val,
            "source": CENSUS_SOURCE_TEXT,
        })
    return records


async def load_census_2011_from_text_async(
    csv_text: str,
    database_url: str = None,
) -> Dict[str, Any]:
    records = parse_census_csv_text(csv_text)
    db_url = database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    eng = create_async_engine(db_url, echo=False)
    try:
        async with eng.begin() as conn:
            w_res = await conn.execute(text("SELECT id, ward_no FROM ward ORDER BY id ASC"))
            ward_no_to_id = {int(r[1]): int(r[0]) for r in w_res.fetchall() if r[1] is not None}

            matched = []
            for rec in records:
                wid = ward_no_to_id.get(rec["ward_no"])
                if wid is None:
                    continue
                matched.append({
                    "ward_id": wid,
                    "ward_no": rec["ward_no"],
                    "population_2011": rec["population_2011"],
                    "area_sqkm": rec["area_sqkm"],
                    "source": CENSUS_SOURCE_TEXT,
                })

            if matched:
                await conn.execute(text("""
                    INSERT INTO ward_census_2011 (ward_id, ward_no, population_2011, area_sqkm, source)
                    VALUES (:ward_id, :ward_no, :population_2011, :area_sqkm, :source)
                    ON CONFLICT (ward_id) DO UPDATE SET
                        ward_no = EXCLUDED.ward_no,
                        population_2011 = EXCLUDED.population_2011,
                        area_sqkm = EXCLUDED.area_sqkm,
                        source = EXCLUDED.source
                """), matched)

            tot_res = await conn.execute(text("SELECT COUNT(*), COALESCE(SUM(population_2011), 0) FROM ward_census_2011"))
            row_count, pop_sum = tot_res.fetchone()
    finally:
        await eng.dispose()

    return {"row_count": int(row_count), "population_sum": int(pop_sum)}


async def load_census_2011_async(
    csv_path: str | Path,
    database_url: str = None,
) -> Dict[str, Any]:
    if str(csv_path) == "-":
        csv_text = sys.stdin.read()
    else:
        csv_text = Path(csv_path).read_text(encoding="utf-8-sig")
    return await load_census_2011_from_text_async(csv_text, database_url=database_url)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "-"
    summary = asyncio.run(load_census_2011_async(arg))
    print(f"row_count={summary['row_count']}, population_sum={summary['population_sum']}")
