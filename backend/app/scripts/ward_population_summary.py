"""Compute estimated ward population from ward_features.population_density and EPSG:32643 polygon area."""
import asyncio
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

DEFAULT_DATABASE_URL = "postgresql+asyncpg://wastescope:wastescope@localhost:5432/wastescope"
MIN_CITY_POP = 5_000_000.0
MAX_CITY_POP = 20_000_000.0


async def compute_population_summary_async(database_url: str = None) -> Dict[str, Any]:
    db_url = database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    eng = create_async_engine(db_url, echo=False)
    try:
        async with eng.connect() as conn:
            res = await conn.execute(text("""
                SELECT
                    w.id AS ward_id,
                    w.ward_name,
                    wf.population_density,
                    ST_Area(ST_Transform(w.boundary, 32643)) / 1000000.0 AS area_km2_32643
                FROM ward w
                LEFT JOIN ward_features wf ON w.id = wf.ward_id
                ORDER BY w.id ASC
            """))
            rows = res.fetchall()
    finally:
        await eng.dispose()

    pops: List[float] = []
    missing_density = 0
    for r in rows:
        dens = r[2]
        area = float(r[3]) if r[3] is not None else 0.0
        if dens is None or (isinstance(dens, float) and np.isnan(dens)):
            missing_density += 1
        else:
            pops.append(float(dens) * area)

    city_total = float(sum(pops))
    if city_total < MIN_CITY_POP or city_total > MAX_CITY_POP:
        raise RuntimeError(
            f"Population unit guard triggered: city_total={city_total:,.2f} outside "
            f"[{MIN_CITY_POP:,.0f}, {MAX_CITY_POP:,.0f}]."
        )

    min_pop = float(min(pops)) if pops else 0.0
    median_pop = float(np.median(pops)) if pops else 0.0
    max_pop = float(max(pops)) if pops else 0.0

    text_lines = [
        "density_table: ward_features",
        "density_column: population_density",
        "density_unit: people / km^2",
        "density_source: WorldPop UN-adjusted 2020 1km population density raster for India (ind_pd_2020_1km_unadj.tif via HDX)",
        "polygon_table: ward",
        "polygon_column: boundary (EPSG:4326 transformed to EPSG:32643 UTM zone 43N for area)",
        f"total_wards: {len(rows)}",
        f"missing_density_wards: {missing_density}",
        f"city_total_population: {city_total:.2f}",
        f"min_ward_population: {min_pop:.2f}",
        f"median_ward_population: {median_pop:.2f}",
        f"max_ward_population: {max_pop:.2f}",
    ]
    return {
        "total_wards": len(rows),
        "missing_density_wards": missing_density,
        "city_total_population": city_total,
        "min_ward_population": min_pop,
        "median_ward_population": median_pop,
        "max_ward_population": max_pop,
        "text": "\n".join(text_lines) + "\n",
    }


if __name__ == "__main__":
    print(asyncio.run(compute_population_summary_async())["text"], end="")
