"""Part A diagnostic: compare area, WorldPop population_density, and join keys against 2011 census."""
import asyncio
import csv
import io
import os
import sys
from typing import Any, Dict, List

import numpy as np
from scipy.stats import spearmanr
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

DEFAULT_DATABASE_URL = "postgresql+asyncpg://wastescope:wastescope@localhost:5432/wastescope"
SPOT_WARDS = [1, 2, 3, 50, 81, 85, 100, 149, 176, 198]


def parse_census_rows(csv_text: str) -> Dict[int, Dict[str, Any]]:
    by_no: Dict[int, Dict[str, Any]] = {}
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    for row in reader:
        raw_no = str(row.get("Ward_No", "") or "").strip()
        if not raw_no:
            continue
        try:
            wno = int(float(raw_no))
        except ValueError:
            continue
        pop = int(round(float(str(row["Population (2011)"]).replace(",", "").strip())))
        area = float(str(row["Area (sq km)"]).replace(",", "").strip())
        cdens = float(str(row["Population density 2011 (persons / sq km)"]).replace(",", "").strip())
        by_no[wno] = {
            "ward_no": wno,
            "ward_name_csv": str(row.get("Ward Name", "") or "").strip(),
            "census_pop": pop,
            "census_area_km2": area,
            "census_density": cdens,
        }
    return by_no


async def run_diagnostic(csv_text: str, database_url: str = None) -> str:
    census = parse_census_rows(csv_text)
    db_url = database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    eng = create_async_engine(db_url, echo=False)
    try:
        async with eng.connect() as conn:
            res = await conn.execute(text("""
                SELECT
                    w.id AS ward_id,
                    w.ward_no,
                    w.ward_name,
                    w.population AS ward_population,
                    w.area_sq_km AS ward_area_sq_km,
                    ST_Area(ST_Transform(w.boundary, 32643)) / 1000000.0 AS poly_area_km2_32643,
                    wf.population_density AS wf_density,
                    wf.population AS wf_population,
                    wf.area_km2 AS wf_area_km2
                FROM ward w
                LEFT JOIN ward_features wf ON w.id = wf.ward_id
                ORDER BY w.id ASC
            """))
            rows = res.fetchall()
    finally:
        await eng.dispose()

    poly_areas: List[float] = []
    census_areas: List[float] = []
    wf_densities: List[float] = []
    census_densities: List[float] = []
    census_pops: List[float] = []
    spot_lines: List[str] = []

    for r in rows:
        wid = int(r[0])
        wno = int(r[1]) if r[1] is not None else wid
        wname = str(r[2])
        poly_a = float(r[5])
        wf_d = float(r[6]) if r[6] is not None else np.nan
        c = census[wno]

        poly_areas.append(poly_a)
        census_areas.append(c["census_area_km2"])
        wf_densities.append(wf_d)
        census_densities.append(c["census_density"])
        census_pops.append(float(c["census_pop"]))

        if wid in SPOT_WARDS:
            spot_lines.append(
                f"ward_id={wid}, ward_no={wno}, ward_name={wname}, "
                f"db_population_density={wf_d:.2f}, census_density={c['census_density']:.2f}, "
                f"poly_area_km2={poly_a:.4f}, census_area_km2={c['census_area_km2']:.2f}"
            )

    poly_arr = np.array(poly_areas, dtype=float)
    c_area_arr = np.array(census_areas, dtype=float)
    area_ratios = poly_arr / c_area_arr

    wf_d_arr = np.array(wf_densities, dtype=float)
    c_d_arr = np.array(census_densities, dtype=float)
    dens_ratios = wf_d_arr / c_d_arr
    c_pop_arr = np.array(census_pops, dtype=float)

    rho_area = float(spearmanr(poly_arr, c_area_arr).statistic)
    rho_dens = float(spearmanr(wf_d_arr, c_d_arr).statistic)
    rho_dens_cpop = float(spearmanr(wf_d_arr, c_pop_arr).statistic)

    out_lines = [
        "1. Area check (polygon EPSG:32643 km^2 vs census Area (sq km)):",
        f"  spearman_poly_area_vs_census_area: {rho_area:.6f}",
        f"  median_poly_over_census_area: {float(np.median(area_ratios)):.6f}",
        f"  area_ratio_below_0_5: {int(np.sum(area_ratios < 0.5))}",
        f"  area_ratio_above_2_0: {int(np.sum(area_ratios > 2.0))}",
        "",
        "2. Density check (ward_features.population_density vs census Population density 2011):",
        f"  spearman_wf_density_vs_census_density: {rho_dens:.6f}",
        f"  median_wf_over_census_density: {float(np.median(dens_ratios)):.6f}",
        f"  density_ratio_below_0_5: {int(np.sum(dens_ratios < 0.5))}",
        f"  density_ratio_above_2_0: {int(np.sum(dens_ratios > 2.0))}",
        f"  spearman_wf_density_vs_census_population: {rho_dens_cpop:.6f}",
        "",
        "3. Join check (spotlight wards: 1, 2, 3, 50, 81, 85, 100, 149, 176, 198):",
        *[f"  {ln}" for ln in spot_lines],
        "  ward_features_key: ward_features.ward_id -> ward.id (foreign key)",
        "  join_consistency: build_ward_features.py joins ward.id -> ward_features.ward_id (and sets population_density = COALESCE(w.population, 0) / (ST_Area(w.boundary::geography)/1e6)); adjusted_ranking_service.py joins LEFT JOIN ward_features wf ON w.id = wf.ward_id (same key).",
        "",
        "4. How population_density was computed:",
        "  - Ingestion script: backend/app/scripts/ingest_population.py (ingest_population_unadj) -> populates ward.population and ward.area_sq_km; backend/app/scripts/build_ward_features.py copies w.population / area_km2 into ward_features.population_density.",
        "  - Raster file path: backend/data/ind_pd_2020_1km_UNadj.tif (HDX UN-adjusted 2020 India population density raster).",
        "  - Method: rasterstats.zonal_stats([geom], cropped_array, affine=win_transform, stats=['mean'], nodata=nodata_val, all_touched=True) — mean density over all raster cells touching each ward polygon, multiplied by geodesic ward area (ST_Area(boundary::geography)/1e6).",
        "  - Resolution: pixel resolution ~1 km (degrees in cropped window, ~0.008333 deg).",
    ]
    return "\n".join(out_lines) + "\n"


if __name__ == "__main__":
    data = sys.stdin.read()
    print(asyncio.run(run_diagnostic(data)), end="")
