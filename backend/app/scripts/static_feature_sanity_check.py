"""Part 1: Check static features (road density, NDVI, NDBI) against census data (report only)."""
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


def parse_census_static(csv_text: str) -> Dict[int, Dict[str, Any]]:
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
        area_km2 = float(str(row["Area (sq km)"]).replace(",", "").strip())
        road_km = float(str(row["Road Length (kms)"]).replace(",", "").strip())
        park_m2 = float(str(row["Park area (sq m)"]).replace(",", "").strip())
        lake_m2 = float(str(row["Lake area (sq m)"]).replace(",", "").strip())
        by_no[wno] = {
            "ward_no": wno,
            "area_km2": area_km2,
            "census_road_density": road_km / area_km2 if area_km2 > 0 else np.nan,
            "census_green_share": (park_m2 + lake_m2) / (area_km2 * 1_000_000.0) if area_km2 > 0 else np.nan,
        }
    return by_no


async def run_sanity_check(csv_text: str, database_url: str = None) -> str:
    census = parse_census_static(csv_text)
    db_url = database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    eng = create_async_engine(db_url, echo=False)
    try:
        async with eng.connect() as conn:
            res = await conn.execute(text("""
                SELECT
                    w.id AS ward_id,
                    w.ward_no,
                    ST_Y(ST_Centroid(w.boundary)) AS lat,
                    wf.road_density_km_per_km2,
                    wf.ndvi_mean,
                    wf.ndbi_mean
                FROM ward w
                JOIN ward_features wf ON w.id = wf.ward_id
                ORDER BY w.id ASC
            """))
            rows = res.fetchall()
    finally:
        await eng.dispose()

    lats: List[float] = []
    db_road: List[float] = []
    c_road: List[float] = []
    db_ndvi: List[float] = []
    db_ndbi: List[float] = []
    c_green: List[float] = []

    for r in rows:
        wno = int(r[1]) if r[1] is not None else int(r[0])
        c = census[wno]
        lats.append(float(r[2]))
        db_road.append(float(r[3]))
        c_road.append(float(c["census_road_density"]))
        db_ndvi.append(float(r[4]))
        db_ndbi.append(float(r[5]))
        c_green.append(float(c["census_green_share"]))

    db_road_arr = np.array(db_road, dtype=float)
    c_road_arr = np.array(c_road, dtype=float)
    lat_arr = np.array(lats, dtype=float)
    road_ratio = db_road_arr / c_road_arr

    rho_road = float(spearmanr(db_road_arr, c_road_arr).statistic)
    med_road_ratio = float(np.median(road_ratio))
    road_lt_05 = int(np.sum(road_ratio < 0.5))
    road_gt_20 = int(np.sum(road_ratio > 2.0))
    rho_road_ratio_lat = float(spearmanr(road_ratio, lat_arr).statistic)

    rho_ndvi_green = float(spearmanr(db_ndvi, c_green).statistic)
    rho_ndbi_green = float(spearmanr(db_ndbi, c_green).statistic)

    lines = [
        "1. Road density (ward_features.road_density_km_per_km2 vs census Road Length / Area):",
        "  db_unit: km / km^2 (from build_ward_features.py: total_road_len_m / 1000.0 divided by ST_Area(boundary::geography) / 1e6; ingest_roads.py loads OSM network_type='drive')",
        "  census_unit: km / km^2 (Road Length (kms) / Area (sq km))",
        f"  wards_matched: {len(rows)}",
        f"  spearman_db_road_density_vs_census: {rho_road:.6f}",
        f"  median_db_over_census_road_density: {med_road_ratio:.6f}",
        f"  road_density_ratio_below_0_5: {road_lt_05}",
        f"  road_density_ratio_above_2_0: {road_gt_20}",
        f"  spearman_road_density_ratio_vs_latitude: {rho_road_ratio_lat:.6f}",
        "",
        "2. Greenness (NDVI & NDBI vs census (Park area + Lake area) / (Area * 1,000,000)):",
        f"  spearman_ndvi_mean_vs_census_green_share: {rho_ndvi_green:.6f}",
        f"  spearman_ndbi_mean_vs_census_green_share: {rho_ndbi_green:.6f}",
        "",
        "3. Raster / zonal extraction provenance (NDVI, NDBI, population_density):",
        "  - NDVI & NDBI:",
        "      script: backend/app/scripts/ingest_ndvi_ndbi.py (plus build_ward_features.py copy)",
        "      method: Sentinel-2 L2A bands B04/B08/B11 fetched from Copernicus Data Space Process API (1500x1500 FLOAT32 GeoTIFF over bbox [77.4101, 12.7840, 77.8341, 13.1937] in EPSG:4326); rasterstats.zonal_stats([geom], ..., stats=['mean'], all_touched=True) polygon mean over touching pixels in EPSG:4326 (no reprojection)",
        "      raster_on_disk: No (fetched into memory BytesIO; not saved under backend/data/)",
        "  - population_density:",
        "      script: backend/app/scripts/ingest_population.py (ingest_population_unadj) -> build_ward_features.py",
        "      method: rasterstats.zonal_stats([geom], cropped_array, affine=win_transform, stats=['mean'], nodata=nodata_val, all_touched=True) polygon mean over ~1 km pixels cropped via rasterio.windows.from_bounds in native EPSG:4326 raster CRS, multiplied by geodesic area (ST_Area(boundary::geography)/1e6)",
        "      raster_on_disk: No (backend/data/ind_pd_2020_1km_UNadj.tif is not present on disk)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(asyncio.run(run_sanity_check(sys.stdin.read())), end="")
