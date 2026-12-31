import asyncio
import json
import logging
import sys
import time
import urllib.request
from pathlib import Path

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import rasterio
from rasterio.windows import from_bounds, transform as window_transform_fn
from rasterstats import zonal_stats
from shapely.geometry import shape
from sqlalchemy import text
from app.db.session import AsyncSessionLocal

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# HDX direct download URL for UN-adjusted 2020 1km population density for India
# Note: UN-adjusted version is a better calibration matching official UN population totals.
HDX_DOWNLOAD_URL = "https://data.humdata.org/dataset/fb4f6952-3a04-4be7-a74f-489d5197fb74/resource/c91c2a60-9e08-4949-9c5f-4f9de480ec83/download/ind_pd_2020_1km_unadj.tif"

def download_raster(tif_path: Path, timeout_seconds: int = 300):
    tif_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"STEP 1 & 2: Connecting to HDX URL: {HDX_DOWNLOAD_URL}")
    req = urllib.request.Request(HDX_DOWNLOAD_URL, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            content_length = resp.headers.get('Content-Length')
            if content_length:
                total_bytes = int(content_length)
                total_mb = total_bytes / (1024 * 1024)
                logger.info(f"STEP 1: Download started! Content-Length: {total_bytes:,} bytes ({total_mb:.2f} MB)")
            else:
                total_bytes = None
                logger.info("STEP 1: Download started! Content-Length header not provided by server.")
                
            downloaded = 0
            chunk_size = 64 * 1024  # 64 KB chunks
            
            with open(tif_path, "wb") as f:
                while True:
                    elapsed = time.time() - t0
                    if elapsed > timeout_seconds:
                        transfer_rate_kbps = (downloaded / 1024) / elapsed if elapsed > 0 else 0
                        logger.error(f"STEP 3: Download incomplete after {elapsed:.1f} seconds! Downloaded: {downloaded / (1024*1024):.2f} MB. Transfer rate: {transfer_rate_kbps:.2f} KB/s ({transfer_rate_kbps/1024:.3f} MB/s).")
                        return False, downloaded, elapsed, total_bytes
                        
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    
                    # Log progress every 2 MB
                    if downloaded % (2 * 1024 * 1024) < chunk_size:
                        mb_dl = downloaded / (1024 * 1024)
                        rate_kbps = (downloaded / 1024) / max(elapsed, 0.1)
                        if total_bytes:
                            pct = (downloaded / total_bytes) * 100
                            logger.info(f"Progress: {mb_dl:.2f}/{total_mb:.2f} MB ({pct:.1f}%) - Speed: {rate_kbps:.2f} KB/s ({rate_kbps/1024:.3f} MB/s)")
                        else:
                            logger.info(f"Progress: {mb_dl:.2f} MB downloaded - Speed: {rate_kbps:.2f} KB/s")

            t1 = time.time()
            duration = t1 - t0
            transfer_rate_kbps = (downloaded / 1024) / max(duration, 0.1)
            logger.info(f"STEP 2 SUCCESS: Downloaded {downloaded / (1024*1024):.2f} MB in {duration:.2f} seconds. Average Speed: {transfer_rate_kbps:.2f} KB/s ({transfer_rate_kbps/1024:.3f} MB/s).")
            return True, downloaded, duration, total_bytes

    except Exception as e:
        elapsed = time.time() - t0
        logger.error(f"Download failed with exception after {elapsed:.1f}s: {e}")
        return False, 0, elapsed, None

async def ingest_population_unadj():
    base_dir = Path(__file__).resolve().parent.parent.parent
    tif_path = base_dir / "data" / "ind_pd_2020_1km_UNadj.tif"

    success, downloaded_bytes, duration, total_bytes = download_raster(tif_path, timeout_seconds=300)
    
    if not success:
        rate_kbps = (downloaded_bytes / 1024) / max(duration, 0.1)
        print(f"\n--- STEP 3 THROTTLING REPORT ---")
        print(f"Status           : FAILED / TIMED OUT (5 minute limit reached)")
        print(f"Bytes Downloaded : {downloaded_bytes:,} / {total_bytes if total_bytes else 'Unknown'}")
        print(f"Elapsed Time     : {duration:.2f} seconds")
        print(f"Transfer Rate    : {rate_kbps:.2f} KB/s ({rate_kbps/1024:.3f} MB/s)")
        print("----------------------------------\n")
        return

    # STEP 4: Zonal statistics using UN-adjusted population density (people / km²)
    # Bounding box: [77.4601, 12.8340, 77.7841, 13.1437] + 0.05 deg buffer
    minx, miny, maxx, maxy = 77.4601 - 0.05, 12.8340 - 0.05, 77.7841 + 0.05, 13.1437 + 0.05
    logger.info(f"STEP 4: Processing UN-adjusted raster cropped to Bengaluru bounds [{minx:.4f}, {miny:.4f}, {maxx:.4f}, {maxy:.4f}]...")

    with rasterio.open(tif_path) as src:
        win = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
        win_transform = window_transform_fn(win, src.transform)
        cropped_array = src.read(1, window=win)
        nodata_val = src.nodata

    logger.info(f"Cropped Window Shape (height, width): {cropped_array.shape}")
    logger.info(f"Pixel Resolution: {win_transform.a:.6f} x {abs(win_transform.e):.6f} deg (~1km)")

    # Fetch ward polygons and geodesic areas from database
    async with AsyncSessionLocal() as session:
        res = await session.execute(text("""
            SELECT id, ward_name, ST_AsGeoJSON(boundary), ST_Area(boundary::geography) / 1000000.0 as area_km2 
            FROM ward 
            ORDER BY id;
        """))
        ward_rows = res.fetchall()

    logger.info(f"Fetched {len(ward_rows)} ward polygons with calculated geodesic areas.")

    ward_updates = []
    total_estimated_pop = 0

    for wid, wname, geojson_str, area_km2 in ward_rows:
        geom = shape(json.loads(geojson_str))
        
        # Zonal statistics: mean density (people / km²)
        # Use all_touched=True so small ward polygons still pick up raster cell density values
        stats = zonal_stats(
            [geom],
            cropped_array,
            affine=win_transform,
            stats=['mean'],
            nodata=nodata_val,
            all_touched=True
        )
        mean_density = stats[0]['mean']
        
        if mean_density is None or np.isnan(mean_density):
            mean_density = 0.0
            
        # Population count estimate = mean_density (people/km²) * ward area (km²)
        estimated_pop = int(round(mean_density * area_km2))
        total_estimated_pop += estimated_pop
        
        ward_updates.append({
            "id": wid,
            "ward_name": wname,
            "area_sq_km": round(area_km2, 4),
            "population": estimated_pop,
            "population_year": 2020
        })

    logger.info(f"Computed UN-adjusted density estimates for {len(ward_updates)} wards. Total estimated population: {total_estimated_pop:,}")
    logger.info("Updating database (ward.population and ward.area_sq_km)...")

    async with AsyncSessionLocal() as session:
        for wu in ward_updates:
            await session.execute(
                text("""
                    UPDATE ward 
                    SET population = :pop, 
                        population_year = :year,
                        area_sq_km = :area
                    WHERE id = :wid;
                """),
                {"pop": wu["population"], "year": wu["population_year"], "area": wu["area_sq_km"], "wid": wu["id"]}
            )
        await session.commit()

    logger.info("Database updated successfully with UN-adjusted density population estimates.")

    # STEP 5: Verification Queries
    logger.info("\n--- STEP 5: VERIFICATION QUERIES ---")
    async with AsyncSessionLocal() as session:
        q1 = await session.execute(text("SELECT count(*) FROM ward WHERE population IS NOT NULL;"))
        count_non_null = q1.scalar()
        print(f"\nQuery 1: SELECT count(*) FROM ward WHERE population IS NOT NULL;\nResult: {count_non_null}")

        q2 = await session.execute(text("SELECT sum(population) FROM ward;"))
        total_pop = q2.scalar()
        print(f"\nQuery 2: SELECT sum(population) FROM ward;\nResult: {total_pop} (Total Population Across 198 Wards)")

        q3 = await session.execute(text("SELECT ward_name, population FROM ward ORDER BY population DESC LIMIT 5;"))
        print("\nQuery 3: SELECT ward_name, population FROM ward ORDER BY population DESC LIMIT 5;\nResult:")
        for r in q3.fetchall():
            print(f"  {r[0]}: {r[1]:,}")

        q4 = await session.execute(text("SELECT ward_name, population FROM ward ORDER BY population ASC LIMIT 5;"))
        print("\nQuery 4: SELECT ward_name, population FROM ward ORDER BY population ASC LIMIT 5;\nResult:")
        for r in q4.fetchall():
            print(f"  {r[0]}: {r[1]:,}")

if __name__ == "__main__":
    asyncio.run(ingest_population_unadj())
