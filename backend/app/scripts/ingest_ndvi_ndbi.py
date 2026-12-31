import asyncio
import json
import logging
import os
import sys
import time
import urllib.parse
import urllib.request
from io import BytesIO
from pathlib import Path

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import argparse
import numpy as np
from shapely.geometry import shape
from sqlalchemy import text
from app.core.config import settings
from app.db.session import AsyncSessionLocal

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

COPERNICUS_TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_CATALOG_URL = "https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search"
CDSE_PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"

def get_auth_token():
    client_id = os.getenv("COPERNICUS_CLIENT_ID") or os.getenv("SENTINELHUB_CLIENT_ID")
    client_secret = os.getenv("COPERNICUS_CLIENT_SECRET") or os.getenv("SENTINELHUB_CLIENT_SECRET")

    if not client_id or not client_secret:
        raise ValueError("Missing COPERNICUS_CLIENT_ID or COPERNICUS_CLIENT_SECRET environment variables!")

    data = urllib.parse.urlencode({
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret
    }).encode("utf-8")

    req = urllib.request.Request(
        COPERNICUS_TOKEN_URL,
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"}
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            token = res.get("access_token")
            if token:
                logger.info("STEP 2: Authentication Succeeded: YES")
                return token
            else:
                logger.error("STEP 2: Authentication Succeeded: NO (No access token in response)")
                return None
    except Exception as e:
        logger.error(f"STEP 2: Authentication Succeeded: NO ({e})")
        return None

def query_least_cloudy_scene(access_token, bbox=[77.4101, 12.7840, 77.8341, 13.1937]):
    logger.info("STEP 3: Querying Sentinel-2 L2A catalog for 2023-2024 study period...")
    payload = {
        "bbox": bbox,
        "datetime": "2023-01-01T00:00:00Z/2024-12-31T23:59:59Z",
        "collections": ["sentinel-2-l2a"],
        "limit": 100
    }

    req = urllib.request.Request(
        CDSE_CATALOG_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {access_token}"
        }
    )

    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        features = res.get("features", [])

    if not features:
        raise ValueError("No Sentinel-2 L2A scenes found for the specified study period and bbox!")

    # Sort by cloud cover percentage
    sorted_scenes = sorted(features, key=lambda f: f.get("properties", {}).get("eo:cloud_cover", 100.0))
    best_scene = sorted_scenes[0]
    props = best_scene.get("properties", {})
    scene_datetime = props.get("datetime")
    cloud_cover = props.get("eo:cloud_cover")
    scene_id = best_scene.get("id")

    scene_date = scene_datetime.split("T")[0] if scene_datetime else "Unknown"

    print(f"\n--- STEP 3: LEAST CLOUDY SENTINEL-2 SCENE REPORT ---")
    print(f"Scene Date      : {scene_date} ({scene_datetime})")
    print(f"Cloud Cover     : {cloud_cover:.2f}%")
    print(f"Scene ID        : {scene_id}")
    print(f"Total Scenes    : {len(features)} available in 2023-2024")
    print("----------------------------------------------------\n")

    return best_scene, scene_date, cloud_cover

def fetch_ndvi_ndbi_raster(access_token, scene_date, bbox=[77.4101, 12.7840, 77.8341, 13.1937]):
    logger.info(f"STEP 4: Requesting NDVI and NDBI rasters from Process API for scene date {scene_date}...")
    
    evalscript = """//VERSION=3
function setup() {
  return {
    input: ["B04", "B08", "B11"],
    output: { bands: 2, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(sample) {
  let ndvi = (sample.B08 - sample.B04) / (sample.B08 + sample.B04 + 0.000001);
  let ndbi = (sample.B11 - sample.B08) / (sample.B11 + sample.B08 + 0.000001);
  return [ndvi, ndbi];
}
"""

    payload = {
        "input": {
            "bounds": {
                "bbox": bbox,
                "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"}
            },
            "data": [{
                "type": "sentinel-2-l2a",
                "dataFilter": {
                    "timeRange": {
                        "from": f"{scene_date}T00:00:00Z",
                        "to": f"{scene_date}T23:59:59Z"
                    },
                    "maxCloudCoverage": 15
                }
            }]
        },
        "output": {
            "width": 1500,
            "height": 1500,
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]
        },
        "evalscript": evalscript
    }

    req = urllib.request.Request(
        CDSE_PROCESS_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {access_token}"
        }
    )

    with urllib.request.urlopen(req, timeout=60) as resp:
        tif_bytes = resp.read()

    logger.info(f"Received Process API GeoTIFF ({len(tif_bytes):,} bytes). Parsing band arrays...")
    return tif_bytes, bbox

async def process_and_update_wards(tif_bytes, bbox):
    import rasterio
    from rasterstats import zonal_stats

    with rasterio.open(BytesIO(tif_bytes)) as src:
        arr = src.read()
        ndvi_arr = arr[0]
        ndbi_arr = arr[1]
        transform = src.transform

    logger.info(f"Raster dimensions: {arr.shape[1]}x{arr.shape[2]}. NDVI range: [{np.nanmin(ndvi_arr):.3f}, {np.nanmax(ndvi_arr):.3f}], NDBI range: [{np.nanmin(ndbi_arr):.3f}, {np.nanmax(ndbi_arr):.3f}]")

    # Fetch ward polygons
    async with AsyncSessionLocal() as session:
        res = await session.execute(text("SELECT id, ward_name, ST_AsGeoJSON(boundary) FROM ward ORDER BY id;"))
        ward_rows = res.fetchall()

    logger.info(f"Computing zonal statistics for {len(ward_rows)} wards...")

    ward_updates = []
    for wid, wname, geojson_str in ward_rows:
        geom = shape(json.loads(geojson_str))

        ndvi_stats = zonal_stats([geom], ndvi_arr, affine=transform, stats=['mean'], all_touched=True)
        ndbi_stats = zonal_stats([geom], ndbi_arr, affine=transform, stats=['mean'], all_touched=True)

        mean_ndvi = ndvi_stats[0]['mean']
        mean_ndbi = ndbi_stats[0]['mean']

        mean_ndvi_val = round(float(mean_ndvi), 4) if mean_ndvi is not None and not np.isnan(mean_ndvi) else None
        mean_ndbi_val = round(float(mean_ndbi), 4) if mean_ndbi is not None and not np.isnan(mean_ndbi) else None

        ward_updates.append({
            "id": wid,
            "ward_name": wname,
            "ndvi_mean": mean_ndvi_val,
            "ndbi_mean": mean_ndbi_val
        })

    logger.info(f"Updating database for {len(ward_updates)} wards...")
    async with AsyncSessionLocal() as session:
        for wu in ward_updates:
            await session.execute(
                text("""
                    UPDATE ward
                    SET ndvi_mean = :ndvi,
                        ndbi_mean = :ndbi
                    WHERE id = :wid;
                """),
                {"ndvi": wu["ndvi_mean"], "ndbi": wu["ndbi_mean"], "wid": wu["id"]}
            )
        await session.commit()

    logger.info("Database successfully updated with ndvi_mean and ndbi_mean.")

async def verify_queries():
    print("\n--- STEP 5: VERIFICATION QUERIES ---")
    async with AsyncSessionLocal() as session:
        q1 = await session.execute(text("SELECT count(*) FROM ward WHERE ndvi_mean IS NOT NULL;"))
        count_non_null = q1.scalar()
        print(f"\nQuery 1: SELECT count(*) FROM ward WHERE ndvi_mean IS NOT NULL;\nResult: {count_non_null}")

        q2 = await session.execute(text("SELECT ward_name, ndvi_mean, ndbi_mean FROM ward ORDER BY ndvi_mean DESC LIMIT 5;"))
        print("\nQuery 2: SELECT ward_name, ndvi_mean, ndbi_mean FROM ward ORDER BY ndvi_mean DESC LIMIT 5;\nResult:")
        for r in q2.fetchall():
            print(f"  {r[0]:<30} | NDVI: {r[1]:.4f} | NDBI: {r[2]:.4f}")

        q3 = await session.execute(text("SELECT ward_name, ndvi_mean, ndbi_mean FROM ward ORDER BY ndvi_mean ASC LIMIT 5;"))
        print("\nQuery 3: SELECT ward_name, ndvi_mean, ndbi_mean FROM ward ORDER BY ndvi_mean ASC LIMIT 5;\nResult:")
        for r in q3.fetchall():
            print(f"  {r[0]:<30} | NDVI: {r[1]:.4f} | NDBI: {r[2]:.4f}")

async def main():
    token = get_auth_token()
    if not token:
        print("Authentication failed. Aborting.")
        return

    best_scene, scene_date, cloud_cover = query_least_cloudy_scene(token)
    tif_bytes, bbox = fetch_ndvi_ndbi_raster(token, scene_date)
    await process_and_update_wards(tif_bytes, bbox)
    await verify_queries()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Copernicus Sentinel-2 NDVI/NDBI data into WasteScope database.")
    args = parser.parse_args()
    asyncio.run(main())
