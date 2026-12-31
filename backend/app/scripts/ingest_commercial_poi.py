import asyncio
import json
import logging
import sys
import time
from pathlib import Path

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import geopandas as gpd
import osmnx as ox
from shapely.geometry import shape
from sqlalchemy import text
from app.db.session import AsyncSessionLocal

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

async def ingest_commercial_poi():
    base_dir = Path(__file__).resolve().parent.parent.parent
    possible_cache = [
        base_dir / "data" / "bengaluru_commercial_poi.gpkg",
        base_dir / "backend" / "data" / "bengaluru_commercial_poi.gpkg",
    ]
    cache_path = next((p for p in possible_cache if p.exists()), None)

    if cache_path:
        logger.info(f"Loading commercial POI data from cache: {cache_path}")
        gdf = gpd.read_file(cache_path)
    else:
        logger.info("Fetching study area boundary from DB...")
        async with AsyncSessionLocal() as session:
            res = await session.execute(text("SELECT ST_AsGeoJSON(ST_Union(boundary)) FROM ward;"))
            study_boundary = shape(json.loads(res.scalar()))

        tags = {'shop': True, 'amenity': ['restaurant', 'cafe', 'marketplace', 'fast_food', 'bank', 'pharmacy']}
        logger.info("Querying OSM features_from_polygon for commercial POIs...")
        gdf = ox.features_from_polygon(study_boundary, tags=tags)
        
        save_path = base_dir / "data" / "bengaluru_commercial_poi.gpkg"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            gdf.to_file(save_path, driver="GPKG")
        except Exception as e:
            logger.warning(f"Could not save GPKG cache: {e}")

    logger.info(f"Loaded {len(gdf)} commercial POI features.")

    records_to_insert = []
    for idx, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        # Point conversion: for polygons/multipolygons, use centroid
        if geom.geom_type in ['Polygon', 'MultiPolygon']:
            pt = geom.centroid
        elif geom.geom_type == 'Point':
            pt = geom
        else:
            pt = geom.centroid

        lng = float(pt.x)
        lat = float(pt.y)

        # OSM ID
        if isinstance(idx, tuple):
            osm_id = f"{idx[0]}/{idx[1]}"
        else:
            osm_id = str(idx)

        # Category tag resolution (shop preferred, then amenity)
        shop_val = row.get("shop")
        amenity_val = row.get("amenity")

        category = None
        if shop_val is not None and str(shop_val).lower() not in ['nan', 'none', '']:
            category = str(shop_val).strip()
        elif amenity_val is not None and str(amenity_val).lower() not in ['nan', 'none', '']:
            category = str(amenity_val).strip()
        else:
            category = "commercial"

        # Name
        name_val = row.get("name")
        if name_val is not None and str(name_val).lower() not in ['nan', 'none', '']:
            name = str(name_val).strip()
        else:
            name = category.title()

        records_to_insert.append({
            "osm_id": osm_id[:100],
            "name": name[:255],
            "category": category[:100],
            "lng": lng,
            "lat": lat
        })

    logger.info(f"Prepared {len(records_to_insert)} records for database insertion.")

    async with AsyncSessionLocal() as session:
        # Clear existing commercial_poi table
        await session.execute(text("DELETE FROM commercial_poi;"))

        insert_stmt = text("""
            INSERT INTO commercial_poi (osm_id, name, poi_type, category, ward_id, location)
            SELECT 
                :osm_id, 
                :name, 
                :category, 
                :category, 
                w.id AS ward_id, 
                ST_SetSRID(ST_MakePoint(:lng, :lat), 4326)
            FROM (SELECT 1) AS dummy
            LEFT JOIN ward w ON ST_Contains(w.boundary, ST_SetSRID(ST_MakePoint(:lng, :lat), 4326));
        """)

        batch_size = 1000
        inserted_count = 0
        for i in range(0, len(records_to_insert), batch_size):
            batch = records_to_insert[i:i + batch_size]
            await session.execute(insert_stmt, batch)
            inserted_count += len(batch)

        await session.commit()
        logger.info(f"Successfully committed {inserted_count} commercial POIs to database.")

        # Verification Queries
        logger.info("\n--- RUNNING VERIFICATION QUERIES ---")
        q1 = await session.execute(text("SELECT count(*) FROM commercial_poi;"))
        print(f"\nQuery 1: SELECT count(*) FROM commercial_poi;\nResult: {q1.scalar()}")

        q2 = await session.execute(text("SELECT count(*) FROM commercial_poi WHERE ward_id IS NULL;"))
        print(f"\nQuery 2: SELECT count(*) FROM commercial_poi WHERE ward_id IS NULL;\nResult: {q2.scalar()}")

        q3 = await session.execute(text(
            "SELECT category, count(*) FROM commercial_poi GROUP BY category ORDER BY count(*) DESC LIMIT 20;"
        ))
        print("\nQuery 3: SELECT category, count(*) FROM commercial_poi GROUP BY category ORDER BY count(*) DESC LIMIT 20;\nResult:")
        for r in q3.fetchall():
            print(f"  {r[0]}: {r[1]}")

        q4 = await session.execute(text("""
            SELECT w.ward_name, count(*) as poi_count 
            FROM commercial_poi c JOIN ward w ON c.ward_id = w.id 
            GROUP BY w.ward_name ORDER BY poi_count DESC LIMIT 5;
        """))
        print("\nQuery 4 (Commercial Density - Top 5 Wards):\nResult:")
        for r in q4.fetchall():
            print(f"  Ward: {r[0]} | POI Count: {r[1]}")

if __name__ == "__main__":
    asyncio.run(ingest_commercial_poi())
