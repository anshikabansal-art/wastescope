import asyncio
import json
import logging
import sys
import time
from pathlib import Path

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import osmnx as ox
from shapely.geometry import shape
from sqlalchemy import text
from app.db.session import AsyncSessionLocal

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

async def ingest_roads():
    base_dir = Path(__file__).resolve().parent.parent.parent
    graph_cache_path = base_dir / "data" / "bengaluru_drive_graph.graphml"
    
    G = None
    elapsed = 0.0

    if graph_cache_path.exists():
        logger.info(f"Loading OSM drive graph from local cache: {graph_cache_path}")
        t0 = time.time()
        G = ox.load_graphml(graph_cache_path)
        elapsed = time.time() - t0
        logger.info(f"Loaded graph from cache in {elapsed:.2f} seconds.")
    else:
        logger.info("STEP 2: Fetching study area boundary (ST_Union of 198 wards) from DB...")
        async with AsyncSessionLocal() as session:
            res = await session.execute(text("SELECT ST_AsGeoJSON(ST_Union(boundary)) FROM ward;"))
            geojson_str = res.scalar()
            study_boundary = shape(json.loads(geojson_str))

        logger.info(f"Boundary polygon ready. Area: {study_boundary.area:.6f} deg^2. Bounds: {study_boundary.bounds}")
        logger.info("STEP 3: Querying OSM via osmnx.graph_from_polygon(network_type='drive')...")
        
        t0 = time.time()
        try:
            G = ox.graph_from_polygon(study_boundary, network_type="drive")
        except Exception as e:
            logger.error(f"OSM query failed: {e}")
            sys.exit(1)
            
        elapsed = time.time() - t0
        logger.info(f"OSM query succeeded in {elapsed:.2f} seconds. Saving graph to cache: {graph_cache_path}")
        try:
            graph_cache_path.parent.mkdir(parents=True, exist_ok=True)
            ox.save_graphml(G, graph_cache_path)
        except Exception as e:
            logger.warning(f"Could not save graph cache: {e}")

    num_nodes = len(G.nodes)
    num_edges = len(G.edges)

    print(f"\n--- STEP 3 REPORT ---")
    print(f"Query/Load Duration : {elapsed:.2f} seconds")
    print(f"Total Nodes          : {num_nodes}")
    print(f"Total Edges          : {num_edges}\n")

    logger.info("STEP 4: Converting graph edges to GeoDataFrame and performing midpoint spatial join...")
    gdf_nodes, gdf_edges = ox.graph_to_gdfs(G)
    logger.info(f"Converted {len(gdf_edges)} edges to GeoDataFrame.")

    records_to_insert = []
    
    for idx, row in gdf_edges.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
            
        # Get OSM ID
        osmid_val = row.get("osmid")
        if isinstance(osmid_val, list):
            osm_id = str(osmid_val[0])
        elif osmid_val is not None:
            osm_id = str(osmid_val)
        else:
            osm_id = None
            
        # Get Road Name
        name_val = row.get("name")
        if isinstance(name_val, list):
            road_name = str(name_val[0])
        elif name_val is not None:
            road_name = str(name_val)
        else:
            road_name = None
            
        # Get Highway / Road Type
        hwy_val = row.get("highway")
        if isinstance(hwy_val, list):
            road_type = str(hwy_val[0])
        elif hwy_val is not None:
            road_type = str(hwy_val)
        else:
            road_type = None

        # Length in meters
        length_m = float(row["length"]) if "length" in row and row["length"] is not None else None
        
        # Calculate midpoint
        midpoint = geom.interpolate(0.5, normalized=True)
        mid_lng = float(midpoint.x)
        mid_lat = float(midpoint.y)
        
        wkt = geom.wkt

        records_to_insert.append({
            "osm_id": osm_id,
            "name": road_name,
            "highway_type": road_type,
            "road_type": road_type,
            "length_m": length_m,
            "mid_lng": mid_lng,
            "mid_lat": mid_lat,
            "wkt": wkt
        })

    logger.info(f"Prepared {len(records_to_insert)} road segment records for database insertion.")

    async with AsyncSessionLocal() as session:
        # Clear existing road_segment table before insertion
        await session.execute(text("DELETE FROM road_segment;"))
        
        insert_stmt = text("""
            INSERT INTO road_segment (osm_id, name, highway_type, road_type, length_m, ward_id, geometry)
            SELECT 
                :osm_id, 
                :name, 
                :highway_type, 
                :road_type, 
                :length_m, 
                w.id AS ward_id, 
                ST_GeomFromText(:wkt, 4326)
            FROM (SELECT 1) AS dummy
            LEFT JOIN ward w ON ST_Contains(w.boundary, ST_SetSRID(ST_MakePoint(:mid_lng, :mid_lat), 4326));
        """)

        batch_size = 1000
        inserted_count = 0
        for i in range(0, len(records_to_insert), batch_size):
            batch = records_to_insert[i:i + batch_size]
            await session.execute(insert_stmt, batch)
            inserted_count += len(batch)
            if inserted_count % 5000 == 0 or inserted_count == len(records_to_insert):
                logger.info(f"Inserted {inserted_count}/{len(records_to_insert)} road segments...")

        await session.commit()
        logger.info(f"Successfully committed {inserted_count} road segments to database.")

        # Verification Queries
        logger.info("--- RUNNING VERIFICATION QUERIES ---")
        
        q1 = await session.execute(text("SELECT count(*) FROM road_segment;"))
        print(f"\nQuery 1: SELECT count(*) FROM road_segment;\nResult: {q1.scalar()}")

        q2 = await session.execute(text("SELECT count(*) FROM road_segment WHERE ward_id IS NULL;"))
        print(f"\nQuery 2: SELECT count(*) FROM road_segment WHERE ward_id IS NULL;\nResult: {q2.scalar()}")

        q3 = await session.execute(text(
            "SELECT road_type, count(*) FROM road_segment GROUP BY road_type ORDER BY count(*) DESC LIMIT 15;"
        ))
        print("\nQuery 3: SELECT road_type, count(*) FROM road_segment GROUP BY road_type ORDER BY count(*) DESC LIMIT 15;\nResult:")
        for r in q3.fetchall():
            print(f"  {r[0]}: {r[1]}")

        q4 = await session.execute(text("""
            SELECT w.ward_name, ST_Length(ST_Union(r.geometry)::geography)/1000 as km_roads, ST_Area(w.boundary::geography)/1000000 as km2_area
            FROM road_segment r JOIN ward w ON r.ward_id = w.id
            GROUP BY w.ward_name, w.boundary ORDER BY km_roads DESC LIMIT 5;
        """))
        print("\nQuery 4 (Sanity Check - Top 5 Ward Road Densities):\nResult:")
        for r in q4.fetchall():
            print(f"  Ward: {r[0]} | km_roads: {r[1]:.2f} | km2_area: {r[2]:.2f}")

if __name__ == "__main__":
    asyncio.run(ingest_roads())
