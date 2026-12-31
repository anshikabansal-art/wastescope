import asyncio
import json
import logging
import sys
from pathlib import Path

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import osmnx as ox
from shapely.geometry import shape
from sqlalchemy import text
from app.db.session import AsyncSessionLocal

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

async def reconcile():
    print("=======================================================")
    print("     HEMMIGEPURA ROADS RECONCILIATION & LIVE FETCH    ")
    print("=======================================================\n")

    async with AsyncSessionLocal() as session:
        # STEP 1: Production query right now
        res_prod = await session.execute(text("""
            SELECT count(*) FROM road_segment 
            WHERE ward_id = (SELECT id FROM ward WHERE ward_name = 'Hemmigepura');
        """))
        prod_count = res_prod.scalar()
        
        res_hemm_id = await session.execute(text("SELECT id FROM ward WHERE ward_name = 'Hemmigepura';"))
        hemm_id = res_hemm_id.scalar()

        print("--- STEP 1: Current Production Query ---")
        print(f"Ward ID for Hemmigepura : {hemm_id}")
        print(f"SELECT count(*) FROM road_segment WHERE ward_id = {hemm_id};")
        print(f"CURRENT PRODUCTION COUNT: {prod_count}\n")

        # STEP 2: Intersect query on current road_segment
        res_intersect = await session.execute(text("""
            SELECT count(*) FROM road_segment 
            WHERE ST_Intersects(geometry, (SELECT boundary FROM ward WHERE ward_name = 'Hemmigepura'));
        """))
        intersect_count = res_intersect.scalar()
        print("--- STEP 2: Coverage Check vs Live OSM ---")
        print(f"road_segment rows intersecting Hemmigepura boundary in DB: {intersect_count}")

        # Fetch Hemmigepura boundary shape
        res_boundary = await session.execute(text("""
            SELECT ST_AsGeoJSON(boundary) FROM ward WHERE ward_name = 'Hemmigepura';
        """))
        geojson_str = res_boundary.scalar()
        hemm_geom = shape(json.loads(geojson_str))

        logger.info(f"Querying OSM live via osmnx.graph_from_polygon for Hemmigepura polygon (area={hemm_geom.area:.6f} deg^2)...")
        
        try:
            G = ox.graph_from_polygon(hemm_geom, network_type="drive")
            num_nodes = len(G.nodes)
            num_edges = len(G.edges)
            print(f"LIVE OSM QUERY RESULT for Hemmigepura Polygon:")
            print(f"  Nodes : {num_nodes}")
            print(f"  Edges : {num_edges}\n")
        except Exception as e:
            print(f"OSM Query failed: {e}")
            return

        # STEP 3: If OSM returns roads, fetch, convert, dedupe, and insert into DB
        if num_edges > 0:
            logger.info("Converting live OSM edges to GeoDataFrame and preparing insertion...")
            gdf_nodes, gdf_edges = ox.graph_to_gdfs(G)
            
            # Fetch existing osm_ids in database
            existing_osm_res = await session.execute(text("SELECT osm_id FROM road_segment WHERE osm_id IS NOT NULL;"))
            existing_osm_ids = set(r[0] for r in existing_osm_res.fetchall())
            
            records_to_insert = []
            skipped_dup = 0
            
            for idx, row in gdf_edges.iterrows():
                geom = row.geometry
                if geom is None or geom.is_empty:
                    continue
                    
                osmid_val = row.get("osmid")
                if isinstance(osmid_val, list):
                    osm_id = str(osmid_val[0])
                elif osmid_val is not None:
                    osm_id = str(osmid_val)
                else:
                    osm_id = None

                if osm_id and osm_id in existing_osm_ids:
                    skipped_dup += 1
                    continue

                name_val = row.get("name")
                if isinstance(name_val, list):
                    road_name = str(name_val[0])
                elif name_val is not None:
                    road_name = str(name_val)
                else:
                    road_name = None

                hwy_val = row.get("highway")
                if isinstance(hwy_val, list):
                    road_type = str(hwy_val[0])
                elif hwy_val is not None:
                    road_type = str(hwy_val)
                else:
                    road_type = None

                length_m = float(row["length"]) if "length" in row and row["length"] is not None else None

                records_to_insert.append({
                    "osm_id": osm_id,
                    "name": road_name,
                    "highway_type": road_type,
                    "road_type": road_type,
                    "length_m": length_m,
                    "ward_id": hemm_id,
                    "wkt": geom.wkt
                })

            print("--- STEP 3: Ingestion & Deduplication ---")
            print(f"Total Edges from OSM        : {num_edges}")
            print(f"Duplicates Skipped          : {skipped_dup}")
            print(f"New Edges to Insert         : {len(records_to_insert)}")

            if records_to_insert:
                insert_stmt = text("""
                    INSERT INTO road_segment (osm_id, name, highway_type, road_type, length_m, ward_id, geometry)
                    VALUES (:osm_id, :name, :highway_type, :road_type, :length_m, :ward_id, ST_GeomFromText(:wkt, 4326));
                """)
                batch_size = 500
                for i in range(0, len(records_to_insert), batch_size):
                    batch = records_to_insert[i:i + batch_size]
                    await session.execute(insert_stmt, batch)
                
                await session.commit()
                logger.info(f"Successfully inserted {len(records_to_insert)} missing road segments for Hemmigepura.")

        # STEP 4: Re-verify production count
        res_post = await session.execute(text(f"SELECT count(*) FROM road_segment WHERE ward_id = {hemm_id};"))
        post_count = res_post.scalar()
        
        res_post_len = await session.execute(text(f"SELECT SUM(ST_Length(geometry::geography))/1000.0 FROM road_segment WHERE ward_id = {hemm_id};"))
        post_len_km = res_post_len.scalar() or 0.0

        print("\n--- STEP 4: Final Verification for Hemmigepura ---")
        print(f"FINAL road_segment count for Hemmigepura (ward_id={hemm_id}) : {post_count}")
        print(f"FINAL road length for Hemmigepura                          : {post_len_km:.2f} km\n")

if __name__ == "__main__":
    asyncio.run(reconcile())
