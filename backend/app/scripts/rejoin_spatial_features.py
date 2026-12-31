import asyncio
import logging
import sys
from pathlib import Path

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sqlalchemy import text
from app.db.session import AsyncSessionLocal

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

async def rejoin_spatial_features():
    logger.info("Re-running spatial joins for road_segment, commercial_poi, and waste_facility against current ward boundaries...")
    
    async with AsyncSessionLocal() as session:
        # 1. Re-join road_segment
        logger.info("Re-joining road_segment table...")
        update_roads_sql = text("""
            UPDATE road_segment r
            SET ward_id = sub.ward_id
            FROM (
                SELECT r.id AS road_id, w.id AS ward_id
                FROM road_segment r
                LEFT JOIN ward w ON ST_Contains(w.boundary, ST_LineInterpolatePoint(r.geometry, 0.5))
            ) sub
            WHERE r.id = sub.road_id;
        """)
        await session.execute(update_roads_sql)
        
        # 2. Re-join commercial_poi
        logger.info("Re-joining commercial_poi table...")
        update_poi_sql = text("""
            UPDATE commercial_poi c
            SET ward_id = sub.ward_id
            FROM (
                SELECT c.id AS poi_id, w.id AS ward_id
                FROM commercial_poi c
                LEFT JOIN ward w ON ST_Contains(w.boundary, c.location)
            ) sub
            WHERE c.id = sub.poi_id;
        """)
        await session.execute(update_poi_sql)
        
        # 3. Re-join waste_facility
        logger.info("Re-joining waste_facility table...")
        update_facility_sql = text("""
            UPDATE waste_facility wf
            SET ward_id = sub.ward_id
            FROM (
                SELECT wf.id AS facility_id, w.id AS ward_id
                FROM waste_facility wf
                LEFT JOIN ward w ON ST_Contains(w.boundary, wf.location)
            ) sub
            WHERE wf.id = sub.facility_id;
        """)
        await session.execute(update_facility_sql)
        
        await session.commit()
        logger.info("Successfully updated spatial ward_id assignments for all 3 tables.")

        # Verification Queries (STEP 2)
        print("\n=======================================================")
        print("         STEP 2: SPATIAL RE-JOIN VERIFICATION          ")
        print("=======================================================\n")

        q1 = await session.execute(text("""
            SELECT w.ward_name, count(r.id) 
            FROM road_segment r 
            JOIN ward w ON r.ward_id = w.id 
            WHERE w.ward_name IN ('Hemmigepura','Hudi','Vasanthpura') 
            GROUP BY w.ward_name
            ORDER BY w.ward_name;
        """))
        print("QUERY 1: SELECT ward_name, count(*) FROM road_segment r JOIN ward w ON r.ward_id = w.id WHERE w.ward_name IN ('Hemmigepura','Hudi','Vasanthpura') GROUP BY ward_name;")
        print("RESULT :")
        for row in q1.fetchall():
            print(f"  {row[0]:<15}: {row[1]} road segments")
        print()

        q_r_null = await session.execute(text("SELECT count(*) FROM road_segment WHERE ward_id IS NULL;"))
        r_null_count = q_r_null.scalar()

        q_poi_null = await session.execute(text("SELECT count(*) FROM commercial_poi WHERE ward_id IS NULL;"))
        poi_null_count = q_poi_null.scalar()

        q_wf_null = await session.execute(text("SELECT count(*) FROM waste_facility WHERE ward_id IS NULL;"))
        wf_null_count = q_wf_null.scalar()

        print("NULL COUNTS AUDIT:")
        print(f"  road_segment   ward_id IS NULL : {r_null_count} (Original: 21 -> Decreased by {21 - r_null_count})")
        print(f"  commercial_poi ward_id IS NULL : {poi_null_count} (Original: 1  -> Unchanged)")
        print(f"  waste_facility ward_id IS NULL : {wf_null_count} (Original: 6  -> Decreased by {6 - wf_null_count})")
        print("\n=======================================================\n")

if __name__ == "__main__":
    asyncio.run(rejoin_spatial_features())
