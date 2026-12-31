import asyncio
import csv
import logging
import sys
from pathlib import Path

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sqlalchemy import text
from app.db.session import AsyncSessionLocal

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

BUILD_SQL = """
WITH road_agg AS (
    SELECT 
        ward_id, 
        SUM(ST_Length(geometry::geography)) AS total_road_len_m
    FROM road_segment 
    WHERE ward_id IS NOT NULL 
    GROUP BY ward_id
),
poi_agg AS (
    SELECT 
        ward_id, 
        COUNT(*) AS poi_count
    FROM commercial_poi 
    WHERE ward_id IS NOT NULL 
    GROUP BY ward_id
),
facility_agg AS (
    SELECT 
        ward_id, 
        COUNT(*) AS facility_count
    FROM waste_facility 
    WHERE ward_id IS NOT NULL 
    GROUP BY ward_id
),
grievance_agg AS (
    SELECT 
        ward_name_canonical,
        COUNT(CASE WHEN EXTRACT(YEAR FROM grievance_date) = 2023 THEN 1 END) AS tot_2023,
        COUNT(CASE WHEN EXTRACT(YEAR FROM grievance_date) = 2024 THEN 1 END) AS tot_2024,
        COUNT(CASE WHEN EXTRACT(YEAR FROM grievance_date) = 2023 AND category = 'Solid Waste (Garbage) Related' THEN 1 END) AS garb_2023,
        COUNT(CASE WHEN EXTRACT(YEAR FROM grievance_date) = 2024 AND category = 'Solid Waste (Garbage) Related' THEN 1 END) AS garb_2024,
        COUNT(CASE WHEN EXTRACT(YEAR FROM grievance_date) = 2023 AND status = 'Closed' THEN 1 END) AS res_2023,
        COUNT(CASE WHEN EXTRACT(YEAR FROM grievance_date) = 2024 AND status = 'Closed' THEN 1 END) AS res_2024,
        COUNT(CASE WHEN EXTRACT(YEAR FROM grievance_date) = 2023 AND status = 'Non Relevant' THEN 1 END) AS nr_2023,
        COUNT(CASE WHEN EXTRACT(YEAR FROM grievance_date) = 2024 AND status = 'Non Relevant' THEN 1 END) AS nr_2024
    FROM grievance
    WHERE ward_name_canonical IS NOT NULL
    GROUP BY ward_name_canonical
)
SELECT 
    w.id AS ward_id,
    w.ward_name,
    ST_Area(w.boundary::geography) / 1000000.0 AS area_km2,
    COALESCE(w.population, 0) AS population,
    CASE 
        WHEN ST_Area(w.boundary::geography) > 0 THEN COALESCE(w.population, 0) / (ST_Area(w.boundary::geography) / 1000000.0) 
        ELSE 0.0 
    END AS population_density,
    
    COALESCE(r.total_road_len_m, 0.0) / 1000.0 AS total_road_length_km,
    CASE 
        WHEN ST_Area(w.boundary::geography) > 0 THEN (COALESCE(r.total_road_len_m, 0.0) / 1000.0) / (ST_Area(w.boundary::geography) / 1000000.0) 
        ELSE 0.0 
    END AS road_density_km_per_km2,
    
    COALESCE(cp.poi_count, 0) AS commercial_poi_count,
    CASE 
        WHEN ST_Area(w.boundary::geography) > 0 THEN COALESCE(cp.poi_count, 0)::float / (ST_Area(w.boundary::geography) / 1000000.0) 
        ELSE 0.0 
    END AS commercial_poi_density_per_km2,
    
    COALESCE(wf.facility_count, 0) AS waste_facility_count,
    CASE 
        WHEN ST_Area(w.boundary::geography) > 0 THEN COALESCE(wf.facility_count, 0)::float / (ST_Area(w.boundary::geography) / 1000000.0) 
        ELSE 0.0 
    END AS waste_facility_density_per_km2,
    
    w.ndvi_mean,
    w.ndbi_mean,
    
    COALESCE(g.tot_2023, 0) AS total_complaints_2023,
    COALESCE(g.tot_2024, 0) AS total_complaints_2024,
    COALESCE(g.garb_2023, 0) AS garbage_complaints_2023,
    COALESCE(g.garb_2024, 0) AS garbage_complaints_2024,
    
    CASE 
        WHEN (COALESCE(g.tot_2023, 0) - COALESCE(g.nr_2023, 0)) > 0 
        THEN COALESCE(g.res_2023, 0)::float / (g.tot_2023 - g.nr_2023)
        ELSE 0.0 
    END AS resolution_rate_2023,
    
    CASE 
        WHEN (COALESCE(g.tot_2024, 0) - COALESCE(g.nr_2024, 0)) > 0 
        THEN COALESCE(g.res_2024, 0)::float / (g.tot_2024 - g.nr_2024)
        ELSE 0.0 
    END AS resolution_rate_2024

FROM ward w
LEFT JOIN road_agg r ON r.ward_id = w.id
LEFT JOIN poi_agg cp ON cp.ward_id = w.id
LEFT JOIN facility_agg wf ON wf.ward_id = w.id
LEFT JOIN grievance_agg g ON g.ward_name_canonical = w.ward_name
ORDER BY w.id;
"""

async def build_ward_features():
    logger.info("Computing ward_features via spatial and database aggregation queries...")
    
    async with AsyncSessionLocal() as session:
        # Fetch aggregated features
        res = await session.execute(text(BUILD_SQL))
        rows = res.mappings().all()
        
        logger.info(f"Computed feature vectors for {len(rows)} wards.")
        
        # Clear existing ward_features table
        await session.execute(text("DELETE FROM ward_features;"))
        
        # Insert records into ward_features table
        insert_sql = text("""
            INSERT INTO ward_features (
                ward_id, ward_name, area_km2, population, population_density,
                total_road_length_km, road_density_km_per_km2,
                commercial_poi_count, commercial_poi_density_per_km2,
                waste_facility_count, waste_facility_density_per_km2,
                ndvi_mean, ndbi_mean,
                total_complaints_2023, total_complaints_2024,
                garbage_complaints_2023, garbage_complaints_2024,
                resolution_rate_2023, resolution_rate_2024
            ) VALUES (
                :ward_id, :ward_name, :area_km2, :population, :population_density,
                :total_road_length_km, :road_density_km_per_km2,
                :commercial_poi_count, :commercial_poi_density_per_km2,
                :waste_facility_count, :waste_facility_density_per_km2,
                :ndvi_mean, :ndbi_mean,
                :total_complaints_2023, :total_complaints_2024,
                :garbage_complaints_2023, :garbage_complaints_2024,
                :resolution_rate_2023, :resolution_rate_2024
            );
        """)
        
        records = [dict(r) for r in rows]
        await session.execute(insert_sql, records)
        await session.commit()
        logger.info("Successfully committed ward_features records to the database.")

        # Export CSV
        base_dir = Path(__file__).resolve().parent.parent.parent
        csv_path = base_dir / "data" / "ward_features.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        
        fieldnames = [
            "ward_id", "ward_name", "area_km2", "population", "population_density",
            "total_road_length_km", "road_density_km_per_km2",
            "commercial_poi_count", "commercial_poi_density_per_km2",
            "waste_facility_count", "waste_facility_density_per_km2",
            "ndvi_mean", "ndbi_mean",
            "total_complaints_2023", "total_complaints_2024",
            "garbage_complaints_2023", "garbage_complaints_2024",
            "resolution_rate_2023", "resolution_rate_2024"
        ]
        
        with open(csv_path, mode="w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for record in records:
                # Format float values for clean CSV export
                formatted_rec = {}
                for k, v in record.items():
                    if isinstance(v, float):
                        formatted_rec[k] = round(v, 6)
                    else:
                        formatted_rec[k] = v
                writer.writerow(formatted_rec)
                
        logger.info(f"Exported {len(records)} rows to {csv_path}")

        # Verification Queries (STEP 3)
        print("\n=======================================================")
        print("              VERIFICATION QUERY RESULTS              ")
        print("=======================================================\n")
        
        # Query 1: count(*)
        q1 = await session.execute(text("SELECT count(*) FROM ward_features;"))
        count_val = q1.scalar()
        print(f"QUERY 1: SELECT count(*) FROM ward_features;")
        print(f"RESULT : {count_val} (Expected: 198)\n")

        # Query 2: sum(garbage_complaints_2023) + sum(garbage_complaints_2024)
        q2 = await session.execute(text("SELECT sum(garbage_complaints_2023) + sum(garbage_complaints_2024) FROM ward_features;"))
        sum_features_garb = q2.scalar()
        
        raw_garb_q = await session.execute(text("SELECT count(*) FROM grievance WHERE category = 'Solid Waste (Garbage) Related';"))
        raw_total_garb = raw_garb_q.scalar()
        
        raw_mapped_garb_q = await session.execute(text("""
            SELECT count(*) FROM grievance 
            WHERE category = 'Solid Waste (Garbage) Related' 
              AND ward_name_canonical IS NOT NULL;
        """))
        raw_mapped_garb = raw_mapped_garb_q.scalar()

        print("QUERY 2: SELECT sum(garbage_complaints_2023) + sum(garbage_complaints_2024) FROM ward_features;")
        print(f"RESULT : Total in ward_features: {sum_features_garb}")
        print(f"COMPARE: Raw total garbage complaints across entire table: {raw_total_garb}")
        print(f"COMPARE: Raw total garbage complaints with canonical ward match: {raw_mapped_garb}")
        print(f"DIFF   : Unmapped complaints: {raw_total_garb - sum_features_garb} ({(sum_features_garb/raw_total_garb)*100:.2f}% mapped)\n")

        # Query 3: Top 10 wards by garbage_complaints_2024
        q3 = await session.execute(text("""
            SELECT ward_name, garbage_complaints_2024, population_density, road_density_km_per_km2 
            FROM ward_features 
            ORDER BY garbage_complaints_2024 DESC 
            LIMIT 10;
        """))
        top_10 = q3.fetchall()
        print("QUERY 3: SELECT ward_name, garbage_complaints_2024, population_density, road_density_km_per_km2 FROM ward_features ORDER BY garbage_complaints_2024 DESC LIMIT 10;")
        print(f"{'Ward Name':<32} | {'Garbage 2024':<12} | {'Pop Density':<14} | {'Road Density (km/km2)':<20}")
        print("-" * 85)
        for r in top_10:
            print(f"{r[0]:<32} | {r[1]:<12} | {r[2]:<14.2f} | {r[3]:<20.2f}")
        print("\n" + "=" * 85 + "\n")

        # Plausibility Checks & Flagging Anomalies
        print("---------------- PLAUSIBILITY & ANOMALY CHECKS ----------------")
        zero_pop_q = await session.execute(text("SELECT ward_id, ward_name, population FROM ward_features WHERE population = 0 OR population_density = 0;"))
        zero_pop = zero_pop_q.fetchall()
        if zero_pop:
            print(f"[FLAG] Wards with 0 population or population density ({len(zero_pop)} found):")
            for r in zero_pop:
                print(f"  - Ward ID {r[0]}: {r[1]} (Population: {r[2]})")
        else:
            print("[PASS] All 198 wards have positive population and population density.")

        zero_road_q = await session.execute(text("SELECT ward_id, ward_name, total_road_length_km FROM ward_features WHERE total_road_length_km = 0;"))
        zero_road = zero_road_q.fetchall()
        if zero_road:
            print(f"[FLAG] Wards with 0 road length ({len(zero_road)} found):")
            for r in zero_road:
                print(f"  - Ward ID {r[0]}: {r[1]}")
        else:
            print("[PASS] All 198 wards have road network segments assigned.")

        high_road_q = await session.execute(text("SELECT ward_id, ward_name, road_density_km_per_km2 FROM ward_features WHERE road_density_km_per_km2 > 100;"))
        high_road = high_road_q.fetchall()
        if high_road:
            print(f"[NOTE] Wards with high road density > 100 km/km^2 ({len(high_road)} found):")
            for r in high_road:
                print(f"  - Ward ID {r[0]}: {r[1]} (Road Density: {r[2]:.2f} km/km2)")

        null_raster_q = await session.execute(text("SELECT count(*) FROM ward_features WHERE ndvi_mean IS NULL OR ndbi_mean IS NULL;"))
        null_raster_count = null_raster_q.scalar()
        if null_raster_count > 0:
            print(f"[FLAG] Wards with NULL NDVI or NDBI values: {null_raster_count}")
        else:
            print("[PASS] All 198 wards have valid NDVI and NDBI mean satellite metrics.")
            
        print("----------------------------------------------------------------\n")

if __name__ == "__main__":
    asyncio.run(build_ward_features())
