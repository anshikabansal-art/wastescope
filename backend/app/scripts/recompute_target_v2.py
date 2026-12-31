import asyncio
import csv
import logging
from pathlib import Path
import pandas as pd
from sqlalchemy import text
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.db.session import AsyncSessionLocal

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

async def recompute_v2_target():
    base_dir = Path(__file__).resolve().parent.parent.parent
    csv_path = base_dir / "data" / "ward_monthly_features.csv"

    async with AsyncSessionLocal() as session:
        # Add column if not exists
        await session.execute(text("""
            ALTER TABLE ward_monthly_features 
            ADD COLUMN IF NOT EXISTS is_blackspot_next_month_v2 INTEGER;
        """))
        await session.commit()

        # Update target v2 in database
        # Rule:
        # target = 1 IF garbage_complaints_next_month >= 1.5 * garbage_complaints_3mo_avg AND (garbage_complaints_next_month - garbage_complaints_3mo_avg) >= 5
        # ELSE 0
        # NULL IF garbage_complaints_3mo_avg IS NULL OR garbage_complaints_next_month IS NULL OR data_quality_flag IS TRUE
        await session.execute(text("""
            UPDATE ward_monthly_features
            SET is_blackspot_next_month_v2 = CASE
                WHEN data_quality_flag IS TRUE THEN NULL
                WHEN garbage_complaints_3mo_avg IS NULL THEN NULL
                WHEN garbage_complaints_next_month IS NULL THEN NULL
                WHEN garbage_complaints_next_month >= (1.5 * garbage_complaints_3mo_avg) 
                     AND (garbage_complaints_next_month - garbage_complaints_3mo_avg) >= 5 THEN 1
                ELSE 0
            END;
        """))
        await session.commit()
        logger.info("Successfully updated is_blackspot_next_month_v2 in PostgreSQL database.")

        # Re-export CSV
        res = await session.execute(text("""
            SELECT 
                wmf.id, wmf.ward_id, w.ward_name, wmf.year, wmf.month,
                wmf.total_complaints, wmf.garbage_complaints, wmf.resolution_rate,
                wmf.garbage_complaints_prev_month, wmf.garbage_complaints_3mo_avg,
                wmf.monthly_rainfall_mm, wmf.monthly_avg_temp_c,
                wmf.population_density, wmf.road_density_km_per_km2,
                wmf.commercial_poi_density_per_km2, wmf.waste_facility_density_per_km2,
                wmf.ndvi_mean, wmf.ndbi_mean,
                wmf.garbage_complaints_next_month, wmf.is_blackspot_next_month,
                wmf.is_blackspot_next_month_v2,
                wmf.data_quality_flag, wmf.data_quality_note
            FROM ward_monthly_features wmf
            JOIN ward w ON w.id = wmf.ward_id
            ORDER BY wmf.ward_id, wmf.year, wmf.month;
        """))
        rows = res.mappings().all()

        fieldnames = list(rows[0].keys())
        with open(csv_path, mode="w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(dict(r))

        logger.info(f"Re-exported updated ward_monthly_features.csv with is_blackspot_next_month_v2 ({len(rows)} rows).")

        # Analyze new target
        df = pd.DataFrame([dict(r) for r in rows])

        df_valid = df[
            df["is_blackspot_next_month_v2"].notna() &
            (df["data_quality_flag"].astype(str) != "True") &
            (df["data_quality_flag"].astype(str) != "true") &
            (df["data_quality_flag"] != True)
        ].copy()

        df_valid["is_blackspot_next_month_v2"] = df_valid["is_blackspot_next_month_v2"].astype(int)

        total_valid = len(df_valid)
        positive_count = int((df_valid["is_blackspot_next_month_v2"] == 1).sum())
        negative_count = int((df_valid["is_blackspot_next_month_v2"] == 0).sum())
        pos_pct = (positive_count / total_valid) * 100.0

        print("\n" + "=" * 80)
        print("                  TARGET V2 RECOMPUTATION SUMMARY")
        print("=" * 80 + "\n")
        print(f"Total Raw Panel Rows              : {len(df)}")
        print(f"Excluded Rows (Jan-Mar 2023 3mo-null + Dec 2024 next-null + quality flag) : {len(df) - total_valid}")
        print(f"Total Valid Target v2 Rows        : {total_valid} (Expected: 3,956 valid rows)")
        print(f"Negative Count (0 - No Surge)     : {negative_count} ({100-pos_pct:.2f}%)")
        print(f"Positive Count (1 - Surge)        : {positive_count} ({pos_pct:.2f}%)")
        print(f"Class Balance (% Flagged)         : {pos_pct:.2f}%\n")
        print("=" * 80 + "\n")

if __name__ == "__main__":
    asyncio.run(recompute_v2_target())
