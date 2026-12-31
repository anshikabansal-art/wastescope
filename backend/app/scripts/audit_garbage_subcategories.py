import asyncio
import logging
import sys
from pathlib import Path

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sqlalchemy import text
from app.db.session import AsyncSessionLocal

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

async def audit():
    print("=======================================================")
    print("     GARBAGE SUB-CATEGORIES & CONCENTRATION AUDIT     ")
    print("=======================================================\n")
    
    async with AsyncSessionLocal() as session:
        # STEP 1: Breakdown across all garbage complaints
        print("--- STEP 1: ALL GARBAGE SUB-CATEGORIES BREAKDOWN ---")
        q1 = await session.execute(text("""
            SELECT 
                COALESCE(sub_category, 'NULL / Unspecified') as subcat, 
                count(*) as cnt, 
                round(100.0 * count(*) / (SELECT count(*) FROM grievance WHERE category = 'Solid Waste (Garbage) Related'), 2) as pct
            FROM grievance 
            WHERE category = 'Solid Waste (Garbage) Related'
            GROUP BY sub_category 
            ORDER BY count(*) DESC;
        """))
        subcats = q1.fetchall()
        for r in subcats:
            print(f"  {r[0]:<60} | Count: {r[1]:<6} | Pct: {r[2]}%")

        # STEP 2: Concentration per ward-month
        print("\n--- STEP 2: HIGH-VOLUME WARD-MONTHS CONCENTRATION (TOP 30 BY % NORM SUBCAT) ---")
        q2 = await session.execute(text("""
            SELECT 
                ward_name_canonical, 
                EXTRACT(YEAR FROM grievance_date)::int as yr,
                EXTRACT(MONTH FROM grievance_date)::int as mo,
                count(*) as total,
                count(*) FILTER (WHERE sub_category = 'Garbage transfer not as per norms & area not kept clean') as norm_subcat_count,
                round(100.0 * count(*) FILTER (WHERE sub_category = 'Garbage transfer not as per norms & area not kept clean') / count(*), 1) as pct_norm_subcat
            FROM grievance 
            WHERE category = 'Solid Waste (Garbage) Related'
              AND ward_name_canonical IS NOT NULL
            GROUP BY ward_name_canonical, yr, mo
            HAVING count(*) > 50
            ORDER BY pct_norm_subcat DESC LIMIT 30;
        """))
        top_concentrations = q2.fetchall()
        header = f"{'Ward Name':<32} | {'Yr-Mo':<7} | {'Total':<6} | {'Norm Subcat':<11} | {'Pct Norm Subcat'}"
        print(header)
        print("-" * len(header))
        for r in top_concentrations:
            print(f"{r[0]:<32} | {r[1]}-{r[2]:02d}  | {r[3]:<6} | {r[4]:<11} | {r[5]}%")

        # Additional temporal breakdown of this subcategory over time
        print("\n--- SUPPLEMENTAL: TEMPORAL TREND OF 'Garbage transfer' SUBCATEGORY ---")
        q_time = await session.execute(text("""
            SELECT 
                EXTRACT(YEAR FROM grievance_date)::int as yr,
                EXTRACT(MONTH FROM grievance_date)::int as mo,
                count(*) as total_garbage,
                count(*) FILTER (WHERE sub_category = 'Garbage transfer not as per norms & area not kept clean') as norm_count,
                round(100.0 * count(*) FILTER (WHERE sub_category = 'Garbage transfer not as per norms & area not kept clean') / count(*), 1) as pct_norm
            FROM grievance
            WHERE category = 'Solid Waste (Garbage) Related'
              AND grievance_date IS NOT NULL
            GROUP BY 1, 2
            ORDER BY 1, 2;
        """))
        time_rows = q_time.fetchall()
        t_header = f"{'Yr-Mo':<7} | {'Total Garb Complaints':<22} | {'Norm Subcat Count':<18} | {'Pct of Month Garb'}"
        print(t_header)
        print("-" * len(t_header))
        for r in time_rows:
            print(f"{r[0]}-{r[1]:02d}  | {r[2]:<22} | {r[3]:<18} | {r[4]}%")

        # Summary statistics
        q_summary = await session.execute(text("""
            WITH wm AS (
                SELECT 
                    ward_name_canonical, 
                    EXTRACT(YEAR FROM grievance_date)::int as yr,
                    EXTRACT(MONTH FROM grievance_date)::int as mo,
                    count(*) as total,
                    count(*) FILTER (WHERE sub_category = 'Garbage transfer not as per norms & area not kept clean') as norm_subcat_count
                FROM grievance 
                WHERE category = 'Solid Waste (Garbage) Related'
                  AND ward_name_canonical IS NOT NULL
                GROUP BY ward_name_canonical, yr, mo
            )
            SELECT 
                count(*) as total_ward_months,
                count(*) FILTER (WHERE norm_subcat_count > 0) as wm_with_norm,
                count(*) FILTER (WHERE norm_subcat_count >= 10) as wm_with_norm_10plus,
                count(*) FILTER (WHERE norm_subcat_count >= 50) as wm_with_norm_50plus
            FROM wm;
        """))
        s_row = q_summary.fetchone()
        print("\n--- SUMMARY METRICS ---")
        print(f"Total Ward-Months with Garbage Complaints       : {s_row[0]}")
        print(f"Ward-Months with >0 'Garbage transfer' SubCat   : {s_row[1]} ({s_row[1]/s_row[0]*100:.1f}%)")
        print(f"Ward-Months with >=10 'Garbage transfer' SubCat : {s_row[2]} ({s_row[2]/s_row[0]*100:.1f}%)")
        print(f"Ward-Months with >=50 'Garbage transfer' SubCat : {s_row[3]} ({s_row[3]/s_row[0]*100:.1f}%)\n")

if __name__ == "__main__":
    asyncio.run(audit())
