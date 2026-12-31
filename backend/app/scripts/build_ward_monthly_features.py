import asyncio
import csv
import logging
import sys
from pathlib import Path

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
from sqlalchemy import text
from app.db.session import AsyncSessionLocal

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

async def build_ward_monthly_features():
    logger.info("Starting temporal ward-by-month feature panel build...")

    async with AsyncSessionLocal() as session:
        # 1. Fetch all 198 wards with static features and population
        ward_res = await session.execute(text("""
            SELECT 
                w.id AS ward_id, 
                w.ward_name, 
                COALESCE(w.population, 0) AS population,
                wf.population_density,
                wf.road_density_km_per_km2,
                wf.commercial_poi_density_per_km2,
                wf.waste_facility_density_per_km2,
                wf.ndvi_mean,
                wf.ndbi_mean
            FROM ward w
            LEFT JOIN ward_features wf ON wf.ward_id = w.id
            ORDER BY w.id;
        """))
        wards = ward_res.mappings().all()
        ward_map = {w["ward_id"]: dict(w) for w in wards}
        logger.info(f"Loaded static features for {len(ward_map)} wards.")

        # 2. Fetch monthly weather aggregates
        weather_res = await session.execute(text("""
            SELECT 
                EXTRACT(YEAR FROM date)::int AS yr,
                EXTRACT(MONTH FROM date)::int AS mo,
                SUM(rainfall_mm) AS monthly_rainfall_mm,
                AVG(temp_avg_c) AS monthly_avg_temp_c
            FROM weather_daily
            GROUP BY 1, 2
            ORDER BY 1, 2;
        """))
        weather_rows = weather_res.mappings().all()
        weather_map = {(w["yr"], w["mo"]): dict(w) for w in weather_rows}
        logger.info(f"Loaded monthly weather aggregates for {len(weather_map)} calendar months.")

        # 3. Fetch monthly grievances aggregated by ward_name_canonical, year, month using explicit category policy
        grievance_res = await session.execute(text("""
            SELECT 
                g.ward_name_canonical,
                EXTRACT(YEAR FROM g.grievance_date)::int AS yr,
                EXTRACT(MONTH FROM g.grievance_date)::int AS mo,
                COUNT(*) AS total_complaints,
                COUNT(CASE WHEN p.is_waste_signal = true THEN 1 END) AS garbage_complaints,
                COUNT(CASE WHEN g.status = 'Closed' THEN 1 END) AS resolved_complaints,
                COUNT(CASE WHEN g.status = 'Non Relevant' THEN 1 END) AS non_relevant_complaints
            FROM grievance g
            LEFT JOIN grievance_category_policy p ON g.category = p.category_name
            WHERE g.ward_name_canonical IS NOT NULL
              AND g.grievance_date IS NOT NULL
            GROUP BY g.ward_name_canonical, 2, 3;
        """))
        grievance_rows = grievance_res.mappings().all()
        
        # Build map by (ward_name, year, month)
        g_map = {}
        for r in grievance_rows:
            g_map[(r["ward_name_canonical"], r["yr"], r["mo"])] = dict(r)

        # 4. Generate 24 months list: [(2023, 1), (2023, 2), ..., (2024, 12)]
        months_list = []
        for yr in [2023, 2024]:
            for mo in range(1, 13):
                months_list.append((yr, mo))
        logger.info(f"Generated temporal grid: {len(months_list)} months × {len(ward_map)} wards = {len(months_list) * len(ward_map)} rows.")

        # 5. Build base monthly panels per ward
        # Panel data structure: ward_id -> list of 24 monthly dicts
        ward_panels = {wid: [] for wid in ward_map}

        for wid, w_info in ward_map.items():
            w_name = w_info["ward_name"]
            
            for m_idx, (yr, mo) in enumerate(months_list):
                g_data = g_map.get((w_name, yr, mo), {})
                tot = g_data.get("total_complaints", 0)
                garb = g_data.get("garbage_complaints", 0)
                res_cnt = g_data.get("resolved_complaints", 0)
                nr_cnt = g_data.get("non_relevant_complaints", 0)
                
                denom = tot - nr_cnt
                res_rate = float(res_cnt) / denom if denom > 0 else 0.0
                
                w_weather = weather_map.get((yr, mo), {})
                rain = w_weather.get("monthly_rainfall_mm", 0.0)
                temp = w_weather.get("monthly_avg_temp_c", 0.0)

                record = {
                    "ward_id": wid,
                    "ward_name": w_name,
                    "population": w_info["population"],
                    "year": yr,
                    "month": mo,
                    "m_idx": m_idx,  # 0 to 23
                    "total_complaints": tot,
                    "garbage_complaints": garb,
                    "resolution_rate": round(res_rate, 4),
                    "monthly_rainfall_mm": round(rain, 2) if rain is not None else 0.0,
                    "monthly_avg_temp_c": round(temp, 2) if temp is not None else 0.0,
                    "population_density": w_info["population_density"],
                    "road_density_km_per_km2": w_info["road_density_km_per_km2"],
                    "commercial_poi_density_per_km2": w_info["commercial_poi_density_per_km2"],
                    "waste_facility_density_per_km2": w_info["waste_facility_density_per_km2"],
                    "ndvi_mean": w_info["ndvi_mean"],
                    "ndbi_mean": w_info["ndbi_mean"],
                    
                    # To be computed
                    "garbage_complaints_prev_month": None,
                    "garbage_complaints_3mo_avg": None,
                    "garbage_complaints_next_month": None,
                    "is_blackspot_next_month": None,
                    "data_quality_flag": None,
                    "data_quality_note": None
                }
                ward_panels[wid].append(record)

        # 6. Compute Lag & Window Features per ward
        for wid, panel in ward_panels.items():
            for i in range(24):
                # Lag 1: prev month
                if i >= 1:
                    panel[i]["garbage_complaints_prev_month"] = panel[i-1]["garbage_complaints"]
                else:
                    panel[i]["garbage_complaints_prev_month"] = None

                # 3-month trailing rolling average (prior 3 months: i-1, i-2, i-3)
                if i >= 3:
                    prior_3 = [panel[i-1]["garbage_complaints"], panel[i-2]["garbage_complaints"], panel[i-3]["garbage_complaints"]]
                    panel[i]["garbage_complaints_3mo_avg"] = round(float(np.mean(prior_3)), 4)
                else:
                    panel[i]["garbage_complaints_3mo_avg"] = None

                # Forward Target: next month garbage complaints
                if i < 23:
                    panel[i]["garbage_complaints_next_month"] = panel[i+1]["garbage_complaints"]
                else:
                    panel[i]["garbage_complaints_next_month"] = None  # Dec 2024 target is NULL

        # 7. Compute Forward Target `is_blackspot_next_month` using Within-Month Top Quartile Cutoff
        sample_quartile_cutoffs = {}

        for i in range(23):  # Months 0 to 22 (Jan 2023 to Nov 2024)
            # Target month is i+1
            target_yr, target_mo = months_list[i+1]
            
            # Calculate garbage_complaints_per_10k_pop for target month across all 198 wards
            rates = []
            ward_records = []
            
            for wid, panel in ward_panels.items():
                rec = panel[i]
                next_garb = rec["garbage_complaints_next_month"]
                pop = rec["population"]
                
                rate_10k = (next_garb / pop) * 10000.0 if pop > 0 else 0.0
                rates.append(rate_10k)
                ward_records.append((rec, rate_10k))

            # 75th percentile threshold for this target month
            cutoff_75 = float(np.percentile(rates, 75))
            sample_quartile_cutoffs[(target_yr, target_mo)] = cutoff_75

            # Flag blackspots
            for rec, rate_10k in ward_records:
                rec["is_blackspot_next_month"] = 1 if rate_10k >= cutoff_75 else 0

        # 7.5 Apply Data Quality Flags for Dodda Nekkundi affected rows
        dq_notes = {
            (2023, 11): "Target month (Dec 2023) affected by batch-logging artifact - this row's own features are reliable, but its target should be excluded from training.",
            (2023, 12): "Both this row's own complaint count AND its target month are affected by the batch-logging artifact - exclude entirely from training.",
            (2024, 1): "Both this row's own complaint count AND its target month are affected by the batch-logging artifact - exclude entirely from training.",
            (2024, 2): "This row's own complaint count is affected by the batch-logging artifact, but its target (Mar 2024) is clean - exclude from training as an input row, but Mar 2024's row is unaffected."
        }

        for wid, panel in ward_panels.items():
            w_name = ward_map[wid]["ward_name"]
            if w_name == "Dodda Nekkundi":
                for rec in panel:
                    ym = (rec["year"], rec["month"])
                    if ym in dq_notes:
                        rec["data_quality_flag"] = True
                        rec["data_quality_note"] = dq_notes[ym]

        # Flatten records list
        all_final_records = []
        for wid in sorted(ward_panels.keys()):
            all_final_records.extend(ward_panels[wid])

        logger.info(f"Prepared {len(all_final_records)} records for ward_monthly_features insertion.")

        # 8. Clear and insert into ward_monthly_features database table
        await session.execute(text("DELETE FROM ward_monthly_features;"))

        insert_sql = text("""
            INSERT INTO ward_monthly_features (
                ward_id, year, month, total_complaints, garbage_complaints, resolution_rate,
                garbage_complaints_prev_month, garbage_complaints_3mo_avg,
                monthly_rainfall_mm, monthly_avg_temp_c,
                population_density, road_density_km_per_km2,
                commercial_poi_density_per_km2, waste_facility_density_per_km2,
                ndvi_mean, ndbi_mean,
                garbage_complaints_next_month, is_blackspot_next_month,
                data_quality_flag, data_quality_note
            ) VALUES (
                :ward_id, :year, :month, :total_complaints, :garbage_complaints, :resolution_rate,
                :garbage_complaints_prev_month, :garbage_complaints_3mo_avg,
                :monthly_rainfall_mm, :monthly_avg_temp_c,
                :population_density, :road_density_km_per_km2,
                :commercial_poi_density_per_km2, :waste_facility_density_per_km2,
                :ndvi_mean, :ndbi_mean,
                :garbage_complaints_next_month, :is_blackspot_next_month,
                :data_quality_flag, :data_quality_note
            );
        """)

        batch_size = 1000
        for i in range(0, len(all_final_records), batch_size):
            batch = all_final_records[i:i + batch_size]
            await session.execute(insert_sql, batch)

        await session.commit()
        logger.info("Successfully committed ward_monthly_features table to database.")

        # 8.5 Recompute target v2, momentum_pct, and cleaned backlog_trend
        await session.execute(text("""
            UPDATE ward_monthly_features
            SET is_blackspot_next_month_v2 = CASE
                WHEN data_quality_flag IS TRUE THEN NULL
                WHEN garbage_complaints_3mo_avg IS NULL THEN NULL
                WHEN garbage_complaints_next_month IS NULL THEN NULL
                WHEN garbage_complaints_next_month >= (1.5 * garbage_complaints_3mo_avg) 
                     AND (garbage_complaints_next_month - garbage_complaints_3mo_avg) >= 5 THEN 1
                ELSE 0
            END,
            momentum_pct = (garbage_complaints - garbage_complaints_3mo_avg) / GREATEST(garbage_complaints_3mo_avg, 5);
        """))

        await session.execute(text("""
            WITH lagged AS (
                SELECT 
                    id,
                    ward_id,
                    year,
                    month,
                    total_complaints,
                    LAG(total_complaints, 1) OVER (PARTITION BY ward_id ORDER BY year, month) AS prev_total,
                    resolution_rate - LAG(resolution_rate, 1) OVER (PARTITION BY ward_id ORDER BY year, month) AS b_trend
                FROM ward_monthly_features
            )
            UPDATE ward_monthly_features wmf
            SET backlog_trend = CASE
                WHEN lagged.prev_total IS NULL THEN NULL
                WHEN lagged.total_complaints < 10 THEN NULL
                WHEN lagged.prev_total < 10 THEN NULL
                ELSE lagged.b_trend
            END
            FROM lagged
            WHERE wmf.id = lagged.id;
        """))
        await session.commit()
        logger.info("Updated is_blackspot_next_month_v2, momentum_pct, and backlog_trend.")

        # 9. Export CSV
        base_dir = Path(__file__).resolve().parent.parent.parent
        csv_path = base_dir / "data" / "ward_monthly_features.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)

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
                wmf.is_blackspot_next_month_v2, wmf.momentum_pct, wmf.backlog_trend,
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

        logger.info(f"Exported {len(rows)} rows to {csv_path}")

        # 10. Verification Queries (STEP 5)
        print("\n=======================================================")
        print("         STEP 5: VERIFICATION QUERY RESULTS            ")
        print("=======================================================\n")

        q_flagged = await session.execute(text("""
            SELECT ward_name, year, month, garbage_complaints, 
                   garbage_complaints_next_month, data_quality_flag, data_quality_note 
            FROM ward_monthly_features wmf JOIN ward w ON wmf.ward_id = w.id 
            WHERE data_quality_flag IS TRUE ORDER BY year, month;
        """))
        flagged_rows = q_flagged.fetchall()
        print(f"QUERY: SELECT ward_name, year, month, garbage_complaints, garbage_complaints_next_month, data_quality_flag, data_quality_note FROM ward_monthly_features wmf JOIN ward w ON wmf.ward_id = w.id WHERE data_quality_flag IS TRUE ORDER BY year, month;")
        print(f"TOTAL FLAGGED ROWS: {len(flagged_rows)}\n")
        print(f"{'Ward Name':<16} | {'Year':<4} | {'Month':<5} | {'Garb Cur':<8} | {'Garb Nxt':<8} | {'DQ Flag':<7} | {'DQ Note'}")
        print("-" * 120)
        for r in flagged_rows:
            print(f"{r[0]:<16} | {r[1]:<4} | {r[2]:<5} | {r[3]:<8} | {r[4]:<8} | {str(r[5]):<7} | {r[6]}")
        print("--------------------------------------------------------------------------------\n")

if __name__ == "__main__":
    asyncio.run(build_ward_monthly_features())

