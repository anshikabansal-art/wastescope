import argparse
import asyncio
import csv
from datetime import datetime, date
import logging
import sys
from pathlib import Path
from typing import Optional

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy import select
from app.db.session import AsyncSessionLocal
from app.db.models import Grievance

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def parse_date(date_str: str) -> Optional[date]:
    if not date_str or not date_str.strip():
        return None
    cleaned = date_str.strip()
    date_formats = [
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%Y/%m/%d",
        "%d.%m.%Y",
        "%Y-%m-%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
    ]
    for fmt in date_formats:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(cleaned).date()
    except Exception:
        pass
    try:
        return datetime.strptime(cleaned.split()[0], "%Y-%m-%d").date()
    except Exception:
        pass
    logger.warning(f"Could not parse date string: '{date_str}'")
    return None

async def ingest_csv(csv_filepath: str):
    logger.info(f"Starting ingestion from: {csv_filepath}")
    
    rows_to_process = []
    skipped_count = 0
    
    try:
        with open(csv_filepath, mode='r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for line_no, row in enumerate(reader, start=2):
                complaint_id = row.get("Complaint ID") or row.get("complaint_id")
                if not complaint_id or not str(complaint_id).strip():
                    logger.warning(f"Row {line_no}: Missing Complaint ID, skipping.")
                    skipped_count += 1
                    continue
                
                complaint_id = str(complaint_id).strip()
                category = (row.get("Category") or row.get("category") or "Uncategorized").strip()
                sub_category = row.get("Sub Category") or row.get("sub_category")
                sub_category = sub_category.strip() if sub_category else None
                
                raw_date = row.get("Grievance Date") or row.get("grievance_date")
                grievance_date = parse_date(raw_date) if raw_date else None
                
                ward_name = (row.get("Ward Name") or row.get("ward_name") or "Unknown").strip()
                status = (row.get("Grievance Status") or row.get("status") or "Open").strip()
                staff_remarks = row.get("Staff Remarks") or row.get("staff_remarks")
                staff_remarks = staff_remarks.strip() if staff_remarks else None

                rows_to_process.append({
                    "complaint_id": complaint_id,
                    "category": category,
                    "sub_category": sub_category,
                    "grievance_date": grievance_date,
                    "ward_name": ward_name,
                    "status": status,
                    "staff_remarks": staff_remarks,
                })
    except Exception as e:
        logger.error(f"Failed to read CSV file: {e}")
        sys.exit(1)

    if not rows_to_process:
        logger.info("No valid rows to ingest.")
        print(f"Summary: Inserted: 0 | Updated: 0 | Skipped: {skipped_count} | Total Processed: {skipped_count}")
        return

    # Load crosswalk for canonical ward resolution
    base_dir = Path(__file__).resolve().parent.parent.parent
    possible_paths = [
        base_dir / "data" / "ward_name_crosswalk_reviewed.csv",
        base_dir / "backend" / "data" / "ward_name_crosswalk_reviewed.csv",
        base_dir / "data" / "ward_name_crosswalk.csv",
        base_dir / "backend" / "data" / "ward_name_crosswalk.csv",
    ]
    crosswalk_path = None
    for p in possible_paths:
        if p.exists():
            crosswalk_path = p
            break

    crosswalk_map = {}
    if crosswalk_path.exists():
        with open(crosswalk_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                g_name = row["grievance_ward_name"].strip()
                confidence = row.get("confidence", "").strip().lower()
                proposed = row.get("proposed_ward_match", "").strip()
                if confidence == "high" and proposed and proposed != "NO CONFIDENT MATCH":
                    crosswalk_map[g_name] = proposed

    async with AsyncSessionLocal() as session:
        # Fetch exact ward names from ward table
        from sqlalchemy import text
        w_res = await session.execute(text("SELECT ward_name FROM ward;"))
        exact_ward_names = set(r[0] for r in w_res.fetchall())

        # Resolve ward_name_canonical for each row
        for r in rows_to_process:
            w_name = r["ward_name"]
            if w_name in exact_ward_names:
                r["ward_name_canonical"] = w_name
            elif w_name in crosswalk_map:
                r["ward_name_canonical"] = crosswalk_map[w_name]
            else:
                r["ward_name_canonical"] = None

        complaint_ids = [r["complaint_id"] for r in rows_to_process]
        
        existing_set = set()
        chunk_size = 5000
        for i in range(0, len(complaint_ids), chunk_size):
            chunk = complaint_ids[i:i + chunk_size]
            existing_stmt = select(Grievance.complaint_id).where(Grievance.complaint_id.in_(chunk))
            res = await session.execute(existing_stmt)
            existing_set.update(res.scalars().all())

        inserted_count = 0
        updated_count = 0
        seen_in_batch = set()

        for record in rows_to_process:
            cid = record["complaint_id"]
            if cid in existing_set or cid in seen_in_batch:
                updated_count += 1
            else:
                inserted_count += 1
                seen_in_batch.add(cid)

        batch_size = 1000
        for i in range(0, len(rows_to_process), batch_size):
            batch = rows_to_process[i:i + batch_size]
            stmt = insert(Grievance).values(batch)
            stmt = stmt.on_conflict_do_update(
                index_elements=['complaint_id'],
                set_={
                    'category': stmt.excluded.category,
                    'sub_category': stmt.excluded.sub_category,
                    'grievance_date': stmt.excluded.grievance_date,
                    'ward_name': stmt.excluded.ward_name,
                    'ward_name_canonical': stmt.excluded.ward_name_canonical,
                    'status': stmt.excluded.status,
                    'staff_remarks': stmt.excluded.staff_remarks,
                }
            )
            await session.execute(stmt)

        await session.commit()

        total_processed = len(rows_to_process) + skipped_count
        logger.info("Ingestion completed successfully.")
        print("\n--- Ingestion Summary ---")
        print(f"Inserted : {inserted_count}")
        print(f"Updated  : {updated_count}")
        print(f"Skipped  : {skipped_count}")
        print(f"Total    : {total_processed}")

def main():
    parser = argparse.ArgumentParser(description="Ingest BBMP Grievance CSV data into WasteScope database.")
    parser.add_argument("csv_path", help="Path to the CSV file to ingest")
    args = parser.parse_args()
    asyncio.run(ingest_csv(args.csv_path))

if __name__ == "__main__":
    main()
