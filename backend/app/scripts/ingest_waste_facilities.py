import asyncio
import logging
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sqlalchemy import text
from app.db.session import AsyncSessionLocal

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def parse_kml_facilities(kml_path: Path, facility_type: str):
    tree = ET.parse(kml_path)
    root = tree.getroot()
    
    def tag_name(elem):
        return elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag

    placemarks = [elem for elem in root.iter() if tag_name(elem) == "Placemark"]
    records = []
    for pm in placemarks:
        name = None
        # Check SimpleData fields
        for sd in pm.iter():
            if tag_name(sd) == "SimpleData":
                attr = sd.attrib.get("name", "")
                if attr in ["DWCCName", "Land_FillsName", "name"] and sd.text:
                    name = sd.text.strip()
                    break
        if not name:
            for child in pm:
                if tag_name(child) == "name" and child.text:
                    name = child.text.strip()
                    break
        if not name:
            name = "Dry Waste Collection Centre" if facility_type == "dry_waste_collection_centre" else "Landfill"
            
        coords_str = None
        for elem in pm.iter():
            if tag_name(elem) == "coordinates" and elem.text:
                coords_str = elem.text.strip()
                break
                
        if not coords_str:
            continue
            
        parts = coords_str.split(",")
        if len(parts) < 2:
            continue
            
        lng = float(parts[0].strip())
        lat = float(parts[1].strip())
        records.append({
            "name": name,
            "facility_type": facility_type,
            "lng": lng,
            "lat": lat
        })
    return records

async def ingest_waste_facilities():
    base_dir = Path(__file__).resolve().parent.parent.parent
    possible_dwcc = [
        base_dir / "data" / "dry_waste_collection_centres.kml",
        base_dir / "backend" / "data" / "dry_waste_collection_centres.kml",
    ]
    possible_landfill = [
        base_dir / "data" / "landfill_locations.kml",
        base_dir / "backend" / "data" / "landfill_locations.kml",
    ]
    
    dwcc_path = next((p for p in possible_dwcc if p.exists()), None)
    landfill_path = next((p for p in possible_landfill if p.exists()), None)
    
    if not dwcc_path or not landfill_path:
        logger.error(f"KML files missing: dwcc={dwcc_path}, landfill={landfill_path}")
        sys.exit(1)
        
    dwcc_records = parse_kml_facilities(dwcc_path, "dry_waste_collection_centre")
    landfill_records = parse_kml_facilities(landfill_path, "landfill")
    
    all_records = dwcc_records + landfill_records
    logger.info(f"Parsed {len(dwcc_records)} DWCC records and {len(landfill_records)} Landfill records. Total: {len(all_records)}")
    
    async with AsyncSessionLocal() as session:
        # Clear existing waste_facility table before re-ingestion
        await session.execute(text("DELETE FROM waste_facility;"))
        
        inserted_count = 0
        null_ward_facilities = []
        
        for r in all_records:
            # Query point-in-polygon ward_id using ST_Contains
            ward_stmt = text(
                "SELECT id, ward_name FROM ward WHERE ST_Contains(boundary, ST_SetSRID(ST_MakePoint(:lng, :lat), 4326)) LIMIT 1;"
            )
            w_res = await session.execute(ward_stmt, {"lng": r["lng"], "lat": r["lat"]})
            w_row = w_res.fetchone()
            
            ward_id = w_row[0] if w_row else None
            ward_name = w_row[1] if w_row else None
            
            if ward_id is None:
                null_ward_facilities.append(r)
                
            insert_stmt = text("""
                INSERT INTO waste_facility (name, facility_type, ward_id, location, status)
                VALUES (:name, :facility_type, :ward_id, ST_SetSRID(ST_MakePoint(:lng, :lat), 4326), 'Active');
            """)
            await session.execute(insert_stmt, {
                "name": r["name"],
                "facility_type": r["facility_type"],
                "ward_id": ward_id,
                "lng": r["lng"],
                "lat": r["lat"]
            })
            inserted_count += 1
            
        await session.commit()
        logger.info(f"Successfully inserted {inserted_count} waste facilities.")
        
        if null_ward_facilities:
            logger.warning(f"\n--- NULL WARD FACILITIES ({len(null_ward_facilities)}) ---")
            for nwf in null_ward_facilities:
                logger.warning(f"  Type: {nwf['facility_type']} | Name: '{nwf['name']}' | Coords: ({nwf['lng']}, {nwf['lat']})")

        # Verification Queries
        logger.info("\n--- RUNNING VERIFICATION QUERIES ---")
        q1_res = await session.execute(text(
            "SELECT facility_type, count(*) FROM waste_facility GROUP BY facility_type;"
        ))
        print("\nQuery 1: SELECT facility_type, count(*) FROM waste_facility GROUP BY facility_type;\nResult:")
        for row in q1_res.fetchall():
            print(f"  {row[0]}: {row[1]}")
            
        q2_res = await session.execute(text(
            "SELECT count(*) FROM waste_facility WHERE ward_id IS NULL;"
        ))
        null_count = q2_res.scalar()
        print(f"\nQuery 2: SELECT count(*) FROM waste_facility WHERE ward_id IS NULL;\nResult: {null_count}")

if __name__ == "__main__":
    asyncio.run(ingest_waste_facilities())
