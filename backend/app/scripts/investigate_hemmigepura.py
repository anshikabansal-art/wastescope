import asyncio
import html
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sqlalchemy import text
from app.db.session import AsyncSessionLocal

async def investigate():
    print("=======================================================")
    print("      HEMMIGEPURA GEOMETRY & SPATIAL INVESTIGATION     ")
    print("=======================================================\n")
    
    async with AsyncSessionLocal() as session:
        # STEP 1: ST_IsValid and ST_IsValidReason
        r1 = await session.execute(text("""
            SELECT ward_name, ST_IsValid(boundary) AS is_valid, ST_IsValidReason(boundary) AS invalid_reason
            FROM ward WHERE ward_name = 'Hemmigepura';
        """))
        row1 = r1.fetchone()
        print("--- STEP 1: Validity Check ---")
        print(f"Ward Name        : {row1[0]}")
        print(f"ST_IsValid       : {row1[1]}")
        print(f"ST_IsValidReason : {row1[2]}\n")

        # STEP 2: Brute-Force Intersects Check
        r2_road = await session.execute(text("""
            SELECT count(*) 
            FROM road_segment r, ward w
            WHERE w.ward_name = 'Hemmigepura' AND ST_Intersects(w.boundary, r.geometry);
        """))
        count_roads = r2_road.scalar()

        r2_poi = await session.execute(text("""
            SELECT count(*) 
            FROM commercial_poi c, ward w
            WHERE w.ward_name = 'Hemmigepura' AND ST_Intersects(w.boundary, c.location);
        """))
        count_pois = r2_poi.scalar()

        print("--- STEP 2: Brute-Force Intersects Check ---")
        print(f"road_segment intersecting count   : {count_roads}")
        print(f"commercial_poi intersecting count : {count_pois}\n")

        # STEP 3: Centroid and Bounding Box
        r3 = await session.execute(text("""
            SELECT 
                ST_AsText(ST_Centroid(boundary)) AS centroid_wkt,
                ST_AsText(ST_Envelope(boundary)) AS envelope_wkt,
                ST_Area(boundary::geography)/1000000.0 AS area_km2
            FROM ward WHERE ward_name = 'Hemmigepura';
        """))
        row3 = r3.fetchone()
        print("--- STEP 3: Location / Centroid Check ---")
        print(f"Centroid WKT : {row3[0]}")
        print(f"Envelope WKT : {row3[1]}")
        print(f"Area (km^2)  : {row3[2]:.4f}")
        print("Expected location: ~12.88 N, 77.55 E (SW edge near NICE Road)\n")

    # STEP 4: Inspect KML Placemarks for Hemmigepura
    print("--- STEP 4: Inspecting Raw KML Placemarks for Hemmigepura ---")
    base_dir = Path(__file__).resolve().parent.parent.parent
    possible_kml = [
        base_dir / "data" / "bbmp_198_wards_2015.kml",
        base_dir / "backend" / "data" / "bbmp_198_wards_2015.kml"
    ]
    kml_path = next((p for p in possible_kml if p.exists()), None)
    
    if not kml_path:
        print("KML file not found!")
        return

    print(f"Loading KML from: {kml_path}")
    tree = ET.parse(kml_path)
    root = tree.getroot()
    
    placemarks = root.findall('.//{*}Placemark')
    hemmigepura_placemarks = []
    
    for p in placemarks:
        p_name = p.findtext('{*}name', default='').strip()
        desc = p.findtext('{*}description', default='')
        desc_clean = html.unescape(desc)
        match_wname = re.search(r'Ward Name:\s*([^<\n\r]+)', desc_clean, re.IGNORECASE)
        wname = match_wname.group(1).strip() if match_wname else p_name
        
        if 'hemmigepura' in wname.lower() or 'hemmigepura' in p_name.lower():
            hemmigepura_placemarks.append((p_name, wname, p))
            
    print(f"Found {len(hemmigepura_placemarks)} KML Placemarks matching 'Hemmigepura'.\n")
    
    for idx, (p_name, wname, pm) in enumerate(hemmigepura_placemarks, start=1):
        poly_elems = pm.findall('.//{*}Polygon')
        print(f"Placemark {idx}: Name='{p_name}', WardName='{wname}', Polygons count={len(poly_elems)}")
        
        for p_idx, pe in enumerate(poly_elems, start=1):
            coord_elem = pe.find('.//{*}coordinates')
            if coord_elem is not None and coord_elem.text:
                pts = [pt.split(',') for pt in coord_elem.text.strip().split() if len(pt.split(',')) >= 2]
                lons = [float(pt[0]) for pt in pts]
                lats = [float(pt[1]) for pt in pts]
                min_lon, max_lon = min(lons), max(lons)
                min_lat, max_lat = min(lats), max(lats)
                center_lon = sum(lons) / len(lons)
                center_lat = sum(lats) / len(lats)
                print(f"  Polygon {p_idx}: {len(pts)} points | Center: ({center_lat:.5f} N, {center_lon:.5f} E) | Bounds: lon[{min_lon:.5f}, {max_lon:.5f}], lat[{min_lat:.5f}, {max_lat:.5f}]")

if __name__ == "__main__":
    asyncio.run(investigate())
