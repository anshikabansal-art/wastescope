import os
import sys
import html
import re
import asyncio
from pathlib import Path

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sqlalchemy import select, func, text
from sqlalchemy.dialects.postgresql import insert
from geoalchemy2.shape import from_shape
import shapely
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
import xml.etree.ElementTree as ET

from app.db.session import AsyncSessionLocal, engine
from app.db.models import Ward

def find_kml_path() -> Path:
    candidates = [
        Path("/app/data/bbmp_198_wards_2015.kml"),
        Path("/app/backend/data/bbmp_198_wards_2015.kml"),
        Path("data/bbmp_198_wards_2015.kml"),
        Path("../data/bbmp_198_wards_2015.kml"),
        Path("bbmp_198_wards_2015.kml"),
        Path("../bbmp_198_wards_2015.kml"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Could not find bbmp_198_wards_2015.kml in candidate locations.")

def parse_kml_features(kml_file_path: Path):
    """Parses KML features, extracts attributes and converts geometries to MultiPolygon reliably, unioning all polygons within MultiGeometry."""
    tree = ET.parse(kml_file_path)
    root = tree.getroot()

    placemarks = root.findall('.//{*}Placemark')
    features = []

    for p in placemarks:
        p_name = p.findtext('{*}name', default='').strip()
        match_no = re.search(r'\d+', p_name)
        ward_no = int(match_no.group(0)) if match_no else None

        desc = p.findtext('{*}description', default='')
        desc_clean = html.unescape(desc)

        # Extract Ward Name from description
        match_wname = re.search(r'Ward Name:\s*([^<\n\r]+)', desc_clean, re.IGNORECASE)
        ward_name = match_wname.group(1).strip() if match_wname else p_name

        # Extract Zone
        match_zone = re.search(r'Zone:\s*([^<\n\r]+)', desc_clean, re.IGNORECASE)
        zone = match_zone.group(1).strip() if match_zone else None

        # Extract Assembly Constituency
        match_assembly = re.search(r'Assembly \(MLA\) Constituency\s*:\s*([^<\n\r]+)', desc_clean, re.IGNORECASE)
        assembly_constituency = match_assembly.group(1).strip() if match_assembly else None

        # Extract Parliament Constituency
        match_parliament = re.search(r'Parliament \(MP\) Constituency\s*:\s*([^<\n\r]+)', desc_clean, re.IGNORECASE)
        parliament_constituency = match_parliament.group(1).strip() if match_parliament else None

        # Collect ALL Polygon elements in this Placemark (handling MultiGeometry)
        poly_elems = p.findall('.//{*}Polygon')
        polys = []
        for pe in poly_elems:
            coord_elem = pe.find('.//{*}coordinates')
            if coord_elem is not None and coord_elem.text:
                coords = []
                for pt in coord_elem.text.strip().split():
                    parts = pt.split(',')
                    if len(parts) >= 2:
                        coords.append((float(parts[0]), float(parts[1])))
                if len(coords) >= 3:
                    try:
                        poly = Polygon(coords)
                        if not poly.is_valid:
                            poly = poly.buffer(0)
                        polys.append(poly)
                    except Exception as ex:
                        print(f"Warning: Invalid polygon in ward {ward_name}: {ex}")

        geom = None
        if polys:
            union_shape = unary_union(polys)
            if isinstance(union_shape, Polygon):
                geom = MultiPolygon([union_shape])
            elif isinstance(union_shape, MultiPolygon):
                geom = union_shape
            else:
                geom = MultiPolygon(polys)

        features.append({
            "ward_no": ward_no,
            "ward_name": ward_name,
            "zone": zone,
            "assembly_constituency": assembly_constituency,
            "parliament_constituency": parliament_constituency,
            "geometry": geom
        })

    return features

async def ingest_wards():
    kml_path = find_kml_path()
    print(f"Reading ward KML from: {kml_path}")
    features = parse_kml_features(kml_path)
    print(f"Parsed {len(features)} ward features from KML.")

    parsed_ward_names = [f["ward_name"] for f in features]

    async with AsyncSessionLocal() as session:
        count = 0
        for feat in features:
            geom = feat["geometry"]
            
            stmt = insert(Ward).values(
                ward_no=feat["ward_no"],
                ward_name=feat["ward_name"],
                zone=feat["zone"],
                assembly_constituency=feat["assembly_constituency"],
                parliament_constituency=feat["parliament_constituency"],
                boundary=from_shape(geom, srid=4326) if geom else None
            ).on_conflict_do_update(
                index_elements=['ward_name'],
                set_={
                    "ward_no": feat["ward_no"],
                    "zone": feat["zone"],
                    "assembly_constituency": feat["assembly_constituency"],
                    "parliament_constituency": feat["parliament_constituency"],
                    "boundary": from_shape(geom, srid=4326) if geom else None
                }
            )
            await session.execute(stmt)
            count += 1

        await session.commit()
        print(f"Successfully ingested/upserted {count} ward rows into database.")

if __name__ == "__main__":
    asyncio.run(ingest_wards())
