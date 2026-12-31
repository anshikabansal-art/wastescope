import os
import re
import asyncio
import pytest
import asyncpg
from pathlib import Path
import xml.etree.ElementTree as ET

BACKEND_DIR = Path(__file__).resolve().parents[1]
KML_PATH = BACKEND_DIR / "data" / "bbmp_198_wards_2015.kml"

def get_db_url():
    env_url = os.getenv("DATABASE_URL", "postgresql://wastescope:wastescope@localhost:5432/wastescope")
    return env_url.replace("postgresql+asyncpg://", "postgresql://")

async def run_query(sql: str, fetch_all: bool = True):
    conn = await asyncpg.connect(get_db_url())
    try:
        if fetch_all:
            return await conn.fetch(sql)
        else:
            return await conn.fetchval(sql)
    finally:
        await conn.close()

def test_ward_table_count():
    """Fails if ward count differs from the official 198 delimitation."""
    count = asyncio.run(run_query("SELECT COUNT(*) FROM ward;", fetch_all=False))
    assert count == 198, f"Expected 198 wards in DB, found {count}"

def test_ward_id_matches_ward_no():
    """Fails if any ward has id != ward_no, or if range 1..198 has gaps or duplicates."""
    rows = asyncio.run(run_query("SELECT id, ward_no, ward_name FROM ward ORDER BY ward_no;"))
    assert len(rows) == 198
    for idx, r in enumerate(rows, start=1):
        assert r["id"] == idx, f"Ward id mismatch: id={r['id']}, expected {idx}"
        assert r["ward_no"] == idx, f"Ward ward_no mismatch: ward_no={r['ward_no']}, expected {idx}"

def test_ward_boundaries_valid():
    """Fails if any ward lacks a boundary or has an invalid/empty polygon."""
    rows = asyncio.run(run_query("""
        SELECT id, ward_no, ward_name, 
               (boundary IS NOT NULL) AS has_geom,
               ST_IsValid(boundary) AS is_valid,
               ST_Area(boundary) AS area_deg2
        FROM ward;
    """))
    assert len(rows) == 198
    for r in rows:
        assert r["has_geom"], f"Ward #{r['ward_no']} ({r['ward_name']}) has NULL boundary!"
        assert r["is_valid"], f"Ward #{r['ward_no']} ({r['ward_name']}) has INVALID polygon geometry!"
        assert r["area_deg2"] > 0, f"Ward #{r['ward_no']} ({r['ward_name']}) has non-positive area!"

def test_kml_boundary_file_matches_db():
    """Fails if any KML placemark disagrees in ward_no or ward_name with the database."""
    assert KML_PATH.exists(), f"Boundary file missing at {KML_PATH}"
    tree = ET.parse(KML_PATH)
    root = tree.getroot()
    placemarks = root.findall('.//{*}Placemark')
    assert len(placemarks) == 198, f"Expected 198 placemarks in KML, found {len(placemarks)}"

    kml_dict = {}
    for p in placemarks:
        p_name = p.findtext('{*}name', default='').strip()
        m_no = re.search(r'\d+', p_name)
        assert m_no is not None, f"Placemark {p_name} has no ward number"
        ward_no = int(m_no.group(0))
        
        desc = p.findtext('{*}description', default='')
        m_wname = re.search(r'Ward Name:\s*([^<\n\r]+)', desc, re.IGNORECASE)
        ward_name = m_wname.group(1).strip() if m_wname else p_name
        kml_dict[ward_no] = ward_name

    db_rows = asyncio.run(run_query("SELECT ward_no, ward_name FROM ward;"))
    db_dict = {r["ward_no"]: r["ward_name"] for r in db_rows}

    # Compare 1 to 198
    for w_no in range(1, 199):
        assert w_no in kml_dict, f"Ward #{w_no} missing from KML"
        assert w_no in db_dict, f"Ward #{w_no} missing from DB"
        assert kml_dict[w_no] == db_dict[w_no], (
            f"Spelling / Name disagreement on Ward #{w_no}: "
            f"KML='{kml_dict[w_no]}' vs DB='{db_dict[w_no]}'"
        )

def test_boundary_metadata_table():
    """Fails if boundary_metadata table does not specify 198 wards from 2015."""
    rows = asyncio.run(run_query("SELECT * FROM boundary_metadata WHERE dataset_name = 'bbmp_wards';"))
    assert len(rows) == 1, "boundary_metadata row for bbmp_wards missing"
    row = rows[0]
    assert row["delimitation_year"] == 2015
    assert row["total_wards"] == 198
    assert row["source_file"] == "bbmp_198_wards_2015.kml"

def test_category_policy_allowlist_integrity():
    """Fails if category policy is missing, has unverified waste categories, or lacks a policy row for any distinct grievance.category."""
    cats = asyncio.run(run_query("SELECT * FROM grievance_category_policy;"))
    assert len(cats) == 32, f"Expected 32 categorized policies, found {len(cats)}"
    
    allowlist = [c["category_name"] for c in cats if c["is_waste_signal"]]
    assert allowlist == ["Solid Waste (Garbage) Related"], (
        f"Strict allowlist violation. Expected only ['Solid Waste (Garbage) Related'], got {allowlist}"
    )

    # Check that every distinct grievance.category in the database has an exact string match policy row
    grievance_cat_rows = asyncio.run(run_query("SELECT DISTINCT category FROM grievance WHERE category IS NOT NULL;"))
    distinct_grievance_cats = set(r["category"] for r in grievance_cat_rows)
    policy_cat_names = set(c["category_name"] for c in cats)
    missing_cats = distinct_grievance_cats - policy_cat_names
    assert not missing_cats, f"Distinct grievance categories lacking an exact string match in grievance_category_policy: {missing_cats}"

