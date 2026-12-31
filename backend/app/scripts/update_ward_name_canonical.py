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

async def update_ward_name_canonical():
    # Find crosswalk CSV path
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
    if not crosswalk_path:
        raise FileNotFoundError("Could not locate ward_name_crosswalk.csv or ward_name_crosswalk_reviewed.csv")

    logger.info(f"Loading crosswalk from: {crosswalk_path}")

    high_confidence_map = {}
    needs_research_names = set()

    with open(crosswalk_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            g_name = row["grievance_ward_name"].strip()
            confidence = row.get("confidence", "").strip().lower()
            proposed = row.get("proposed_ward_match", "").strip()

            if confidence == "high" and proposed and proposed != "NO CONFIDENT MATCH":
                high_confidence_map[g_name] = proposed
            else:
                needs_research_names.add(g_name)

    logger.info(f"Loaded {len(high_confidence_map)} high-confidence matches and {len(needs_research_names)} needs_research wards from crosswalk.")

    async with AsyncSessionLocal() as session:
        # Fetch exact ward names from 'ward' table
        ward_res = await session.execute(text("SELECT ward_name FROM ward;"))
        exact_ward_names = set(r[0] for r in ward_res.fetchall())
        logger.info(f"Fetched {len(exact_ward_names)} exact ward names from 'ward' table.")

        # Set ward_name_canonical = ward_name for exact matches in ward table
        logger.info("Updating exact match grievance rows...")
        exact_update_stmt = text(
            "UPDATE grievance SET ward_name_canonical = ward_name WHERE ward_name = ANY(:exact_names);"
        )
        await session.execute(exact_update_stmt, {"exact_names": list(exact_ward_names)})

        # Set ward_name_canonical = proposed_ward_match for high-confidence crosswalk matches
        logger.info("Updating high-confidence crosswalk grievance rows...")
        for g_name, proposed_match in high_confidence_map.items():
            crosswalk_update_stmt = text(
                "UPDATE grievance SET ward_name_canonical = :proposed WHERE ward_name = :g_name;"
            )
            await session.execute(crosswalk_update_stmt, {"proposed": proposed_match, "g_name": g_name})

        # Set ward_name_canonical = NULL for needs_research wards (Someshwara, Subedarapalya)
        logger.info("Setting ward_name_canonical = NULL for needs_research wards...")
        needs_research_update_stmt = text(
            "UPDATE grievance SET ward_name_canonical = NULL WHERE ward_name = ANY(:nr_names);"
        )
        await session.execute(needs_research_update_stmt, {"nr_names": list(needs_research_names)})

        await session.commit()
        logger.info("Database update committed successfully.")

        # Verification Queries
        logger.info("--- RUNNING VERIFICATION QUERIES ---")
        null_res = await session.execute(text("SELECT count(*) FROM grievance WHERE ward_name_canonical IS NULL;"))
        null_count = null_res.scalar()
        print(f"SELECT count(*) FROM grievance WHERE ward_name_canonical IS NULL;\nResult: {null_count}")

        join_res = await session.execute(text("SELECT count(*) FROM grievance g JOIN ward w ON g.ward_name_canonical = w.ward_name;"))
        join_count = join_res.scalar()
        print(f"SELECT count(*) FROM grievance g JOIN ward w ON g.ward_name_canonical = w.ward_name;\nResult: {join_count}")

if __name__ == "__main__":
    asyncio.run(update_ward_name_canonical())
