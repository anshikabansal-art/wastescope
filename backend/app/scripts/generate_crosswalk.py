import asyncio
import csv
import re
import sys
from pathlib import Path
from difflib import SequenceMatcher

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sqlalchemy import select, func, text
from app.db.session import AsyncSessionLocal
from app.db.models import Ward, Grievance

def normalize_name(name: str) -> str:
    if not name:
        return ""
    # lowercase
    s = name.lower()
    # strip periods/dots
    s = s.replace(".", "")
    # collapse multiple spaces and strip leading/trailing whitespace
    s = " ".join(s.split())
    return s

async def generate_crosswalk():
    async with AsyncSessionLocal() as session:
        # 1. Fetch all ward table names
        ward_result = await session.execute(select(Ward.ward_name).order_by(Ward.ward_name))
        ward_names = [r[0] for r in ward_result.fetchall()]

        # 2. Fetch all grievance ward names with complaint counts
        grievance_stmt = text(
            "SELECT ward_name, COUNT(*) as complaint_count FROM grievance GROUP BY ward_name ORDER BY complaint_count DESC;"
        )
        grievance_result = await session.execute(grievance_stmt)
        grievance_rows = grievance_result.fetchall()  # (ward_name, complaint_count)

    print(f"Total distinct ward names in 'ward' table: {len(ward_names)}")
    print(f"Total distinct ward names in 'grievance' table: {len(grievance_rows)}")

    # Maps for exact and normalized lookup in ward table
    exact_ward_map = {w: w for w in ward_names}
    norm_ward_map = {normalize_name(w): w for w in ward_names}

    # Tracking match stats
    exact_matches = []
    norm_matches = []
    fuzzy_candidates = []

    unmatched_names_count = 0
    norm_matched_count = 0
    still_unmatched_count = 0

    crosswalk_rows = []

    for g_name, count in grievance_rows:
        g_norm = normalize_name(g_name)

        if g_name in exact_ward_map:
            # Exact match
            crosswalk_rows.append({
                "grievance_ward_name": g_name,
                "proposed_ward_match": g_name,
                "similarity_score": 1.0,
                "matched_via": "exact",
                "complaint_count": count
            })
            exact_matches.append(g_name)
        elif g_norm in norm_ward_map:
            # Matched via simple normalization
            proposed = norm_ward_map[g_norm]
            crosswalk_rows.append({
                "grievance_ward_name": g_name,
                "proposed_ward_match": proposed,
                "similarity_score": 1.0,
                "matched_via": "normalization",
                "complaint_count": count
            })
            norm_matches.append((g_name, proposed))
            norm_matched_count += 1
        else:
            # Unmatched via exact or simple normalization
            unmatched_names_count += 1
            still_unmatched_count += 1

            # Step 3: Fuzzy matching against all ward table names
            best_match = None
            best_score = 0.0

            for w_name in ward_names:
                # Compare normalized forms for better fuzzy ratio
                w_norm = normalize_name(w_name)
                score = SequenceMatcher(None, g_norm, w_norm).ratio()
                if score > best_score:
                    best_score = score
                    best_match = w_name

            crosswalk_rows.append({
                "grievance_ward_name": g_name,
                "proposed_ward_match": best_match,
                "similarity_score": round(best_score, 4),
                "matched_via": "fuzzy",
                "complaint_count": count
            })
            fuzzy_candidates.append((g_name, best_match, best_score, count))

    # Sort crosswalk by complaint_count descending (it's already sorted, but explicitly re-sort to ensure)
    crosswalk_rows.sort(key=lambda x: x["complaint_count"], reverse=True)

    print("\n--- MATCH SUMMARY ---")
    print(f"Total Grievance Ward Names    : {len(grievance_rows)}")
    print(f"Exact Matches                 : {len(exact_matches)}")
    print(f"Unmatched before normalization: {len(grievance_rows) - len(exact_matches)}")
    print(f"Matched via Normalization     : {norm_matched_count}")
    print(f"Remaining Unmatched (Fuzzy)   : {still_unmatched_count}")

    # Output CSV path
    output_path = Path("/app/backend/data/ward_name_crosswalk_review.csv")
    if not output_path.parent.exists():
        output_path = Path("backend/data/ward_name_crosswalk_review.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "grievance_ward_name",
        "proposed_ward_match",
        "similarity_score",
        "matched_via",
        "complaint_count"
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(crosswalk_rows)

    print(f"\nSaved crosswalk review CSV to: {output_path}")

if __name__ == "__main__":
    asyncio.run(generate_crosswalk())
