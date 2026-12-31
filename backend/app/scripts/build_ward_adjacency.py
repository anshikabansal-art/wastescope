"""Build and persist queen-contiguity ward_adjacency pairs from PostGIS ward polygons."""
import asyncio
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.services.cluster_service import summarize_adjacency

DEFAULT_DATABASE_URL = "postgresql+asyncpg://wastescope:wastescope@localhost:5432/wastescope"
PROJECTED_EPSG = 32643
BUFFER_METERS = 5.0


def format_adjacency_summary(summary: Dict[str, Any], method_desc: str) -> str:
    lines = [
        f"total_wards: {summary['total_wards']}",
        f"neighbour_pairs_directed: {summary['directed_pairs']}",
        f"neighbour_pairs_undirected: {summary['undirected_pairs']}",
        f"islands_count: {summary['islands_count']}",
        f"min_neighbours: {summary['min_neighbours']}",
        f"median_neighbours: {summary['median_neighbours']}",
        f"max_neighbours: {summary['max_neighbours']}",
        f"method: {method_desc}",
    ]
    if summary["islands"]:
        lines.append("islands:")
        for isl in summary["islands"]:
            lines.append(f"  - ward_id={isl['ward_id']}, ward_name={isl['ward_name']}")
    else:
        lines.append("islands: none")
    return "\n".join(lines) + "\n"


async def build_ward_adjacency_async(
    database_url: str = None,
    summary_path: Path = None,
) -> Dict[str, Any]:
    db_url = database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    eng = create_async_engine(db_url, echo=False)
    try:
        async with eng.begin() as conn:
            w_res = await conn.execute(text("SELECT id, ward_name FROM ward ORDER BY id ASC"))
            ward_rows: List[Tuple[int, str]] = [(int(r[0]), str(r[1])) for r in w_res.fetchall()]

            p_res = await conn.execute(text("""
                SELECT a.id AS ward_id, b.id AS neighbor_id
                FROM ward a
                JOIN ward b ON a.id <> b.id AND ST_Intersects(a.boundary, b.boundary)
                ORDER BY a.id ASC, b.id ASC
            """))
            pairs: List[Tuple[int, int]] = [(int(r[0]), int(r[1])) for r in p_res.fetchall()]
            method_desc = "ST_Intersects on EPSG:4326 ward.boundary (queen contiguity, self-excluded; no buffer needed)"

            adj_map: Dict[int, List[int]] = {wid: [] for wid, _ in ward_rows}
            for w1, w2 in pairs:
                adj_map.setdefault(w1, []).append(w2)

            if any(len(adj_map[wid]) == 0 for wid, _ in ward_rows):
                p_buf = await conn.execute(text(f"""
                    WITH proj AS (
                        SELECT id, ST_Transform(boundary, {PROJECTED_EPSG}) AS geom
                        FROM ward
                    )
                    SELECT a.id AS ward_id, b.id AS neighbor_id
                    FROM proj a
                    JOIN proj b ON a.id <> b.id AND ST_DWithin(a.geom, b.geom, :dist)
                    ORDER BY a.id ASC, b.id ASC
                """), {"dist": BUFFER_METERS})
                pairs = [(int(r[0]), int(r[1])) for r in p_buf.fetchall()]
                adj_map = {wid: [] for wid, _ in ward_rows}
                for w1, w2 in pairs:
                    adj_map.setdefault(w1, []).append(w2)
                method_desc = (
                    f"ST_DWithin <= {BUFFER_METERS}m in EPSG:{PROJECTED_EPSG} (UTM Zone 43N) "
                    "fallback after islands found under exact ST_Intersects"
                )

            await conn.execute(text("DELETE FROM ward_adjacency"))
            if pairs:
                await conn.execute(
                    text("INSERT INTO ward_adjacency (ward_id, neighbor_id) VALUES (:w1, :w2)"),
                    [{"w1": w1, "w2": w2} for w1, w2 in pairs],
                )
    finally:
        await eng.dispose()

    summary = summarize_adjacency(ward_rows, adj_map)
    text_out = format_adjacency_summary(summary, method_desc)
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(text_out, encoding="utf-8")
    return {"summary": summary, "method": method_desc, "text": text_out}


if __name__ == "__main__":
    out_file = Path(__file__).resolve().parents[3] / "docs" / "ward_adjacency_summary.txt"
    res = asyncio.run(build_ward_adjacency_async(summary_path=out_file))
    print(res["text"], end="")
