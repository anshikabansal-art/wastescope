import asyncio
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sqlalchemy import text
from app.db.session import AsyncSessionLocal

async def test_nodes():
    t0 = time.time()
    async with AsyncSessionLocal() as session:
        query = text("""
            SELECT 
                ST_X(ST_StartPoint(geometry)) as u_x, 
                ST_Y(ST_StartPoint(geometry)) as u_y,
                ST_X(ST_EndPoint(geometry)) as v_x, 
                ST_Y(ST_EndPoint(geometry)) as v_y,
                length_m,
                ward_id
            FROM road_segment;
        """)
        res = await session.execute(query)
        rows = res.fetchall()
        
    print(f"Fetched {len(rows)} road segments in {time.time() - t0:.2f}s.")

    nodes = set()
    edges = []
    for r in rows:
        u = (round(float(r[0]), 6), round(float(r[1]), 6))
        v = (round(float(r[2]), 6), round(float(r[3]), 6))
        nodes.add(u)
        nodes.add(v)
        edges.append((u, v, r[4], r[5]))
        
    print(f"Unique Nodes: {len(nodes):,}")
    print(f"Total Edges : {len(edges):,}")

if __name__ == "__main__":
    asyncio.run(test_nodes())
