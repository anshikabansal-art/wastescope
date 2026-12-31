import asyncio
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sqlalchemy import text
from app.db.session import AsyncSessionLocal

async def check():
    async with AsyncSessionLocal() as session:
        r1 = await session.execute(text("SELECT count(*) FROM road_segment;"))
        print("road_segment count:", r1.scalar())
        r2 = await session.execute(text("SELECT count(*) FROM ward;"))
        print("ward count:", r2.scalar())
        r3 = await session.execute(text("SELECT count(*) FROM ward_features;"))
        print("ward_features count:", r3.scalar())

if __name__ == "__main__":
    asyncio.run(check())
