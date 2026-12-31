import asyncio
from datetime import datetime
import json
import logging
import sys
import urllib.request
import urllib.parse
from pathlib import Path

# Add backend root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy import text
from app.db.session import AsyncSessionLocal
from app.db.models import WeatherDaily

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

API_URL = "https://archive-api.open-meteo.com/v1/archive"
LATITUDE = 12.9716
LONGITUDE = 77.5946
START_DATE = "2023-01-01"
END_DATE = "2024-12-31"

async def ingest_weather():
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": "rain_sum,precipitation_sum,temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean,wind_speed_10m_max",
        "timezone": "Asia/Kolkata"
    }
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    logger.info(f"Fetching historical weather data from Open-Meteo: {url}")

    req = urllib.request.Request(url, headers={"User-Agent": "WasteScope-WeatherIngest/1.0"})
    
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        logger.error(f"Open-Meteo API call failed: {e}")
        sys.exit(1)

    if "daily" not in data or "time" not in data["daily"]:
        logger.error(f"Unexpected API response format: {data}")
        sys.exit(1)

    daily = data["daily"]
    dates = daily["time"]
    total_rows = len(dates)
    logger.info(f"Received {total_rows} daily weather rows from API.")

    if total_rows < 731:
        logger.error(f"API returned {total_rows} rows, expected 731 rows (2023-01-01 to 2024-12-31). Aborting.")
        sys.exit(1)

    records = []
    for i in range(total_rows):
        date_str = dates[i]
        d_val = datetime.strptime(date_str, "%Y-%m-%d").date()
        
        t_max = daily["temperature_2m_max"][i]
        t_min = daily["temperature_2m_min"][i]
        
        if t_max is not None and t_min is not None:
            t_avg = round((t_max + t_min) / 2.0, 2)
        else:
            t_avg = None
            
        rain = daily.get("rain_sum", [None]*total_rows)[i]
        if rain is None:
            rain = daily.get("precipitation_sum", [None]*total_rows)[i]
            
        precip = daily.get("precipitation_sum", [None]*total_rows)[i]
        humidity = daily.get("relative_humidity_2m_mean", [None]*total_rows)[i]
        wind_speed = daily.get("wind_speed_10m_max", [None]*total_rows)[i]

        records.append({
            "date": d_val,
            "temp_max_c": t_max,
            "temp_min_c": t_min,
            "temp_avg_c": t_avg,
            "precipitation_mm": precip,
            "rainfall_mm": rain,
            "humidity_pct": humidity,
            "wind_speed_kmh": wind_speed
        })

    logger.info(f"Upserting {len(records)} records into 'weather_daily' table...")

    async with AsyncSessionLocal() as session:
        batch_size = 500
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            stmt = insert(WeatherDaily).values(batch)
            stmt = stmt.on_conflict_do_update(
                index_elements=["date"],
                set_={
                    "temp_max_c": stmt.excluded.temp_max_c,
                    "temp_min_c": stmt.excluded.temp_min_c,
                    "temp_avg_c": stmt.excluded.temp_avg_c,
                    "precipitation_mm": stmt.excluded.precipitation_mm,
                    "rainfall_mm": stmt.excluded.rainfall_mm,
                    "humidity_pct": stmt.excluded.humidity_pct,
                    "wind_speed_kmh": stmt.excluded.wind_speed_kmh
                }
            )
            await session.execute(stmt)

        await session.commit()
        logger.info("Successfully upserted weather data.")

        # Verification Queries
        logger.info("--- RUNNING VERIFICATION QUERIES ---")
        count_res = await session.execute(text("SELECT count(*) FROM weather_daily;"))
        count_val = count_res.scalar()
        print(f"\nQuery 1: SELECT count(*) FROM weather_daily;\nResult: {count_val}")

        min_max_res = await session.execute(text("SELECT min(date), max(date) FROM weather_daily;"))
        min_date, max_date = min_max_res.fetchone()
        print(f"\nQuery 2: SELECT min(date), max(date) FROM weather_daily;\nResult: min={min_date}, max={max_date}")

        top_rain_res = await session.execute(text(
            "SELECT date, rainfall_mm, temp_avg_c FROM weather_daily ORDER BY rainfall_mm DESC NULLS LAST LIMIT 5;"
        ))
        top_rain_rows = top_rain_res.fetchall()
        print("\nQuery 3: SELECT date, rainfall_mm, temp_avg_c FROM weather_daily ORDER BY rainfall_mm DESC NULLS LAST LIMIT 5;\nResult:")
        for r in top_rain_rows:
            print(f"  Date: {r[0]}, rainfall_mm: {r[1]}, temp_avg_c: {r[2]}")

if __name__ == "__main__":
    asyncio.run(ingest_weather())
