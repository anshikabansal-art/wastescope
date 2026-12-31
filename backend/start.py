import subprocess
import sys
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("startup")

def run_migrations():
    logger.info("Running database migrations (alembic upgrade head)...")
    result = subprocess.run(["alembic", "upgrade", "head"], check=False)
    if result.returncode != 0:
        logger.error(f"Alembic migration failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    logger.info("Alembic migrations completed successfully.")

if __name__ == "__main__":
    run_migrations()
    logger.info("Starting Uvicorn web server...")
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000)
