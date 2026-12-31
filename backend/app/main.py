from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging
from app.api.routes import router as api_router, get_yolo_model, get_veto_model
from app.api.alert_routes import router as alert_router
from app.db.session import init_db_with_retry

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db_with_retry()
    get_yolo_model()
    try:
        get_veto_model()
    except Exception as e:
        logger.warning(f"Error initializing veto model at startup: {e}")
    yield

app = FastAPI(title="WasteScope API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost",
        "*"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api")
app.include_router(alert_router, prefix="/api")
