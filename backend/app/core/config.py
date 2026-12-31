from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "WasteScope API"
    DATABASE_URL: str = "postgresql+asyncpg://wastescope:wastescope@db:5432/wastescope"

    # Copernicus / Sentinel Hub API credentials
    COPERNICUS_CLIENT_ID: str = ""
    COPERNICUS_CLIENT_SECRET: str = ""
    SENTINELHUB_CLIENT_ID: str = ""
    SENTINELHUB_CLIENT_SECRET: str = ""

    # Municipal Notification & Advisory Alert System
    # Security Rule: Default settings send nothing and open no network connection
    MUNICIPAL_ALERT_ENABLED: bool = False
    MUNICIPAL_ALERT_ALLOWLIST: str = ""  # Comma-separated list of approved recipient email addresses
    MUNICIPAL_CHANNEL_TYPE: str = "NONE"  # Options: NONE, LOCAL_SINK, EMAIL
    MUNICIPAL_INTEGRATION_STATUS: str = "NOT_CONFIGURED"  # Options: NOT_CONFIGURED, TEST_SINK, LIVE_AUTHORIZED

    # Short Jump-Alert Rule & Test Mode (plain defaults, no secrets)
    ALERT_JUMP_RATIO: float = 2.0
    ALERT_MIN_JUMP: float = 20.0
    ALERT_MAX_WARDS_LISTED: int = 5
    ALERT_MIN_WARDS_FOR_EMAIL: int = 3
    ALERT_TEST_MODE: bool = True

    # Transport Credentials (loaded from .env only; never committed or logged)
    SMTP_HOST: Optional[str] = None
    SMTP_PORT: int = 587
    SMTP_USER: Optional[str] = None
    SMTP_PASSWORD: Optional[str] = None
    SMTP_USE_TLS: bool = True
    SMTP_FROM: Optional[str] = None

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()

