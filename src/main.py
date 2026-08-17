from fastapi import FastAPI

from src.api.health import router as health_router
from src.core.config import get_settings
from src.api.ingestion import router as ingestion_router

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
)

app.include_router(health_router)
app.include_router(ingestion_router)