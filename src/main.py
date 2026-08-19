from fastapi import FastAPI

from src.api.ask import router as ask_router
from src.api.health import router as health_router
from src.core.config import get_settings
from src.api.ingestion import router as ingestion_router
from src.api.title import router as title_router

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
)

app.include_router(health_router)
app.include_router(ingestion_router)
app.include_router(ask_router)
app.include_router(title_router)