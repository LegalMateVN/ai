import sys

from fastapi import FastAPI

from src.api.ask import router as ask_router

# Windows' default console uses a codepage (e.g. cp1252) that can't encode
# the Vietnamese text in the print() error logs scattered across the
# codebase — without reconfiguring, that very print() call inside an
# except block would crash, swallowing the original error and breaking a
# response that's mid-stream.
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
from src.api.attachments import router as attachments_router
from src.api.health import router as health_router
from src.api.history_summary import router as history_summary_router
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
app.include_router(attachments_router)
app.include_router(history_summary_router)
