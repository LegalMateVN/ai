import sys

from fastapi import FastAPI

from src.api.ask import router as ask_router

# Console mặc định trên Windows dùng codepage (vd cp1252), không encode được
# tiếng Việt trong các câu print() log lỗi rải rác trong codebase — không
# reconfigure sẽ khiến chính lệnh print() trong except crash, nuốt mất lỗi
# gốc và làm hỏng response đang stream dở.
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
from src.api.attachments import router as attachments_router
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
app.include_router(attachments_router)