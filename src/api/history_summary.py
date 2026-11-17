from fastapi import APIRouter, HTTPException

from src.schemas.history_summary import (
    SummarizeHistoryRequest,
    SummarizeHistoryResponse,
)
from src.services.chat_history import format_turns
from src.services.generation_service import GenerationService

router = APIRouter(prefix="/summarize-history", tags=["History summary"])


@router.post("", response_model=SummarizeHistoryResponse)
def summarize_history(payload: SummarizeHistoryRequest) -> SummarizeHistoryResponse:
    """Folds the turns that just left a session's recent window into its
    rolling summary. The backend calls this in the background after saving
    an answer and stores the result on the chat session; it is sent back
    with each question as AskRequest.history_summary.

    502 when Gemini fails: the backend keeps the old summary and catches
    up on its next try.
    """
    if not payload.turns:
        return SummarizeHistoryResponse(summary=(payload.old_summary or "").strip())

    service = GenerationService(payload.gemini_provider)
    try:
        summary = service.summarize_history(
            payload.old_summary, format_turns(payload.turns), payload.language
        )
    except Exception as exc:  # noqa: BLE001 — any Gemini failure
        print(f"Lỗi summarize history: {exc}")
        raise HTTPException(status_code=502, detail="Summarize history failed")
    return SummarizeHistoryResponse(summary=summary, token_usage=service.last_usage)
