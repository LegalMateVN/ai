from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from src.api.sse import format_sse_event
from src.schemas.ask import AskRequest, AskResponse
from src.services.ask_service import AskService

router = APIRouter(prefix="/ask", tags=["Ask"])


@router.post("", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    return AskService(payload.gemini_provider, payload.gemini_model).ask(
        question=payload.question,
        history=payload.history,
        target_words=payload.target_words,
        max_output_tokens=payload.max_output_tokens,
        style_key=payload.style_key,
        attachments=payload.attachments,
        practice_areas=payload.practice_areas,
        history_summary=payload.history_summary,
        persona=payload.persona,
        data_token=payload.data_token,
        thinking_level=payload.requested_thinking_level,
        asker_name=payload.asker_name,
    )


@router.post("/stream")
def ask_stream(payload: AskRequest) -> StreamingResponse:
    def event_source():
        for event in AskService(
            payload.gemini_provider, payload.gemini_model
        ).ask_stream(
            payload.question,
            payload.history,
            payload.target_words,
            payload.max_output_tokens,
            payload.style_key,
            payload.attachments,
            payload.practice_areas,
            payload.history_summary,
            payload.persona,
            payload.data_token,
            payload.requested_thinking_level,
            payload.asker_name,
        ):
            yield format_sse_event(event)

    return StreamingResponse(event_source(), media_type="text/event-stream")
