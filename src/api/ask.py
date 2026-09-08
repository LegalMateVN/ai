from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from src.api.sse import format_sse_event
from src.schemas.ask import AskRequest, AskResponse
from src.services.ask_service import AskService

router = APIRouter(prefix="/ask", tags=["Ask"])


@router.post("", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    return AskService().ask(
        question=payload.question,
        history=payload.history,
        thinking_budget=payload.thinking_budget,
        max_output_tokens=payload.max_output_tokens,
        prompt_guidance=payload.prompt_guidance,
        attachments=payload.attachments,
    )


@router.post("/stream")
def ask_stream(payload: AskRequest) -> StreamingResponse:
    def event_source():
        for event in AskService().ask_stream(
            payload.question,
            payload.history,
            payload.thinking_budget,
            payload.max_output_tokens,
            payload.prompt_guidance,
            payload.attachments,
        ):
            yield format_sse_event(event)

    return StreamingResponse(event_source(), media_type="text/event-stream")
