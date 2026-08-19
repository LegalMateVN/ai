from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from src.api.sse import format_sse_event
from src.schemas.ask import AskRequest, AskResponse
from src.services.ask_service import AskService

router = APIRouter(prefix="/ask", tags=["Ask"])


@router.post("", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    return AskService().ask(question=payload.question, history=payload.history)


@router.post("/stream")
def ask_stream(payload: AskRequest) -> StreamingResponse:
    def event_source():
        for event in AskService().ask_stream(payload.question, payload.history):
            yield format_sse_event(event)

    return StreamingResponse(event_source(), media_type="text/event-stream")
