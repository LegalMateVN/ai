from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from src.api.sse import format_sse_event
from src.schemas.title import GenerateTitleRequest, GenerateTitleResponse
from src.services.generation_service import GenerationService

router = APIRouter(prefix="/titles", tags=["Titles"])


@router.post("", response_model=GenerateTitleResponse)
def generate_title(payload: GenerateTitleRequest) -> GenerateTitleResponse:
    title = GenerationService().generate_title(payload.question, payload.answer)
    return GenerateTitleResponse(title=title)


@router.post("/stream")
def generate_title_stream(payload: GenerateTitleRequest) -> StreamingResponse:
    def event_source():
        for text_chunk in GenerationService().generate_title_stream(
            payload.question, payload.answer
        ):
            yield format_sse_event({"type": "chunk", "text": text_chunk})
        yield format_sse_event({"type": "done"})

    return StreamingResponse(event_source(), media_type="text/event-stream")
