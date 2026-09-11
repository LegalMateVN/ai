from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from src.api.sse import format_sse_event
from src.schemas.title import GenerateTitleRequest, GenerateTitleResponse
from src.services.generation_service import GenerationService

router = APIRouter(prefix="/titles", tags=["Titles"])


@router.post("", response_model=GenerateTitleResponse)
def generate_title(payload: GenerateTitleRequest) -> GenerateTitleResponse:
    service = GenerationService(payload.gemini_provider, payload.gemini_model)
    title = service.generate_title(payload.question, payload.answer, payload.language)
    return GenerateTitleResponse(title=title, token_usage=service.last_usage)


@router.post("/stream")
def generate_title_stream(payload: GenerateTitleRequest) -> StreamingResponse:
    service = GenerationService(payload.gemini_provider, payload.gemini_model)

    def event_source():
        for text_chunk in service.generate_title_stream(
            payload.question, payload.answer, payload.language
        ):
            yield format_sse_event({"type": "chunk", "text": text_chunk})
        yield format_sse_event(
            {"type": "done", "token_usage": service.last_usage.model_dump()}
        )

    return StreamingResponse(event_source(), media_type="text/event-stream")
