from fastapi import APIRouter

from src.schemas.title import GenerateTitleRequest, GenerateTitleResponse
from src.services.generation_service import GenerationService

router = APIRouter(prefix="/titles", tags=["Titles"])


@router.post("", response_model=GenerateTitleResponse)
def generate_title(payload: GenerateTitleRequest) -> GenerateTitleResponse:
    title = GenerationService().generate_title(payload.question, payload.answer)
    return GenerateTitleResponse(title=title)
