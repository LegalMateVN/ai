from fastapi import APIRouter

from src.schemas.ask import AskRequest, AskResponse
from src.services.ask_service import AskService

router = APIRouter(prefix="/ask", tags=["Ask"])


@router.post("", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    return AskService().ask(question=payload.question, history=payload.history)
