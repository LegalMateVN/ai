from pydantic import BaseModel

from src.core.gemini_provider import GeminiProvider
from src.schemas.ask import ChatTurn
from src.schemas.token_usage import TokenUsage


class SummarizeHistoryRequest(BaseModel):
    # The session's current rolling summary (None/empty the first time).
    old_summary: str | None = None
    # The turns that just left the recent window, oldest first — folded
    # into old_summary.
    turns: list[ChatTurn] = []
    # Language the user writes in (AskResponse.language), a hint only: the
    # summary is internal memory and is always written in Vietnamese.
    language: str | None = None
    # See AskRequest.gemini_provider — the summary itself always uses the
    # lite model (settings.intent_guard_model).
    gemini_provider: GeminiProvider | None = None


class SummarizeHistoryResponse(BaseModel):
    summary: str
    token_usage: TokenUsage = TokenUsage()
