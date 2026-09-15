from pydantic import BaseModel

from src.core.gemini_provider import GeminiProvider
from src.schemas.token_usage import TokenUsage


class GenerateTitleRequest(BaseModel):
    question: str
    answer: str
    # The language detected from /ask (state.language) — NestJS passes this
    # value straight through so the title is in the same language as the
    # answer, without detecting it again. Defaults to Vietnamese for older
    # callers that don't send it.
    language: str = "Vietnamese"
    # See AskRequest.gemini_provider — NestJS passes back the exact
    # provider used for the matching /ask turn, so a single question-answer
    # turn doesn't accidentally split across 2 different billing channels
    # if the admin changes the setting right between the two calls.
    gemini_provider: GeminiProvider | None = None
    # See AskRequest.gemini_model — NestJS passes back the exact model used
    # for the matching /ask turn, for the same consistency reason as above.
    gemini_model: str | None = None


class GenerateTitleResponse(BaseModel):
    title: str
    token_usage: TokenUsage = TokenUsage()
