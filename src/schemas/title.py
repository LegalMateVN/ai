from pydantic import BaseModel

from src.schemas.token_usage import TokenUsage


class GenerateTitleRequest(BaseModel):
    question: str
    answer: str


class GenerateTitleResponse(BaseModel):
    title: str
    token_usage: TokenUsage = TokenUsage()
