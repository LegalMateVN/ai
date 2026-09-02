from pydantic import BaseModel

from src.schemas.token_usage import TokenUsage


class GenerateTitleRequest(BaseModel):
    question: str
    answer: str
    # Ngôn ngữ đã phát hiện được từ /ask (state.language) — NestJS truyền lại
    # nguyên giá trị này để tiêu đề cùng ngôn ngữ với câu trả lời, khỏi phải
    # phát hiện lại lần nữa. Mặc định Vietnamese cho các caller cũ chưa gửi.
    language: str = "Vietnamese"


class GenerateTitleResponse(BaseModel):
    title: str
    token_usage: TokenUsage = TokenUsage()
