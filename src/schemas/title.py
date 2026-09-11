from pydantic import BaseModel

from src.core.gemini_provider import GeminiProvider
from src.schemas.token_usage import TokenUsage


class GenerateTitleRequest(BaseModel):
    question: str
    answer: str
    # Ngôn ngữ đã phát hiện được từ /ask (state.language) — NestJS truyền lại
    # nguyên giá trị này để tiêu đề cùng ngôn ngữ với câu trả lời, khỏi phải
    # phát hiện lại lần nữa. Mặc định Vietnamese cho các caller cũ chưa gửi.
    language: str = "Vietnamese"
    # Xem AskRequest.gemini_provider — NestJS truyền lại đúng provider đã
    # dùng cho lượt /ask tương ứng, để 1 lượt hỏi-đáp không lỡ tách ra 2 kênh
    # billing khác nhau nếu admin đổi setting đúng lúc giữa 2 lệnh gọi.
    gemini_provider: GeminiProvider | None = None
    # Xem AskRequest.gemini_model — NestJS truyền lại đúng model đã dùng cho
    # lượt /ask tương ứng, cùng lý do nhất quán như trên.
    gemini_model: str | None = None


class GenerateTitleResponse(BaseModel):
    title: str
    token_usage: TokenUsage = TokenUsage()
