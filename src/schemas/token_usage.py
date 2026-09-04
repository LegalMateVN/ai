from typing import Any

from pydantic import BaseModel


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    # Chỉ token của phần chữ thật sự hiển thị cho người dùng — KHÔNG gồm
    # thinking_tokens (xem field bên dưới). Trước đây gộp chung vào 1 field
    # "completion_tokens" theo đúng cách OpenAI tính phí reasoning model,
    # nhưng tách riêng cho rõ ràng vì dự án đang phát triển, chưa có dữ liệu
    # cũ cần giữ tương thích.
    answer_tokens: int = 0
    # Token model dùng để "suy nghĩ" nội bộ trước khi trả lời (Gemini
    # thinking_config.thinking_budget) — không hiện trong answer nhưng vẫn bị
    # tính phí như output token. 0 nếu thinking bị tắt hoặc model không hỗ trợ.
    thinking_tokens: int = 0
    # Lấy thẳng total_token_count từ API, KHÔNG tự cộng 3 field trên lại — để
    # không lệch nếu Gemini tính thêm loại token khác (cache, tool-call...)
    # sau này mà code ở đây chưa kịp cập nhật.
    total_tokens: int = 0
    # Embedding API của Gemini không trả token count, chỉ trả số ký tự được
    # tính phí — giữ riêng field này, không gộp lẫn vào total_tokens để
    # tránh hiểu nhầm là cùng đơn vị.
    embedding_characters: int = 0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            answer_tokens=self.answer_tokens + other.answer_tokens,
            thinking_tokens=self.thinking_tokens + other.thinking_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            embedding_characters=self.embedding_characters + other.embedding_characters,
        )


def usage_from_response(usage_metadata: Any) -> TokenUsage:
    """Chuyển usage_metadata trả về từ generate_content/generate_content_stream
    của Gemini thành TokenUsage.
    """
    if usage_metadata is None:
        return TokenUsage()

    return TokenUsage(
        prompt_tokens=usage_metadata.prompt_token_count or 0,
        answer_tokens=usage_metadata.candidates_token_count or 0,
        thinking_tokens=usage_metadata.thoughts_token_count or 0,
        total_tokens=usage_metadata.total_token_count or 0,
    )
