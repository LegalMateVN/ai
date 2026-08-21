from typing import Any

from pydantic import BaseModel


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    # Embedding API của Gemini không trả token count, chỉ trả số ký tự được
    # tính phí — giữ riêng field này, không gộp lẫn vào total_tokens để
    # tránh hiểu nhầm là cùng đơn vị.
    embedding_characters: int = 0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            embedding_characters=self.embedding_characters + other.embedding_characters,
        )


def usage_from_response(usage_metadata: Any) -> TokenUsage:
    """Chuyển usage_metadata trả về từ generate_content/generate_content_stream
    của Gemini thành TokenUsage. completion_tokens gồm cả thoughts_token_count
    (token "suy nghĩ" nội bộ của model — không hiện trong text trả lời nhưng
    vẫn bị tính phí), total_tokens lấy thẳng total_token_count từ API thay vì
    tự cộng lại để tránh lệch nếu Gemini tính thêm loại token khác sau này.
    """
    if usage_metadata is None:
        return TokenUsage()

    completion_tokens = (usage_metadata.candidates_token_count or 0) + (
        usage_metadata.thoughts_token_count or 0
    )

    return TokenUsage(
        prompt_tokens=usage_metadata.prompt_token_count or 0,
        completion_tokens=completion_tokens,
        total_tokens=usage_metadata.total_token_count or 0,
    )
