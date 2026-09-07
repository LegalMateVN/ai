from enum import StrEnum

from pydantic import BaseModel

from src.schemas.token_usage import TokenUsage


class ChatRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class ChatTurn(BaseModel):
    role: ChatRole
    content: str


class AskIntent(StrEnum):
    LEGAL = "LEGAL"
    UNSAFE = "UNSAFE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    PROMPT_INJECTION = "PROMPT_INJECTION"
    # Guard không phân loại được do lỗi hệ thống (Gemini hết quota/mất mạng...),
    # không phải do câu hỏi thật sự nằm ngoài phạm vi — tách riêng khỏi
    # OUT_OF_SCOPE để trả đúng thông báo cho người dùng.
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"


class AskStatus(StrEnum):
    ANSWERED = "answered"
    NO_CONTEXT = "no_context"
    UNSAFE = "unsafe"
    OUT_OF_SCOPE = "out_of_scope"
    PROMPT_INJECTION = "prompt_injection"
    ERROR = "error"
    SERVICE_UNAVAILABLE = "service_unavailable"


class Citation(BaseModel):
    # Số thứ tự khối "TÀI LIỆU n" gốc (xem AskService._build_reference) —
    # ổn định suốt 1 lượt hỏi-đáp, dùng để khớp marker "[[n]]" model chèn
    # inline trong answer với đúng citation này, KHÔNG phụ thuộc vị trí
    # trong mảng `citations` trả về (mảng có thể bị lọc/sắp lại thứ tự).
    index: int
    text: str
    content: str
    document_title: str | None = None
    article: str | None = None
    clause: str | None = None
    point: str | None = None
    source_file: str | None = None
    document_id: int | None = None
    score: float


class AskRequest(BaseModel):
    question: str
    history: list[ChatTurn] = []
    # Trần token cho bước "suy nghĩ" nội bộ của Gemini (thinking_config.
    # thinking_budget) — NestJS tự resolve số này từ bảng ThinkingLevels
    # (admin CRUD được) rồi gửi thẳng xuống đây; AI service không còn biết
    # khái niệm "level" nào cả, chỉ nhận đúng 1 số nguyên. 0 = tắt thinking.
    thinking_budget: int = 1024
    # Trần token cho CÂU TRẢ LỜI hiển thị (max_output_tokens) — tách riêng
    # khỏi thinking_budget vì đó là 2 tham số độc lập của Gemini. Cộng 2 số
    # này lại = tổng token AI được phép tự sinh ra cho 1 lượt (KHÔNG tính
    # prompt_tokens — phần đó chỉ do nội dung tài liệu/lịch sử quyết định,
    # không có cách nào "giới hạn" nó qua tham số API).
    max_output_tokens: int = 2048


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = []
    status: AskStatus
    token_usage: TokenUsage = TokenUsage()
    # Ngôn ngữ phát hiện được từ câu hỏi (vd "Vietnamese", "English") — NestJS
    # truyền lại đúng giá trị này khi gọi /titles để tiêu đề cuộc trò chuyện
    # cũng theo ngôn ngữ đó, khỏi phải phát hiện lại lần nữa.
    language: str = "Vietnamese"
