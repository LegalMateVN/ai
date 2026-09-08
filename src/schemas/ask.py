from enum import StrEnum

from pydantic import BaseModel, Field

from src.schemas.token_usage import TokenUsage


class ChatRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class ChatTurn(BaseModel):
    role: ChatRole
    content: str


class AttachmentInput(BaseModel):
    # object_key trỏ tới file NestJS đã upload sẵn lên Minio (bucket dùng
    # chung — xem ai/src/services/minio_service.py) — AI service tự tải bytes
    # bằng key này, không nhận bytes/base64 qua HTTP để tránh phình payload
    # giữa 2 service (xem AttachmentService.resolve).
    object_key: str = Field(..., alias="objectKey")
    file_name: str = Field(..., alias="fileName")
    mime_type: str = Field(..., alias="mimeType")
    # Text đã được NestJS resolve sẵn NGAY LÚC đính kèm (xem
    # api/attachments.py::resolve_attachment, gọi lúc chọn file, trước khi
    # gửi tin) — có giá trị thì AttachmentService.resolve() bỏ qua hẳn bước
    # tải + parse/OCR lại (chậm với PDF scan), dùng thẳng text này. Không áp
    # dụng cho ảnh (ảnh luôn cần tải bytes thật lúc generate).
    resolved_text: str | None = Field(None, alias="resolvedText")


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
    # Trần TỔNG token cho 1 lượt (max_output_tokens) — thinking_budget và câu
    # trả lời hiển thị CÙNG CHIA SẺ quỹ này (đã kiểm chứng bằng test gọi
    # Gemini API thật: ép thinking_budget=2000 với max_output_tokens=60 ra
    # response rỗng hoàn toàn — KHÔNG PHẢI 2 quỹ cộng dồn riêng biệt như tưởng
    # ban đầu). KHÔNG tính prompt_tokens — phần đó do nội dung tài liệu/lịch
    # sử quyết định, không có cách nào "giới hạn" nó qua tham số API.
    max_output_tokens: int = 2048
    # Hướng dẫn phong cách trả lời admin tự viết cho mức đang chọn (vd "Suy
    # nghĩ đơn giản, đi thẳng vào trọng tâm") — LUÔN được ghép THÊM vào hướng
    # dẫn độ dài tự động quy đổi từ (max_output_tokens - thinking_budget),
    # không thay thế. None/rỗng = chỉ dùng hướng dẫn độ dài tự động. Xem
    # GenerationService._build_length_guidance.
    prompt_guidance: str | None = None
    # File/ảnh người dùng đính kèm CÙNG câu hỏi hiện tại — dùng ở CẢ bước
    # intent_guard (phân loại có xét nội dung đính kèm, xem
    # IntentGuardService.classify) LẪN generate (xem AskService._generate_node).
    # KHÔNG ảnh hưởng retrieval (hybrid_search/rerank chỉ dựa vào câu hỏi).
    # Rỗng = hành vi y hệt trước khi có tính năng này.
    attachments: list[AttachmentInput] = []


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = []
    status: AskStatus
    token_usage: TokenUsage = TokenUsage()
    # Ngôn ngữ phát hiện được từ câu hỏi (vd "Vietnamese", "English") — NestJS
    # truyền lại đúng giá trị này khi gọi /titles để tiêu đề cuộc trò chuyện
    # cũng theo ngôn ngữ đó, khỏi phải phát hiện lại lần nữa.
    language: str = "Vietnamese"
