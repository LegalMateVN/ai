from enum import StrEnum

from pydantic import BaseModel, Field

from src.core.gemini_provider import GeminiProvider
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
    # Số từ mục tiêu cho câu trả lời — gắn theo preset độ dài admin chọn
    # (ThinkingLevel.targetWords bên backend), dùng để build câu hướng dẫn độ
    # dài (xem GenerationService._build_length_guidance). KHÔNG còn quy đổi
    # từ token nữa — xem max_output_tokens bên dưới.
    target_words: int = 300
    # Trần TỔNG token AN TOÀN cho 1 lượt (max_output_tokens) — thinking_config
    # dùng AUTOMATIC (thinking_budget=-1, để Gemini tự quyết định suy nghĩ
    # bao nhiêu, không ép trần riêng nữa — đã benchmark thật: ép trần cứng dễ
    # khiến model bị cắt suy nghĩ giữa chừng). max_output_tokens vẫn là trần
    # DUY NHẤT, và là thứ NGĂN câu trả lời bị cắt cụt khi thinking dùng nhiều
    # — phải đủ rộng (xem ThinkingLevel.maxOutputTokens, sàn tối thiểu 4096).
    # KHÔNG tính prompt_tokens — phần đó do nội dung tài liệu/lịch sử quyết
    # định, không có cách nào "giới hạn" nó qua tham số API.
    max_output_tokens: int = 2048
    # Phong cách trả lời — ENUM CỐ ĐỊNH ("neutral"/"formal"/"friendly", xem
    # GenerationService.STYLE_PROMPT_FRAGMENTS), KHÔNG PHẢI text tự do như
    # trước (rủi ro tiêm prompt qua field admin tự viết). LUÔN được ghép
    # THÊM vào hướng dẫn độ dài tự động, không thay thế. None = "neutral".
    style_key: str | None = None
    # File/ảnh người dùng đính kèm CÙNG câu hỏi hiện tại — dùng ở CẢ bước
    # intent_guard (phân loại có xét nội dung đính kèm, xem
    # IntentGuardService.classify) LẪN generate (xem AskService._generate_node).
    # KHÔNG ảnh hưởng retrieval (hybrid_search/rerank chỉ dựa vào câu hỏi).
    # Rỗng = hành vi y hệt trước khi có tính năng này.
    attachments: list[AttachmentInput] = []
    # Kênh gọi Gemini (AI Studio API key hay Vertex AI/GCP credit) — NestJS
    # resolve từ bảng GeminiProviderSettings (admin đổi live) rồi gửi kèm mỗi
    # request. None = dùng default_gemini_provider tĩnh của AI service (xem
    # src/core/config.py), chỉ xảy ra với caller cũ chưa gửi field này.
    gemini_provider: GeminiProvider | None = None
    # Tên model Gemini thật sự dùng để trả lời (vd "gemini-2.5-flash",
    # "gemini-3.8-flash") — admin chọn RIÊNG cho từng provider ở trang quản
    # trị (GeminiProviderSettings.aiStudioModel/vertexAiModel), NestJS resolve
    # đúng model khớp với gemini_provider đang chọn rồi gửi kèm. None = dùng
    # default_gemini_model tĩnh (chỉ xảy ra với caller cũ chưa gửi field này).
    gemini_model: str | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = []
    status: AskStatus
    token_usage: TokenUsage = TokenUsage()
    # Ngôn ngữ phát hiện được từ câu hỏi (vd "Vietnamese", "English") — NestJS
    # truyền lại đúng giá trị này khi gọi /titles để tiêu đề cuộc trò chuyện
    # cũng theo ngôn ngữ đó, khỏi phải phát hiện lại lần nữa.
    language: str = "Vietnamese"
