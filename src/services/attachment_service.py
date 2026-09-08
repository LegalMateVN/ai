from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from google.genai import types
from google.genai.types import ContentListUnion

from src.schemas.ask import AttachmentInput
from src.services.minio_service import MinioService
from src.services.parsers.parser_factory import DocumentParserFactory

# Trần số file đính kèm xử lý song song trong 1 request — khớp
# MAX_ATTACHMENTS_PER_MESSAGE bên NestJS (backend/.../create-message.dto.ts),
# không cần rộng hơn vì BE đã chặn 1 tin nhắn tối đa 5 file.
MAX_PARALLEL_ATTACHMENTS = 5

# Cắt bớt text trích từ file đính kèm nếu quá dài — tránh 1 file lớn (PDF
# nhiều trang) chiếm hết ngân sách prompt, đè luôn cả [TÀI LIỆU CUNG CẤP] và
# lịch sử hội thoại. Không cần chính xác tuyệt đối, chỉ cần đủ ngữ cảnh cho
# phần lớn câu hỏi thực tế (hợp đồng/văn bản vài trang).
MAX_ATTACHMENT_TEXT_CHARS = 20_000

# Placeholder hiển thị cho model khi 1 file đính kèm đọc lỗi — KHÔNG dừng cả
# câu trả lời chỉ vì 1 file hỏng (fail-soft, cùng triết lý với
# generation_service.py/ask_service.py: lỗi cục bộ không được lan ra toàn bộ
# response).
_UNREADABLE_TEXT_TEMPLATE = "(Không đọc được nội dung tệp này: {reason})"


class ResolvedAttachment(NamedTuple):
    file_name: str
    mime_type: str
    # Có giá trị nếu là ảnh — gửi thẳng cho Gemini qua types.Part.from_bytes,
    # không OCR (Gemini đọc ảnh trực tiếp tốt hơn, xem generation_service.py).
    image_bytes: bytes | None
    # Có giá trị nếu là văn bản (PDF/DOCX/TXT) — text đã trích + cắt bớt nếu
    # cần, sẵn sàng chèn thẳng vào prompt.
    extracted_text: str | None


class AttachmentService:
    def __init__(self) -> None:
        self.minio_service = MinioService()

    def resolve(
        self, attachments: list[AttachmentInput]
    ) -> list[ResolvedAttachment]:
        # Chạy song song GIỮA các file đính kèm (không phải với intent_guard
        # — intent_guard giờ CẦN kết quả resolve() để phân loại đính kèm, xem
        # GUARD_PROMPT_TEMPLATE, nên không thể song song với nó). OCR (nếu có,
        # PDF scan) chạy tesseract qua subprocess ngoài, không giữ GIL Python,
        # nên vài file OCR cùng lúc vẫn tận dụng được nhiều lõi CPU thật —
        # tránh trường hợp gửi 3-5 PDF scan bị OCR tuần tự, cộng dồn thời gian
        # chờ. `map()` giữ đúng thứ tự ban đầu (khớp thứ tự trong prompt).
        if len(attachments) <= 1:
            return [self._resolve_one(a) for a in attachments]

        with ThreadPoolExecutor(
            max_workers=min(len(attachments), MAX_PARALLEL_ATTACHMENTS)
        ) as executor:
            return list(executor.map(self._resolve_one, attachments))

    def _resolve_one(self, attachment: AttachmentInput) -> ResolvedAttachment:
        try:
            content = self.minio_service.get_file_bytes(attachment.object_key)
        except Exception as exc:
            print(f"[attachment] Không tải được {attachment.file_name}: {exc}")
            return ResolvedAttachment(
                file_name=attachment.file_name,
                mime_type=attachment.mime_type,
                image_bytes=None,
                extracted_text=_UNREADABLE_TEXT_TEMPLATE.format(reason=str(exc)),
            )

        if attachment.mime_type.startswith("image/"):
            return ResolvedAttachment(
                file_name=attachment.file_name,
                mime_type=attachment.mime_type,
                image_bytes=content,
                extracted_text=None,
            )

        return self._resolve_document(attachment, content)

    def _resolve_document(
        self, attachment: AttachmentInput, content: bytes
    ) -> ResolvedAttachment:
        try:
            # DocumentParserFactory chọn parser theo ĐUÔI FILE (không phải
            # mime_type) — xem parser_factory.py. Không gọi LegalTextNormalizer
            # ở đây: normalizer chỉnh cấu trúc riêng cho văn bản luật (đánh số
            # điều/khoản...), không phù hợp cho file đính kèm bất kỳ.
            parser = DocumentParserFactory.get_parser(attachment.file_name)
            parsed = parser.parse(content)
        except Exception as exc:
            print(
                f"[attachment] Không đọc được nội dung {attachment.file_name}: {exc}"
            )
            return ResolvedAttachment(
                file_name=attachment.file_name,
                mime_type=attachment.mime_type,
                image_bytes=None,
                extracted_text=_UNREADABLE_TEXT_TEMPLATE.format(reason=str(exc)),
            )

        text = parsed.text[:MAX_ATTACHMENT_TEXT_CHARS]
        return ResolvedAttachment(
            file_name=attachment.file_name,
            mime_type=attachment.mime_type,
            image_bytes=None,
            extracted_text=text,
        )


def build_multimodal_contents(
    prompt: str,
    attachments: list[ResolvedAttachment] | None,
    *,
    text_char_limit: int | None = None,
) -> ContentListUnion:
    """Ghép `prompt` text với các file đính kèm thành `contents` gửi Gemini —
    dùng chung cho cả GenerationService (trả lời) và IntentGuardService
    (phân loại), để cả 2 đều "thấy" đúng nội dung đính kèm thay vì chỉ biết
    có tồn tại hay không.

    Không có attachment: trả về đúng `prompt` string — hành vi không đổi cho
    toàn bộ traffic không đính kèm gì. Có attachment: ảnh gửi thẳng bytes qua
    `types.Part.from_bytes` (Gemini đọc ảnh trực tiếp, không OCR); văn bản
    nối thêm vào cuối prompt text. `text_char_limit` cắt ngắn thêm cho mục
    đích KHÔNG cần đọc hết nội dung (vd intent_guard chỉ cần đủ để nhận diện
    chủ đề, không cần toàn văn) — None nghĩa là giữ nguyên độ dài đã được
    AttachmentService.resolve() cắt sẵn (dùng cho generate câu trả lời thật).
    """
    if not attachments:
        return prompt

    contents: list = [prompt]
    for attachment in attachments:
        if attachment.image_bytes is not None:
            contents.append(
                types.Part.from_bytes(
                    data=attachment.image_bytes, mime_type=attachment.mime_type
                )
            )
        else:
            text = attachment.extracted_text or ""
            if text_char_limit is not None:
                text = text[:text_char_limit]
            contents[0] = (
                f"{contents[0]}\n\n[TỆP ĐÍNH KÈM: {attachment.file_name}]\n{text}"
            )
    return contents
