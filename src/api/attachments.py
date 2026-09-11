from fastapi import APIRouter
from pydantic import BaseModel, Field

from src.schemas.ask import AttachmentInput
from src.services.attachment_service import AttachmentService

router = APIRouter(prefix="/attachments", tags=["Attachments"])


class ResolveAttachmentRequest(BaseModel):
    object_key: str = Field(..., alias="objectKey")
    file_name: str = Field(..., alias="fileName")
    mime_type: str = Field(..., alias="mimeType")


class ResolveAttachmentResponse(BaseModel):
    file_name: str
    mime_type: str
    is_image: bool
    extracted_text: str | None
    error: str | None


@router.post("/resolve", response_model=ResolveAttachmentResponse)
def resolve_attachment(payload: ResolveAttachmentRequest) -> ResolveAttachmentResponse:
    """Tải + parse/OCR (nếu cần) 1 file đính kèm NGAY LÚC người dùng chọn
    file ở composer — trước khi biết họ có thực sự bấm Send hay không. NestJS
    gọi endpoint này ngay sau khi upload xong lên Minio (xem
    chat-attachment.service.ts::uploadAttachment), rồi giữ lại
    `extracted_text` để gửi kèm lúc Send (AttachmentInput.resolved_text) —
    nhờ vậy AttachmentService.resolve() ở lượt chat thật KHÔNG phải tải/OCR
    lại lần nữa (xem attachment_service.py::AttachmentService.resolve_one).

    Tái dùng thẳng AttachmentService.resolve_one() — không viết lại logic
    parse/OCR/fail-soft, đây chỉ là 1 lớp vỏ HTTP mỏng quanh nó.
    """
    resolved = AttachmentService().resolve_one(
        AttachmentInput(
            objectKey=payload.object_key,
            fileName=payload.file_name,
            mimeType=payload.mime_type,
        )
    )
    return ResolveAttachmentResponse(
        file_name=resolved.file_name,
        mime_type=resolved.mime_type,
        is_image=resolved.image_bytes is not None,
        extracted_text=resolved.extracted_text,
        error=resolved.error,
    )
