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
    """Downloads + parses/OCRs (if needed) an attachment RIGHT WHEN the
    user picks the file in the composer — before knowing whether they'll
    actually hit Send. NestJS calls this endpoint right after finishing
    the upload to Minio (see
    chat-attachment.service.ts::uploadAttachment), then keeps
    `extracted_text` to send along at Send time
    (AttachmentInput.resolved_text) — so AttachmentService.resolve() on the
    real chat turn does NOT have to download/OCR it again (see
    attachment_service.py::AttachmentService.resolve_one).

    Reuses AttachmentService.resolve_one() directly — doesn't reimplement
    the parse/OCR/fail-soft logic, this is just a thin HTTP wrapper around
    it.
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
