from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from google.genai import types
from google.genai.types import ContentListUnion

from src.schemas.ask import AttachmentInput
from src.services.minio_service import MinioService
from src.services.parsers.parser_factory import DocumentParserFactory

# Cap on how many attachments are processed in parallel per request —
# matches MAX_ATTACHMENTS_PER_MESSAGE on the NestJS side
# (backend/.../create-message.dto.ts), doesn't need to be any wider since
# the BE already caps a message at 5 files max.
MAX_PARALLEL_ATTACHMENTS = 5

# Truncates text extracted from an attachment if it's too long — prevents
# one large file (a multi-page PDF) from eating the entire prompt budget,
# crowding out both [PROVIDED DOCUMENTS] and the conversation history.
# Doesn't need to be exact, just enough context for most real-world
# questions (a contract/document a few pages long).
MAX_ATTACHMENT_TEXT_CHARS = 20_000

# Placeholder shown to the model when an attachment fails to read — does
# NOT stop the whole answer just because one file is broken (fail-soft,
# the same philosophy as generation_service.py/ask_service.py: a local
# failure must not propagate to the whole response).
_UNREADABLE_TEXT_TEMPLATE = "(Không đọc được nội dung tệp này: {reason})"


class ResolvedAttachment(NamedTuple):
    file_name: str
    mime_type: str
    # Set when it's an image — sent straight to Gemini via
    # types.Part.from_bytes, no OCR (Gemini reads images directly better,
    # see generation_service.py).
    image_bytes: bytes | None
    # Set when it's a document (PDF/DOCX/TXT) — extracted text, truncated
    # if needed, ready to insert directly into the prompt.
    extracted_text: str | None
    # Set when downloading/parsing/OCR failed (keeps the reason) —
    # extracted_text at that point is the placeholder shown to the model,
    # while this field is for the caller (the /attachments/resolve
    # endpoint) that wants to know WHETHER there was an error without
    # matching against the placeholder text. Not used in
    # generate/intent_guard (both only need extracted_text).
    error: str | None = None
    # Attached to an earlier message of the session, not to the question
    # being asked now (AskService._resolve_attachments): the prompt labels
    # it so (build_multimodal_contents) and the photo lookup prefers the
    # new one (AskService._image_sources).
    earlier: bool = False


class AttachmentService:
    def __init__(self) -> None:
        self.minio_service = MinioService()

    def resolve(
        self, attachments: list[AttachmentInput]
    ) -> list[ResolvedAttachment]:
        # Runs in parallel ACROSS attachments (not with intent_guard —
        # intent_guard now NEEDS the resolve() result to classify
        # attachments, see GUARD_PROMPT_TEMPLATE, so it can't run in
        # parallel with this). OCR (if any, a scanned PDF) runs tesseract
        # via an external subprocess, which doesn't hold Python's GIL, so
        # several files OCR-ing at once still make real use of multiple
        # CPU cores — avoids the case of sending 3-5 scanned PDFs and
        # having them OCR sequentially, stacking up wait time. `map()`
        # preserves the original order (matching the order in the prompt).
        if len(attachments) <= 1:
            return [self.resolve_one(a) for a in attachments]

        with ThreadPoolExecutor(
            max_workers=min(len(attachments), MAX_PARALLEL_ATTACHMENTS)
        ) as executor:
            return list(executor.map(self.resolve_one, attachments))

    def resolve_one(self, attachment: AttachmentInput) -> ResolvedAttachment:
        # Already resolved at attach time (see
        # AttachmentInput.resolved_text) — skip downloading + parsing/OCR
        # entirely, use the existing text directly. Only applies to
        # documents (an image always needs its real bytes, there's no
        # "already resolved" concept for it).
        if (
            attachment.resolved_text is not None
            and not attachment.mime_type.startswith("image/")
        ):
            text = attachment.resolved_text[:MAX_ATTACHMENT_TEXT_CHARS]
            return ResolvedAttachment(
                file_name=attachment.file_name,
                mime_type=attachment.mime_type,
                image_bytes=None,
                extracted_text=text,
            )

        try:
            content = self.minio_service.get_file_bytes(attachment.object_key)
        except Exception as exc:
            print(f"[attachment] Không tải được {attachment.file_name}: {exc}")
            return ResolvedAttachment(
                file_name=attachment.file_name,
                mime_type=attachment.mime_type,
                image_bytes=None,
                extracted_text=_UNREADABLE_TEXT_TEMPLATE.format(reason=str(exc)),
                error=str(exc),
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
            # DocumentParserFactory picks a parser by FILE EXTENSION (not
            # mime_type) — see parser_factory.py. LegalTextNormalizer is
            # NOT called here: that normalizer applies structure fixes
            # specific to legal text (numbering articles/clauses...), which
            # doesn't fit an arbitrary attachment.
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
                error=str(exc),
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
    """Combines `prompt` text with attachments into the `contents` sent to
    Gemini — shared by both GenerationService (answering) and
    IntentGuardService (classifying), so both actually "see" the
    attachment's content instead of just knowing it exists.

    No attachments: returns `prompt` as-is — no behavior change for all
    the traffic with nothing attached. With attachments: images are sent
    as raw bytes via `types.Part.from_bytes` (Gemini reads images
    directly, no OCR); documents are appended to the end of the prompt
    text. `text_char_limit` truncates further for a purpose that does NOT
    need the full content (e.g. intent_guard only needs enough to
    recognize the topic, not the whole text) — None means keep whatever
    length AttachmentService.resolve() already truncated it to (used for
    generating the real answer).
    """
    if not attachments:
        return prompt

    # Several photos, or files carried over from earlier messages: each one
    # is labelled with its number and whether it came with this question,
    # so "ảnh thứ 3" and "vụ này" point at the right one. A single file of
    # a first message keeps the plain form.
    labelled = any(a.earlier for a in attachments) or (
        sum(a.image_bytes is not None for a in attachments) > 1
    )
    contents: list = [prompt]
    image_number = 0
    for attachment in attachments:
        when = "gửi ở tin nhắn trước" if attachment.earlier else "gửi kèm câu hỏi hiện tại"
        if attachment.image_bytes is not None:
            image_number += 1
            if labelled:
                contents.append(f"[ẢNH {image_number} — {when}]")
            contents.append(
                types.Part.from_bytes(
                    data=attachment.image_bytes, mime_type=attachment.mime_type
                )
            )
        else:
            text = attachment.extracted_text or ""
            if text_char_limit is not None:
                text = text[:text_char_limit]
            name = f"{attachment.file_name} — {when}" if labelled else attachment.file_name
            contents[0] = f"{contents[0]}\n\n[TỆP ĐÍNH KÈM: {name}]\n{text}"
    return contents
