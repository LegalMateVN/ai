from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.core.gemini_provider import GeminiProvider

ValidityStatus = Literal["in_force", "expired", "partially_expired"]


class ParsedPage(BaseModel):
    page_number: int | None = None
    text: str


class ParsedDocument(BaseModel):
    text: str
    pages: list[ParsedPage]

class LegalChunk(BaseModel):
    content: str
    metadata: dict[str, Any]

class DocumentValidityFields(BaseModel):
    """Validity of a legal document (see services/document_validity.py).
    All optional: a backend that doesn't send them (older fe-be) ingests
    exactly as before. Accepts both camelCase (fe-be) and snake_case."""

    model_config = ConfigDict(populate_by_name=True)

    document_number: str | None = Field(default=None, alias="documentNumber")
    issued_date: date | None = Field(default=None, alias="issuedDate")
    effective_date: date | None = Field(default=None, alias="effectiveDate")
    expired_date: date | None = Field(default=None, alias="expiredDate")
    validity_status: ValidityStatus | None = Field(
        default=None, alias="validityStatus"
    )
    replaced_by: str | None = Field(default=None, alias="replacedBy")
    # Links between documents of the store, entered by the admin ("Liên
    # kết văn bản cũ" in fe-be): each entry is the other document's label
    # ("title (số hiệu)"). replaces / amends are set on the newer document,
    # amended_by on the older one (a replaced document gets replaced_by).
    replaces: list[str] | None = None
    amends: list[str] | None = None
    amended_by: list[str] | None = Field(default=None, alias="amendedBy")
    # The same amending links as document ids: labels are for the prompt,
    # they change with the title and two documents can share one. What the
    # search follows (amendment_resolver.py).
    amends_ids: list[int] | None = Field(default=None, alias="amendsIds")
    amended_by_ids: list[int] | None = Field(default=None, alias="amendedByIds")

    def validity_metadata(self, only_set: bool = False) -> dict[str, Any]:
        """The chunk metadata these fields map to (dates as ISO strings).
        only_set=True keeps just the fields present in the request — for a
        partial metadata update, where a missing field means "leave as is"
        and an explicit null means "clear"."""
        names = DocumentValidityFields.model_fields.keys()
        if only_set:
            names = [name for name in names if name in self.model_fields_set]
        result: dict[str, Any] = {}
        for name in names:
            value = getattr(self, name)
            if isinstance(value, date):
                value = value.isoformat()
            elif isinstance(value, str):
                value = value.strip() or None
            elif isinstance(value, list):
                value = [
                    item.strip() if isinstance(item, str) else item
                    for item in value
                    if (item.strip() if isinstance(item, str) else item is not None)
                ] or None
            result[name] = value
        return result


class IngestDocumentRequest(DocumentValidityFields):
    document_id: int = Field(..., alias="documentId")
    object_key: str = Field(..., alias="objectKey")
    original_file_name: str | None = Field(default=None, alias="originalFileName")
    title: str | None = None
    # The provider the admin picked in fe-be (/admin/ai-management), so the
    # chunks are embedded the way the chat is answered. An older fe-be that
    # doesn't send it gets DEFAULT_GEMINI_PROVIDER.
    gemini_provider: GeminiProvider | None = Field(default=None, alias="geminiProvider")


class IngestDocumentResponse(BaseModel):
    document_id: int
    source_file: str
    object_key: str
    total_chunks: int
    postgres_saved: int
    elasticsearch_saved: int
    title: str | None = None
    cancelled: bool = False


class DeleteDocumentChunksResponse(BaseModel):
    document_id: int
    postgres_deleted: int
    elasticsearch_deleted: int


class UpdateDocumentMetadataRequest(DocumentValidityFields):
    """Only the fields present in the body are changed. An older backend
    sends just {"title": ...}, which still works as before."""

    title: str | None = None


class UpdateDocumentMetadataResponse(BaseModel):
    document_id: int
    title: str | None = None
    updated_fields: list[str] = []
    postgres_updated: int
    elasticsearch_updated: int
