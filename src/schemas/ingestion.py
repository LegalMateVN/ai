from typing import Any
from pydantic import BaseModel, Field


class ParsedPage(BaseModel):
    page_number: int | None = None
    text: str


class ParsedDocument(BaseModel):
    text: str
    pages: list[ParsedPage]

class LegalChunk(BaseModel):
    content: str
    metadata: dict[str, Any]

class IngestDocumentRequest(BaseModel):
    document_id: int = Field(..., alias="documentId")
    object_key: str = Field(..., alias="objectKey")
    original_file_name: str | None = Field(default=None, alias="originalFileName")
    title: str | None = None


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


class UpdateDocumentMetadataRequest(BaseModel):
    title: str


class UpdateDocumentMetadataResponse(BaseModel):
    document_id: int
    title: str
    postgres_updated: int
    elasticsearch_updated: int
