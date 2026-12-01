from fastapi import APIRouter

from src.schemas.ingestion import (
    DeleteDocumentChunksResponse,
    IngestDocumentRequest,
    IngestDocumentResponse,
    UpdateDocumentMetadataRequest,
    UpdateDocumentMetadataResponse,
)
from src.services.ingestion_service import IngestionService

router = APIRouter(prefix="/ingestions", tags=["Ingestion"])


@router.post("/documents", response_model=IngestDocumentResponse)
def ingest_document(payload: IngestDocumentRequest) -> IngestDocumentResponse:
    result = IngestionService(payload.gemini_provider).ingest_minio_document(
        document_id=payload.document_id,
        object_key=payload.object_key,
        source_file=payload.original_file_name,
        title=payload.title,
        validity={
            key: value
            for key, value in payload.validity_metadata().items()
            if value is not None
        },
    )

    return IngestDocumentResponse(**result)


@router.delete(
    "/documents/{document_id}/chunks",
    response_model=DeleteDocumentChunksResponse,
)
def delete_document_chunks(document_id: int) -> DeleteDocumentChunksResponse:
    result = IngestionService().delete_document_chunks(document_id=document_id)

    return DeleteDocumentChunksResponse(**result)


@router.patch(
    "/documents/{document_id}/metadata",
    response_model=UpdateDocumentMetadataResponse,
)
def update_document_metadata(
    document_id: int,
    payload: UpdateDocumentMetadataRequest,
) -> UpdateDocumentMetadataResponse:
    """Changes the document's title and/or validity (số hiệu, ngày ban
    hành, ngày hiệu lực, ngày hết hiệu lực, tình trạng, văn bản thay thế)
    on all its chunks, without re-ingesting. Only fields present in the
    body change; send a field as null to clear it."""
    fields = payload.validity_metadata(only_set=True)
    if payload.title:
        fields["document_title"] = payload.title
    result = IngestionService().update_document_metadata(
        document_id=document_id,
        fields=fields,
    )

    return UpdateDocumentMetadataResponse(**result)
