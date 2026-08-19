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
    result = IngestionService().ingest_minio_document(
        document_id=payload.document_id,
        object_key=payload.object_key,
        source_file=payload.original_file_name,
        title=payload.title,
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
    result = IngestionService().update_document_title_metadata(
        document_id=document_id,
        title=payload.title,
    )

    return UpdateDocumentMetadataResponse(**result)
