from fastapi import APIRouter

from src.schemas.ingestion import IngestDocumentRequest, IngestDocumentResponse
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