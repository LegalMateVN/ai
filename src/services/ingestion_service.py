from pathlib import Path
from typing import Any, Callable

from src.schemas.ingestion import ParsedDocument
from src.services.elasticsearch_chunk_store import ElasticsearchChunkStore
from src.core.gemini_provider import GeminiProvider
from src.services.embedding_service import EmbeddingService
from src.services.legal_chunker import LegalChunker
from src.services.legal_text_normalizer import LegalTextNormalizer
from src.services.parsers.parser_factory import DocumentParserFactory
from src.services.postgres_chunk_store import PostgresChunkStore
from src.services.minio_service import MinioService


class IngestionCancelledException(Exception):
    """Raised from progress_callback when the cancelRequested flag is
    detected mid-parse (mainly to break out of a multi-page PDF OCR loop
    early).
    """


class IngestionService:
    def __init__(self, gemini_provider: GeminiProvider | None = None) -> None:
        self.normalizer = LegalTextNormalizer()
        self.chunker = LegalChunker()
        # None = DEFAULT_GEMINI_PROVIDER (scripts, an older fe-be).
        self.embedder = EmbeddingService(gemini_provider)
        self.postgres_store = PostgresChunkStore()
        self.elasticsearch_store = ElasticsearchChunkStore()
        self.minio_service = MinioService()

    def ingest_local_file(
        self,
        file_path: str | Path,
        document_id: int,
        object_key: str | None = None,
        source_file: str | None = None,
        title: str | None = None,
        validity: dict[str, Any] | None = None,
    ) -> dict:
        path = Path(file_path)

        display_source_file = source_file or path.name

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        parser = DocumentParserFactory.get_parser(path)

        try:
            parsed_document = parser.parse(
                path,
                progress_callback=self._build_parse_progress_callback(document_id),
            )
        except IngestionCancelledException:
            return self._cancelled_result(
                document_id, object_key, display_source_file, title
            )

        parsed_document.text = self.normalizer.normalize(parsed_document.text)

        return self._store_parsed_document(
            parsed_document=parsed_document,
            document_id=document_id,
            object_key=object_key,
            source_file=display_source_file,
            title=title,
            validity=validity,
        )

    def ingest_bytes(
        self,
        content: bytes,
        file_name: str,
        document_id: int,
        object_key: str | None = None,
        source_file: str | None = None,
        title: str | None = None,
        validity: dict[str, Any] | None = None,
    ) -> dict:
        display_source_file = source_file or Path(file_name).name

        parser = DocumentParserFactory.get_parser(file_name)

        try:
            parsed_document = parser.parse(
                content,
                progress_callback=self._build_parse_progress_callback(document_id),
            )
        except IngestionCancelledException:
            return self._cancelled_result(
                document_id, object_key, display_source_file, title
            )

        parsed_document.text = self.normalizer.normalize(parsed_document.text)

        return self._store_parsed_document(
            parsed_document=parsed_document,
            document_id=document_id,
            object_key=object_key,
            source_file=display_source_file,
            title=title,
            validity=validity,
        )

    def _build_parse_progress_callback(
        self, document_id: int
    ) -> Callable[[int, int], None]:
        """Callback passed into parser.parse() — called before processing
        each page. Only PdfParser actually uses it (pages that need OCR are
        the slow ones); Txt/DocxParser accept this parameter but ignore it
        since they always parse instantly.

        Checks the cancel flag here (instead of only in the chunk/embed
        loop like before) so cancellation takes effect even while a
        document is OCR-ing many pages — previously it had to wait for OCR
        to finish entirely before the check would run.
        """
        state = {"initialized": False}

        def callback(current_page: int, total_pages: int) -> None:
            if self.postgres_store.is_cancel_requested(document_id):
                raise IngestionCancelledException()

            if not state["initialized"]:
                self.postgres_store.set_ocr_progress(document_id, total_pages)
                state["initialized"] = True

            self.postgres_store.increment_processed_pages(document_id)

        return callback

    def _cancelled_result(
        self,
        document_id: int,
        object_key: str | None,
        source_file: str,
        title: str | None,
    ) -> dict:
        return {
            "document_id": document_id,
            "source_file": source_file,
            "title": title,
            "object_key": object_key,
            "total_chunks": 0,
            "postgres_saved": 0,
            "elasticsearch_saved": 0,
            "cancelled": True,
        }

    def _store_parsed_document(
        self,
        parsed_document: ParsedDocument,
        document_id: int,
        object_key: str | None,
        source_file: str,
        title: str | None,
        validity: dict[str, Any] | None = None,
    ) -> dict:
        # Save the normalized text (before chunking) to MinIO so the FE can
        # preview it — placed before the chunk/embed loop so that if that
        # step fails partway through, the normalized version is still
        # there to debug/view. Keyed by document_id (independent of the
        # original file's extension).
        normalized_object_key = f"normalized/{document_id}.txt"
        self.minio_service.upload_text(normalized_object_key, parsed_document.text)
        self.postgres_store.set_normalized_object_key(
            document_id, normalized_object_key
        )

        chunks = self.chunker.chunk(
            parsed_document=parsed_document,
            source_file=source_file,
            document_id=document_id,
            object_key=object_key,
            title=title,
        )

        if not chunks:
            raise ValueError("No legal article headings found in document")

        # Document-level validity (số hiệu, ngày hiệu lực, tình trạng...)
        # goes on every chunk, like document_title — see
        # document_validity.py.
        if validity:
            for chunk in chunks:
                chunk.metadata.update(validity)

        # Write the total chunk count first, then increment processedChunks
        # after each embed call — this is the slowest step (one embedding
        # API call per chunk), so we track progress here so the FE polling
        # GET /documents/:id shows a real percentage instead of a fake
        # animation.
        self.postgres_store.set_ingestion_progress(document_id, len(chunks))

        chunks_with_embeddings = []

        for index, chunk in enumerate(chunks):
            # Check before every chunk (instead of just once at the start)
            # so cancellation takes effect almost immediately instead of
            # waiting for the whole loop to finish. Safe to stop here: old
            # chunks (if any, the restore case) were already removed at
            # soft-delete time, and new chunks are only written once at the
            # end (after the loop), so there's nothing to clean up yet.
            if self.postgres_store.is_cancel_requested(document_id):
                return {
                    "document_id": document_id,
                    "source_file": source_file,
                    "title": title,
                    "object_key": object_key,
                    "total_chunks": len(chunks),
                    "postgres_saved": 0,
                    "elasticsearch_saved": 0,
                    "cancelled": True,
                }

            chunk.metadata["chunk_index"] = index

            embedding = self.embedder.embed_text(chunk.content)
            chunks_with_embeddings.append((chunk, embedding))
            self.postgres_store.increment_processed_chunks(document_id)

        self.postgres_store.init_store()
        self.elasticsearch_store.init_store()

        self.postgres_store.delete_by_document_id(document_id)
        self.elasticsearch_store.delete_by_document_id(document_id)

        postgres_saved = self.postgres_store.save_chunks(chunks_with_embeddings)
        elasticsearch_saved = self.elasticsearch_store.save_chunks(
            chunks_with_embeddings
        )

        return {
            "document_id": document_id,
            "source_file": source_file,
            "title": title,
            "object_key": object_key,
            "total_chunks": len(chunks),
            "postgres_saved": postgres_saved,
            "elasticsearch_saved": elasticsearch_saved,
        }

    def ingest_minio_document(
        self,
        document_id: int,
        object_key: str,
        source_file: str | None = None,
        title: str | None = None,
        validity: dict[str, Any] | None = None,
    ) -> dict:
        document_bytes = self.minio_service.get_file_bytes(object_key)
        parser_source_name = source_file or object_key
        display_source_file = source_file or Path(object_key).name

        result = self.ingest_bytes(
            content=document_bytes,
            file_name=parser_source_name,
            document_id=document_id,
            object_key=object_key,
            source_file=display_source_file,
            title=title,
            validity=validity,
        )

        return result

    def delete_document_chunks(self, document_id: int) -> dict:
        self.postgres_store.init_store()
        self.elasticsearch_store.init_store()

        postgres_deleted = self.postgres_store.delete_by_document_id(document_id)
        elasticsearch_deleted = self.elasticsearch_store.delete_by_document_id(
            document_id
        )

        return {
            "document_id": document_id,
            "postgres_deleted": postgres_deleted,
            "elasticsearch_deleted": elasticsearch_deleted,
        }

    def update_document_metadata(
        self, document_id: int, fields: dict[str, Any]
    ) -> dict:
        """Changes document-level chunk metadata (title, validity — see
        document_validity.py) without re-ingesting. `fields` uses chunk
        metadata keys; only the keys given are changed."""
        self.postgres_store.init_store()
        self.elasticsearch_store.init_store()

        postgres_updated = self.postgres_store.update_document_metadata_by_document_id(
            document_id=document_id,
            fields=fields,
        )
        elasticsearch_updated = (
            self.elasticsearch_store.update_document_metadata_by_document_id(
                document_id=document_id,
                fields=fields,
            )
        )

        return {
            "document_id": document_id,
            "title": fields.get("document_title"),
            "updated_fields": sorted(fields),
            "postgres_updated": postgres_updated,
            "elasticsearch_updated": elasticsearch_updated,
        }
