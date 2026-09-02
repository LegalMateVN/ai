from pathlib import Path

from src.schemas.ingestion import ParsedDocument
from src.services.elasticsearch_chunk_store import ElasticsearchChunkStore
from src.services.embedding_service import EmbeddingService
from src.services.legal_chunker import LegalChunker
from src.services.legal_text_normalizer import LegalTextNormalizer
from src.services.parsers.parser_factory import DocumentParserFactory
from src.services.postgres_chunk_store import PostgresChunkStore
from src.services.minio_service import MinioService


class IngestionService:
    def __init__(self) -> None:
        self.normalizer = LegalTextNormalizer()
        self.chunker = LegalChunker()
        self.embedder = EmbeddingService()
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
    ) -> dict:
        path = Path(file_path)

        display_source_file = source_file or path.name

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        parser = DocumentParserFactory.get_parser(path)
        parsed_document = parser.parse(path)
        parsed_document.text = self.normalizer.normalize(parsed_document.text)

        return self._store_parsed_document(
            parsed_document=parsed_document,
            document_id=document_id,
            object_key=object_key,
            source_file=display_source_file,
            title=title,
        )

    def ingest_bytes(
        self,
        content: bytes,
        file_name: str,
        document_id: int,
        object_key: str | None = None,
        source_file: str | None = None,
        title: str | None = None,
    ) -> dict:
        display_source_file = source_file or Path(file_name).name

        parser = DocumentParserFactory.get_parser(file_name)
        parsed_document = parser.parse(content)
        parsed_document.text = self.normalizer.normalize(parsed_document.text)

        return self._store_parsed_document(
            parsed_document=parsed_document,
            document_id=document_id,
            object_key=object_key,
            source_file=display_source_file,
            title=title,
        )

    def _store_parsed_document(
        self,
        parsed_document: ParsedDocument,
        document_id: int,
        object_key: str | None,
        source_file: str,
        title: str | None,
    ) -> dict:
        chunks = self.chunker.chunk(
            parsed_document=parsed_document,
            source_file=source_file,
            document_id=document_id,
            object_key=object_key,
            title=title,
        )

        if not chunks:
            raise ValueError("No legal article headings found in document")

        # Ghi tổng số chunk trước, rồi tăng dần processedChunks sau mỗi lần
        # embed — đây là bước chậm nhất (1 lệnh gọi API embedding/chunk), nên
        # ghi tiến trình ở đây cho FE poll GET /documents/:id ra % thật thay
        # vì animation giả.
        self.postgres_store.set_ingestion_progress(document_id, len(chunks))

        chunks_with_embeddings = []

        for index, chunk in enumerate(chunks):
            # Kiểm tra trước mỗi chunk (thay vì 1 lần đầu) để việc hủy có
            # hiệu lực gần như ngay lập tức thay vì phải chờ hết toàn bộ
            # vòng lặp. An toàn để dừng ở đây: chunk cũ (nếu có, trường hợp
            # restore) đã bị xóa từ lúc soft-delete, còn chunk mới thì chỉ
            # được ghi 1 lần ở cuối (sau vòng lặp) nên chưa có gì để dọn dẹp.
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

    def update_document_title_metadata(self, document_id: int, title: str) -> dict:
        self.postgres_store.init_store()
        self.elasticsearch_store.init_store()

        postgres_updated = self.postgres_store.update_document_title_by_document_id(
            document_id=document_id,
            document_title=title,
        )
        elasticsearch_updated = (
            self.elasticsearch_store.update_document_title_by_document_id(
                document_id=document_id,
                document_title=title,
            )
        )

        return {
            "document_id": document_id,
            "title": title,
            "postgres_updated": postgres_updated,
            "elasticsearch_updated": elasticsearch_updated,
        }
