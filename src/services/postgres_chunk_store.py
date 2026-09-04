import json
from typing import Any

import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2.extras import execute_values

from src.core.config import get_settings
from src.schemas.ingestion import LegalChunk


class PostgresChunkStore:
    def __init__(self) -> None:
        self.settings = get_settings()

    def _get_connection(self, register_pgvector: bool = True):
        conn = psycopg2.connect(
            dbname=self.settings.postgres_db,
            user=self.settings.postgres_user,
            password=self.settings.postgres_password,
            host=self.settings.postgres_host,
            port=self.settings.postgres_port,
        )
        if register_pgvector:
            register_vector(conn)
        return conn

    def init_store(self) -> None:
        conn = self._get_connection(register_pgvector=False)
        cur = conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id serial PRIMARY KEY,
                document_id integer NOT NULL,
                content text NOT NULL,
                metadata jsonb NOT NULL,
                embedding vector({self.settings.postgres_vector_dimensions}),
                created_at timestamp NOT NULL DEFAULT now(),
                updated_at timestamp NOT NULL DEFAULT now()
            );
            """
        )

        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_document_chunks_document_id
            ON document_chunks(document_id);
            """
        )

        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_document_chunks_metadata_gin
            ON document_chunks USING gin(metadata);
            """
        )

        conn.commit()
        cur.close()
        conn.close()

    def delete_by_document_id(self, document_id: int) -> int:
        conn = self._get_connection()
        cur = conn.cursor()

        cur.execute(
            "DELETE FROM document_chunks WHERE document_id = %s;",
            (document_id,),
        )
        deleted_count = cur.rowcount

        conn.commit()
        cur.close()
        conn.close()

        return deleted_count

    def update_document_title_by_document_id(
        self, document_id: int, document_title: str
    ) -> int:
        conn = self._get_connection()
        cur = conn.cursor()

        cur.execute(
            """
            UPDATE document_chunks
            SET metadata = jsonb_set(metadata, '{document_title}', to_jsonb(%s::text), true),
                updated_at = now()
            WHERE document_id = %s;
            """,
            (document_title, document_id),
        )
        updated_count = cur.rowcount

        conn.commit()
        cur.close()
        conn.close()

        return updated_count

    def set_ingestion_progress(self, document_id: int, total_chunks: int) -> None:
        """Khởi tạo tiến trình ingest cho FE poll qua GET /documents/:id.

        Ghi trực tiếp vào bảng "documents" — bảng này do NestJS/TypeORM quản
        lý (không phải document_chunks), nhưng dùng chung 1 Postgres instance
        nên ghi thẳng bằng SQL thô là đủ, không cần gọi ngược qua NestJS.
        """
        conn = self._get_connection(register_pgvector=False)
        cur = conn.cursor()

        cur.execute(
            """
            UPDATE "documents"
            SET "totalChunks" = %s, "processedChunks" = 0
            WHERE id = %s;
            """,
            (total_chunks, document_id),
        )

        conn.commit()
        cur.close()
        conn.close()

    def set_ocr_progress(self, document_id: int, total_pages: int) -> None:
        """Khởi tạo tiến trình parse/OCR theo trang cho FE poll — cùng cơ
        chế với set_ingestion_progress() nhưng cho pha parse (trước chunk),
        chủ yếu có ý nghĩa với PDF scan cần OCR nhiều trang.
        """
        conn = self._get_connection(register_pgvector=False)
        cur = conn.cursor()

        cur.execute(
            """
            UPDATE "documents"
            SET "totalPages" = %s, "processedPages" = 0
            WHERE id = %s;
            """,
            (total_pages, document_id),
        )

        conn.commit()
        cur.close()
        conn.close()

    def increment_processed_pages(self, document_id: int) -> None:
        conn = self._get_connection(register_pgvector=False)
        cur = conn.cursor()

        cur.execute(
            """
            UPDATE "documents"
            SET "processedPages" = "processedPages" + 1
            WHERE id = %s;
            """,
            (document_id,),
        )

        conn.commit()
        cur.close()
        conn.close()

    def set_normalized_object_key(self, document_id: int, object_key: str) -> None:
        """Lưu vị trí MinIO của bản text đã chuẩn hóa (trước khi chunk/embed).

        Ghi trực tiếp vào bảng "documents" do NestJS/TypeORM quản lý — cùng
        cơ chế với set_ingestion_progress() ở trên, dùng chung 1 Postgres
        instance nên không cần gọi ngược qua NestJS.
        """
        conn = self._get_connection(register_pgvector=False)
        cur = conn.cursor()

        cur.execute(
            """
            UPDATE "documents"
            SET "normalizedObjectKey" = %s
            WHERE id = %s;
            """,
            (object_key, document_id),
        )

        conn.commit()
        cur.close()
        conn.close()

    def increment_processed_chunks(self, document_id: int) -> None:
        conn = self._get_connection(register_pgvector=False)
        cur = conn.cursor()

        cur.execute(
            """
            UPDATE "documents"
            SET "processedChunks" = "processedChunks" + 1
            WHERE id = %s;
            """,
            (document_id,),
        )

        conn.commit()
        cur.close()
        conn.close()

    def is_cancel_requested(self, document_id: int) -> bool:
        """Cờ hủy do NestJS đặt qua PATCH /documents/:id/cancel-ingestion.

        Đọc trực tiếp bảng "documents" (cùng cơ chế với các hàm ghi tiến
        trình ở trên) — kiểm tra mỗi vòng lặp embed 1 chunk để việc hủy có
        hiệu lực gần như ngay lập tức, không cần cơ chế IPC riêng.
        """
        conn = self._get_connection(register_pgvector=False)
        cur = conn.cursor()

        cur.execute(
            """
            SELECT "cancelRequested"
            FROM "documents"
            WHERE id = %s;
            """,
            (document_id,),
        )
        row = cur.fetchone()

        cur.close()
        conn.close()

        return bool(row[0]) if row else False

    def save_chunks(
        self,
        chunks_with_embeddings: list[tuple[LegalChunk, list[float]]],
    ) -> int:
        """Insert theo batch, dùng 1 connection duy nhất — trước đây mở/đóng
        1 connection Postgres riêng cho MỖI chunk, với tài liệu vài trăm Điều
        thì phần này một mình cũng mất hàng chục giây, xảy ra sau khi
        processedChunks đã báo 100% (embedding xong) nên nhìn như bị treo.
        """
        if not chunks_with_embeddings:
            return 0

        conn = self._get_connection()
        cur = conn.cursor()

        rows = [
            (
                chunk.metadata.get("document_id"),
                chunk.content,
                json.dumps(chunk.metadata, ensure_ascii=False),
                embedding,
            )
            for chunk, embedding in chunks_with_embeddings
        ]

        if any(document_id is None for document_id, *_ in rows):
            raise ValueError("Chunk metadata must contain document_id")

        execute_values(
            cur,
            """
            INSERT INTO document_chunks (document_id, content, metadata, embedding)
            VALUES %s;
            """,
            rows,
            template="(%s, %s, %s, %s::vector)",
        )

        conn.commit()
        cur.close()
        conn.close()

        return len(rows)
