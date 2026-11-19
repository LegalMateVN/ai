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

    def update_document_metadata_by_document_id(
        self, document_id: int, fields: dict[str, Any]
    ) -> int:
        """Merges `fields` into the metadata of every chunk of the document
        (jsonb `||`: listed keys are overwritten, a None value is stored as
        JSON null, other keys are kept)."""
        if not fields:
            return 0

        conn = self._get_connection()
        cur = conn.cursor()

        cur.execute(
            """
            UPDATE document_chunks
            SET metadata = metadata || %s::jsonb,
                updated_at = now()
            WHERE document_id = %s;
            """,
            (json.dumps(fields, ensure_ascii=False), document_id),
        )
        updated_count = cur.rowcount

        conn.commit()
        cur.close()
        conn.close()

        return updated_count

    def set_ingestion_progress(self, document_id: int, total_chunks: int) -> None:
        """Initializes ingest progress for the FE to poll via
        GET /documents/:id.

        Writes directly into the "documents" table — a table owned by
        NestJS/TypeORM (not document_chunks), but since it's the same
        Postgres instance, writing straight through with raw SQL is enough,
        no need to call back into NestJS.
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
        """Initializes per-page parse/OCR progress for the FE to poll —
        same mechanism as set_ingestion_progress() but for the parse phase
        (before chunking), mainly meaningful for scanned PDFs that need
        OCR across many pages.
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
        """Saves the MinIO location of the normalized text (before
        chunking/embedding).

        Writes directly into the "documents" table owned by NestJS/TypeORM
        — same mechanism as set_ingestion_progress() above, same Postgres
        instance so there's no need to call back into NestJS.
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
        """Cancellation flag set by NestJS via PATCH
        /documents/:id/cancel-ingestion.

        Reads directly from the "documents" table (same mechanism as the
        progress-writing functions above) — checked on every embed-one-chunk
        loop iteration so cancellation takes effect almost immediately,
        without needing a separate IPC mechanism.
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
        """Batched insert, using a single connection — it used to open/close
        a separate Postgres connection for EACH chunk, which alone took tens
        of seconds for a document with a few hundred Điều; this happened
        right after processedChunks already reported 100% (embedding done),
        so it looked like it had hung.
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
