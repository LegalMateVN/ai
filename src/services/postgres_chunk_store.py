import json
from typing import Any

import psycopg2
from pgvector.psycopg2 import register_vector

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

    def update_van_ban_by_document_id(self, document_id: int, van_ban: str) -> int:
        conn = self._get_connection()
        cur = conn.cursor()

        cur.execute(
            """
            UPDATE document_chunks
            SET metadata = jsonb_set(metadata, '{van_ban}', to_jsonb(%s::text), true),
                updated_at = now()
            WHERE document_id = %s;
            """,
            (van_ban, document_id),
        )
        updated_count = cur.rowcount

        conn.commit()
        cur.close()
        conn.close()

        return updated_count

    def save_chunk(
        self,
        chunk: LegalChunk,
        embedding: list[float],
    ) -> None:
        document_id = chunk.metadata.get("document_id")

        if document_id is None:
            raise ValueError("Chunk metadata must contain document_id")

        conn = self._get_connection()
        cur = conn.cursor()

        cur.execute(
            """
            INSERT INTO document_chunks (document_id, content, metadata, embedding)
            VALUES (%s, %s, %s, %s::vector);
            """,
            (
                document_id,
                chunk.content,
                json.dumps(chunk.metadata, ensure_ascii=False),
                embedding,
            ),
        )

        conn.commit()
        cur.close()
        conn.close()

    def save_chunks(
        self,
        chunks_with_embeddings: list[tuple[LegalChunk, list[float]]],
    ) -> int:
        saved_count = 0

        for chunk, embedding in chunks_with_embeddings:
            self.save_chunk(chunk, embedding)
            saved_count += 1

        return saved_count
