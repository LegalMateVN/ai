from elasticsearch import Elasticsearch

from src.core.config import get_settings
from src.schemas.ingestion import LegalChunk


class ElasticsearchChunkStore:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = Elasticsearch(self.settings.elasticsearch_url)

    def init_store(self) -> None:
        index_name = self.settings.elasticsearch_index

        if self.client.indices.exists(index=index_name):
            return

        self.client.indices.create(
            index=index_name,
            mappings={
                "properties": {
                    "document_id": {
                        "type": "integer",
                    },
                    "content": {
                        "type": "text",
                    },
                    "metadata": {
                        "type": "object",
                    },
                    "embedding": {
                        "type": "dense_vector",
                        "dims": self.settings.embedding_dimensions,
                        "index": True,
                        "similarity": "cosine",
                    },
                }
            },
        )

    def delete_by_document_id(self, document_id: int) -> int:
        index_name = self.settings.elasticsearch_index

        if not self.client.indices.exists(index=index_name):
            return 0

        response = self.client.delete_by_query(
            index=index_name,
            query={
                "term": {
                    "document_id": document_id,
                }
            },
            conflicts="proceed",
            refresh=True,
        )

        deleted_count = response.get("deleted", 0)
        return int(deleted_count)

    def update_van_ban_by_document_id(self, document_id: int, van_ban: str) -> int:
        index_name = self.settings.elasticsearch_index

        if not self.client.indices.exists(index=index_name):
            return 0

        response = self.client.update_by_query(
            index=index_name,
            query={
                "term": {
                    "document_id": document_id,
                }
            },
            script={
                "source": """
                    if (ctx._source.metadata == null) {
                        ctx._source.metadata = [:];
                    }
                    ctx._source.metadata.van_ban = params.van_ban;
                """,
                "lang": "painless",
                "params": {
                    "van_ban": van_ban,
                },
            },
            conflicts="proceed",
            refresh=True,
        )

        updated_count = response.get("updated", 0)
        return int(updated_count)

    def save_chunk(
        self,
        chunk: LegalChunk,
        embedding: list[float],
    ) -> None:
        document_id = chunk.metadata.get("document_id")

        if document_id is None:
            raise ValueError("Chunk metadata must contain document_id")

        self.client.index(
            index=self.settings.elasticsearch_index,
            document={
                "document_id": document_id,
                "content": chunk.content,
                "metadata": chunk.metadata,
                "embedding": embedding,
            },
        )

    def save_chunks(
        self,
        chunks_with_embeddings: list[tuple[LegalChunk, list[float]]],
    ) -> int:
        saved_count = 0

        for chunk, embedding in chunks_with_embeddings:
            self.save_chunk(chunk, embedding)
            saved_count += 1

        self.client.indices.refresh(index=self.settings.elasticsearch_index)

        return saved_count
