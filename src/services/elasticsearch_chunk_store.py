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

    def update_document_title_by_document_id(
        self, document_id: int, document_title: str
    ) -> int:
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
                    ctx._source.metadata.document_title = params.document_title;
                """,
                "lang": "painless",
                "params": {
                    "document_title": document_title,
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

    def get_chunks_by_parent_ids(
        self,
        parent_ids: list[str],
    ) -> dict[str, list[dict]]:
        """Lấy TẤT CẢ chunk con (clause/point/article_child) cùng thuộc 1
        hoặc nhiều Điều (nhóm theo `metadata.parent_id`) trong ĐÚNG 1 lượt
        gọi Elasticsearch — dùng để ráp lại đủ nội dung 1 Điều bị chia nhỏ
        lúc chunk (xem LegalChunker._split_article_into_child_chunks), thay
        vì chỉ đưa vào prompt đúng những mảnh rời rạc mà hybrid_search tình
        cờ xếp hạng cao. Gộp thành 1 lượt `terms` (không phải 1 query/mỗi
        parent_id) để không nhân số round-trip theo số Điều khớp — xem
        latency-optimization-notes.md.
        """
        unique_ids = sorted(set(parent_ids))
        grouped: dict[str, list[dict]] = {parent_id: [] for parent_id in unique_ids}

        if not unique_ids:
            return grouped

        index_name = self.settings.elasticsearch_index

        response = self.client.search(
            index=index_name,
            query={"terms": {"metadata.parent_id.keyword": unique_ids}},
            source=["content", "metadata"],
            # 1 Điều bị chia nhỏ nhất cũng chỉ ra vài chục chunk con (khoản +
            # điểm) trong thực tế — nhân thêm biên độ rộng cho an toàn, vẫn
            # rẻ hơn nhiều so với 1 query riêng/mỗi Điều.
            size=max(len(unique_ids) * 50, 50),
        )

        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            parent_id = source.get("metadata", {}).get("parent_id")
            if parent_id in grouped:
                grouped[parent_id].append(source)

        return grouped

    def hybrid_search(
        self,
        query_vector: list[float],
        query_text: str,
        pool_size: int | None = None,
    ) -> list[tuple[dict, float]]:
        """Kết hợp KNN (vector) và BM25 (từ khóa) bằng Reciprocal Rank Fusion.

        Trả về top `pool_size` tài liệu (source dict kèm điểm RRF), đã lọc
        dưới min_rrf_score, sắp xếp điểm cao xuống thấp. `pool_size` mặc định
        bằng retrieval_top_k (hành vi cũ) — truyền lớn hơn khi caller định
        rerank lại kết quả (cần nhiều ứng viên hơn để reranker chọn).
        """
        index_name = self.settings.elasticsearch_index
        pool_size = pool_size or self.settings.retrieval_top_k
        # KNN/BM25 phải trả về ít nhất pool_size hit mỗi bên, nếu không RRF
        # không có đủ ứng viên riêng biệt để lấp đầy pool_size sau khi fusion.
        fetch_size = max(self.settings.retrieval_knn_k, pool_size)

        knn_response = self.client.search(
            index=index_name,
            knn={
                "field": "embedding",
                "query_vector": query_vector,
                "k": fetch_size,
                "num_candidates": max(self.settings.retrieval_num_candidates, fetch_size),
            },
            source=["content", "metadata"],
            size=fetch_size,
        )

        bm25_response = self.client.search(
            index=index_name,
            query={"match": {"content": query_text}},
            source=["content", "metadata"],
            size=fetch_size,
        )

        rrf_k = self.settings.retrieval_rrf_k
        rrf_scores: dict[str, float] = {}
        docs_by_id: dict[str, dict] = {}

        for rank, hit in enumerate(knn_response["hits"]["hits"], start=1):
            doc_id = hit["_id"]
            docs_by_id[doc_id] = hit["_source"]
            rrf_scores[doc_id] = 1.0 / (rrf_k + rank)

        for rank, hit in enumerate(bm25_response["hits"]["hits"], start=1):
            doc_id = hit["_id"]
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = hit["_source"]
                rrf_scores[doc_id] = 0.0
            rrf_scores[doc_id] += 1.0 / (rrf_k + rank)

        sorted_ids = sorted(
            rrf_scores.items(), key=lambda item: item[1], reverse=True
        )[:pool_size]

        return [
            (docs_by_id[doc_id], score)
            for doc_id, score in sorted_ids
            if score >= self.settings.retrieval_min_rrf_score
        ]
