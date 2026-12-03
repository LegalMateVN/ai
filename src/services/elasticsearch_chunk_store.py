from typing import Any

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

    def update_document_metadata_by_document_id(
        self, document_id: int, fields: dict[str, Any]
    ) -> int:
        """Sets every key of `fields` in the metadata of every chunk of the
        document (a None value is stored as null), keeping other keys."""
        index_name = self.settings.elasticsearch_index

        if not fields or not self.client.indices.exists(index=index_name):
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
                    for (entry in params.fields.entrySet()) {
                        ctx._source.metadata[entry.getKey()] = entry.getValue();
                    }
                """,
                "lang": "painless",
                "params": {
                    "fields": fields,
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
        """Fetches ALL child chunks (clause/point/article_child) belonging
        to one or more Điều (grouped by `metadata.parent_id`) in EXACTLY
        ONE Elasticsearch call — used to reassemble the full content of an
        Điều that was split up while chunking (see
        LegalChunker._split_article_into_child_chunks), instead of feeding
        the prompt only the disjointed fragments that hybrid_search
        happened to rank highly. Folded into a single `terms` query (not
        one query per parent_id) so the round-trip count doesn't multiply
        with the number of matched Điều — see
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
            # Even the most-split Điều in practice only yields a few dozen
            # child chunks (khoản + điểm) — add a generous margin for
            # safety, still much cheaper than one separate query per Điều.
            size=max(len(unique_ids) * 50, 50),
        )

        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            parent_id = source.get("metadata", {}).get("parent_id")
            if parent_id in grouped:
                grouped[parent_id].append(source)

        return grouped

    def find_amendments(
        self, document_ids: list[int], articles: list[str], size: int = 100
    ) -> list[dict]:
        """One chunk per item of these documents that amends any of these
        articles ("Điều 134"). Only on the flat `amends_articles`: which
        article of an item has which scope is in `amendments`, an array of
        objects that can't be queried pairwise."""
        return self._first_chunks(
            document_ids, "metadata.amends_articles.keyword", articles, size
        )

    def find_articles(
        self, document_ids: list[int], articles: list[str], size: int = 20
    ) -> list[dict]:
        """One chunk per article of these documents among `articles`."""
        return self._first_chunks(
            document_ids, "metadata.article.keyword", articles, size
        )

    def _first_chunks(
        self, document_ids: list[int], field: str, values: list[str], size: int
    ) -> list[dict]:
        if not document_ids or not values:
            return []
        response = self.client.search(
            index=self.settings.elasticsearch_index,
            query={
                "bool": {
                    "filter": [
                        {"terms": {"document_id": document_ids}},
                        {"terms": {field: values}},
                    ]
                }
            },
            # The rest of the item / article is read back with
            # get_chunks_by_parent_ids.
            collapse={"field": "metadata.parent_id.keyword"},
            sort=[{"metadata.chunk_index": "asc"}],
            source=["content", "metadata"],
            size=size,
        )
        return [hit["_source"] for hit in response["hits"]["hits"]]

    def hybrid_search(
        self,
        query_vector: list[float],
        query_text: str,
        pool_size: int | None = None,
    ) -> list[tuple[dict, float]]:
        """Combines KNN (vector) and BM25 (keyword) search using Reciprocal
        Rank Fusion.

        Returns the top `pool_size` documents (source dict plus RRF
        score), filtered below min_rrf_score, sorted highest score first.
        `pool_size` defaults to retrieval_top_k (old behavior) — pass a
        larger value when the caller plans to rerank the results (needs
        more candidates for the reranker to choose from).
        """
        index_name = self.settings.elasticsearch_index
        pool_size = pool_size or self.settings.retrieval_top_k
        # KNN/BM25 must each return at least pool_size hits, otherwise RRF
        # won't have enough distinct candidates to fill pool_size after
        # fusion.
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

    def knn_search(self, query_vector: list[float], k: int) -> list[tuple[dict, float]]:
        """The `k` nearest chunks by vector alone, with Elasticsearch's
        similarity score ((1 + cosine) / 2, higher is closer), best first.
        Unlike hybrid_search's RRF score, which only says how the chunk
        ranked, this says how close it is — so a caller can tell "the
        closest chunk" from "a chunk that is actually about the query"."""
        response = self.client.search(
            index=self.settings.elasticsearch_index,
            knn={
                "field": "embedding",
                "query_vector": query_vector,
                "k": k,
                "num_candidates": max(self.settings.retrieval_num_candidates, k),
            },
            source=["content", "metadata"],
            size=k,
        )
        return [(hit["_source"], hit["_score"]) for hit in response["hits"]["hits"]]
