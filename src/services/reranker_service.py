import cohere

from src.core.config import get_settings


class RerankerService:
    """Reranks retrieved chunks through Cohere before they go into the
    answer-generation prompt — scores real semantic relevance between the
    question and each chunk, more accurate than the raw RRF score (based
    only on KNN/BM25 rank).

    Best-effort: this is an external service (network call), an
    error/timeout must not break the main /ask flow — falls back to the
    original candidate order.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._client: cohere.ClientV2 | None = None

    def _get_client(self) -> cohere.ClientV2:
        if self._client is None:
            self._client = cohere.ClientV2(
                api_key=self.settings.cohere_api_key,
                timeout=self.settings.rerank_timeout_seconds,
            )
        return self._client

    def rerank(
        self,
        query: str,
        candidates: list[tuple[dict, float]],
        top_n: int | None = None,
    ) -> list[tuple[dict, float]]:
        """Returns at most `top_n` candidates (default retrieval_top_k),
        best first."""
        top_n = top_n or self.settings.retrieval_top_k
        # Not worth calling Cohere if there's nothing to reorder.
        if len(candidates) <= 1:
            return candidates[:top_n]

        try:
            response = self._get_client().rerank(
                model=self.settings.rerank_model,
                query=query,
                documents=[source["content"] for source, _ in candidates],
                top_n=top_n,
            )
        except Exception as exc:
            print(
                f"Lỗi rerank Cohere, fallback về thứ tự RRF gốc: {exc}"
            )
            return candidates[:top_n]

        # response.results is already sorted descending by relevance_score
        # and already capped at top_n — just map the index back to the
        # original candidate, replacing the old RRF score with Cohere's
        # relevance_score.
        return [
            (candidates[result.index][0], result.relevance_score)
            for result in response.results
        ]
