import cohere

from src.core.config import get_settings


class RerankerService:
    """Rerank các chunk retrieval được qua Cohere trước khi đưa vào prompt
    sinh câu trả lời — chấm điểm ngữ nghĩa thật giữa câu hỏi và từng chunk,
    chính xác hơn điểm RRF thô (chỉ dựa trên thứ hạng KNN/BM25).

    Best-effort: đây là dịch vụ ngoài (network call), lỗi/timeout không được
    làm hỏng luồng /ask chính — fallback về thứ tự candidates gốc.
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
    ) -> list[tuple[dict, float]]:
        # Không đáng gọi Cohere nếu không có gì để sắp lại thứ tự.
        if len(candidates) <= 1:
            return candidates

        try:
            response = self._get_client().rerank(
                model=self.settings.rerank_model,
                query=query,
                documents=[source["content"] for source, _ in candidates],
                top_n=self.settings.retrieval_top_k,
            )
        except Exception as exc:
            print(
                f"Lỗi rerank Cohere, fallback về thứ tự RRF gốc: {exc}"
            )
            return candidates[: self.settings.retrieval_top_k]

        # response.results đã sắp giảm dần theo relevance_score và giới hạn
        # top_n sẵn — chỉ cần map index ngược về candidate gốc, thay score RRF
        # cũ bằng relevance_score của Cohere.
        return [
            (candidates[result.index][0], result.relevance_score)
            for result in response.results
        ]
