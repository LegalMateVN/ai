"""When Cohere fails (timeout, rate limit), the search's own order is used,
and the threshold on Cohere's score must not apply to its scores."""

from types import SimpleNamespace

import pytest

from src.core.config import get_settings
from src.services.ask_service import AskService
from src.services.reranker_service import RerankerService

HITS = [
    ({"content": f"Điều {n}", "metadata": {"document_id": 1, "article": f"Điều {n}"}}, 0.03 - n / 1000)
    for n in range(1, 4)
]


def _failing(exc):
    reranker = RerankerService()

    def rerank(**kwargs):
        raise exc

    reranker._client = SimpleNamespace(rerank=rerank)
    return reranker


class _RateLimit(Exception):
    status_code = 429


@pytest.mark.parametrize("exc", [TimeoutError("The read operation timed out"), _RateLimit("x" * 900)])
def test_failure_keeps_the_order_and_is_logged_in_one_line(dummy_settings_env, capsys, exc):
    reranker = _failing(exc)

    assert reranker.rerank("q", HITS, top_n=3) == HITS
    assert reranker.last_failed
    out = capsys.readouterr().out
    assert out.startswith("[rerank] fallback") and len(out) < 250 and out.count("\n") == 1


def test_success_clears_the_failure(dummy_settings_env):
    reranker = _failing(TimeoutError("x"))
    reranker.rerank("q", HITS)
    reranker._client = SimpleNamespace(
        rerank=lambda **k: SimpleNamespace(
            results=[SimpleNamespace(index=2, relevance_score=0.9)]
        )
    )

    assert reranker.rerank("q", HITS, top_n=1) == [(HITS[2][0], 0.9)]
    assert not reranker.last_failed


@pytest.mark.parametrize(("failed", "kept"), [(True, 3), (False, 0)])
def test_threshold_only_applies_to_coheres_scores(
    dummy_settings_env, monkeypatch, failed, kept
):
    monkeypatch.setenv("RERANK_ENABLED", "true")
    monkeypatch.setenv("COHERE_API_KEY", "test")
    monkeypatch.setenv("RERANK_MIN_RELEVANCE_SCORE", "0.3")
    get_settings.cache_clear()
    service = AskService()
    get_settings.cache_clear()
    seen = []
    monkeypatch.setattr(service, "_consume_speculative_embed", lambda query: [0.1])
    monkeypatch.setattr(service.es_store, "hybrid_search", lambda *a, **k: list(HITS))
    monkeypatch.setattr(service, "_conditions_hits", lambda hits: ([], service.embedder.last_usage))
    monkeypatch.setattr(service, "_expand_hits_to_full_articles", lambda hits: hits)
    monkeypatch.setattr(service, "_build_reference", lambda hits: seen.append(hits) or ("", []))

    def rerank(query, hits, top_n=None):
        service.reranker.last_failed = failed
        return hits

    monkeypatch.setattr(service.reranker, "rerank", rerank)
    service._retrieve_node(
        {"request_id": "r", "question": "q", "question_vi": "q", "retrieval_query_vi": "", "history_text": ""}
    )

    assert len(seen[0]) == kept
