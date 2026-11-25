"""The guard's conditions query (IntentClassification.conditions_query_vi):
_retrieve_node searches it too (by vector) and adds the closest article
when it is close enough and not already among the main results
(AskService._conditions_hits)."""

from src.services.ask_service import AskService


def _hit(article: str, clause: str | None = None, score: float = 0.92) -> tuple[dict, float]:
    return (
        {
            "content": f"{article} {clause or ''}",
            "metadata": {
                "document_id": 1,
                "article": article,
                "clause": clause,
                "parent_id": f"blhs.txt::{article}",
                "document_title": "Bộ luật Hình sự",
            },
        },
        score,
    )


def _service(monkeypatch, found=None, error=None):
    service = AskService()
    calls: list[str] = []

    def fake_embed(text):
        calls.append(text)
        return [0.1, 0.2]

    def fake_knn(vector, k):
        if error:
            raise error
        return (found or [])[:k]

    monkeypatch.setattr(service.embedder, "embed_text", fake_embed)
    monkeypatch.setattr(service.es_store, "knn_search", fake_knn)
    return service, calls


def _articles(extra):
    return [source["metadata"]["article"] for source, _ in extra]


def test_the_closest_article_is_added(dummy_settings_env, monkeypatch):
    service, calls = _service(monkeypatch, found=[_hit("Điều 12"), _hit("Điều 52", score=0.86)])

    extra, _ = service._conditions_hits(" tuổi chịu trách nhiệm hình sự ", [_hit("Điều 173")])

    assert calls == ["tuổi chịu trách nhiệm hình sự"]
    assert _articles(extra) == ["Điều 12"]


def test_nothing_when_the_main_search_already_has_it(dummy_settings_env, monkeypatch):
    # The closest article (another clause of it, even) is already there:
    # nothing is added — not the next, weaker one.
    service, _ = _service(
        monkeypatch, found=[_hit("Điều 12", "Khoản 2"), _hit("Điều 52", score=0.91)]
    )
    assert service._conditions_hits("tuổi chịu trách nhiệm hình sự", [_hit("Điều 12")])[0] == []


def test_nothing_when_the_closest_article_is_off_topic(dummy_settings_env, monkeypatch):
    # The corpus doesn't have the condition (e.g. retirement age in a
    # Penal-Code-only corpus): its closest article is not close enough.
    service, _ = _service(monkeypatch, found=[_hit("Điều 51", score=0.811)])
    assert service._conditions_hits("độ tuổi nghỉ hưu", [_hit("Điều 173")])[0] == []


def test_more_articles_when_configured(dummy_settings_env, monkeypatch):
    monkeypatch.setenv("RETRIEVAL_CONDITIONS_TOP_K", "2")
    from src.core.config import get_settings

    get_settings.cache_clear()
    service, _ = _service(
        monkeypatch,
        found=[_hit("Điều 12"), _hit("Điều 12", "Khoản 2"), _hit("Điều 21", score=0.90), _hit("Điều 14")],
    )

    extra, _ = service._conditions_hits("tuổi chịu trách nhiệm hình sự", [_hit("Điều 173")])

    assert _articles(extra) == ["Điều 12", "Điều 21"]


def test_no_query_or_switched_off_means_no_search(dummy_settings_env, monkeypatch):
    service, calls = _service(monkeypatch, found=[_hit("Điều 12")])
    assert service._conditions_hits("", [_hit("Điều 173")])[0] == []
    assert calls == []

    monkeypatch.setenv("RETRIEVAL_CONDITIONS_TOP_K", "0")
    from src.core.config import get_settings

    get_settings.cache_clear()
    service, calls = _service(monkeypatch, found=[_hit("Điều 12")])
    assert service._conditions_hits("tuổi chịu trách nhiệm hình sự", [])[0] == []
    assert calls == []


def test_a_failed_search_only_means_no_extra_article(dummy_settings_env, monkeypatch):
    service, _ = _service(monkeypatch, error=RuntimeError("index missing"))
    assert service._conditions_hits("tuổi chịu trách nhiệm hình sự", [_hit("Điều 173")])[0] == []


def test_retrieve_node_puts_the_condition_article_after_the_main_ones(
    dummy_settings_env, monkeypatch
):
    service = AskService()
    monkeypatch.setattr(service, "_consume_speculative_embed", lambda query: None)
    monkeypatch.setattr(service.embedder, "embed_text", lambda text: [0.1, 0.2])
    monkeypatch.setattr(
        service.es_store,
        "hybrid_search",
        lambda vector, text, pool_size=None: [_hit("Điều 173", score=0.03), _hit("Điều 369", score=0.03)],
    )
    monkeypatch.setattr(service.es_store, "knn_search", lambda vector, k: [_hit("Điều 12")])
    monkeypatch.setattr(service, "_expand_hits_to_full_articles", lambda hits: hits)

    result = service._retrieve_node(
        {
            "request_id": "r",
            "question": "Em trai tôi lấy trộm xe máy, có bị truy cứu không?",
            "question_vi": "Em trai tôi lấy trộm xe máy, có bị truy cứu không?",
            "retrieval_query_vi": "Lấy trộm xe máy có bị truy cứu trách nhiệm hình sự không",
            "conditions_query_vi": "tuổi chịu trách nhiệm hình sự",
            "history_text": "",
        }
    )

    assert [c.article for c in result["citations"]] == ["Điều 173", "Điều 369", "Điều 12"]
    assert "Điều 12" in result["reference_text"]
