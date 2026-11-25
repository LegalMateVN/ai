"""The conditions search: a lite call (ConditionsQueryService) writes a
query for a condition about the person the question is about, started in
the background alongside the guard; _retrieve_node adds the closest
article when it is close enough and not already among the main results
(AskService._maybe_start_conditions_search / _conditions_hits)."""

import json
import threading

import pytest

from src.schemas.token_usage import TokenUsage
from src.services.ask_service import AskService
from src.services.conditions_query_service import (
    CONDITIONS_QUERY_PROMPT,
    ConditionsQueryService,
)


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


def _service(monkeypatch, query="tuổi chịu trách nhiệm hình sự", found=None, error=None):
    service = AskService()
    seen: dict = {"embedded": []}

    def fake_write(question, history_text=""):
        seen["question"] = question
        return query, TokenUsage(prompt_tokens=50)

    def fake_embed(text):
        seen["embedded"].append(text)
        return [0.1, 0.2]

    def fake_knn(vector, k):
        if error:
            raise error
        return (found or [])[:k]

    monkeypatch.setattr(service.conditions_query, "write", fake_write)
    monkeypatch.setattr(service.conditions_embedder, "embed_text", fake_embed)
    monkeypatch.setattr(service.es_store, "knn_search", fake_knn)
    return service, seen


def _extra(service, question, hits):
    service._maybe_start_conditions_search(question, "")
    extra, usage = service._conditions_hits(hits)
    return [source["metadata"]["article"] for source, _ in extra], usage


def test_the_closest_article_is_added(dummy_settings_env, monkeypatch):
    service, seen = _service(monkeypatch, found=[_hit("Điều 12"), _hit("Điều 52", score=0.86)])

    articles, usage = _extra(service, "Em trai tôi lấy trộm xe máy?", [_hit("Điều 173")])

    assert seen["question"] == "Em trai tôi lấy trộm xe máy?"
    assert seen["embedded"] == ["tuổi chịu trách nhiệm hình sự"]
    assert articles == ["Điều 12"]
    assert usage.prompt_tokens >= 50


def test_nothing_when_the_main_search_already_has_it(dummy_settings_env, monkeypatch):
    # The closest article (another clause of it, even) is already there:
    # nothing is added — not the next, weaker one.
    service, _ = _service(monkeypatch, found=[_hit("Điều 12", "Khoản 2"), _hit("Điều 52", score=0.91)])
    assert _extra(service, "q", [_hit("Điều 12")])[0] == []


def test_nothing_when_the_closest_article_is_off_topic(dummy_settings_env, monkeypatch):
    # The corpus doesn't have the condition (e.g. retirement age in a
    # Penal-Code-only corpus): its closest article is not close enough.
    service, _ = _service(monkeypatch, query="độ tuổi nghỉ hưu", found=[_hit("Điều 51", score=0.811)])
    assert _extra(service, "q", [_hit("Điều 173")])[0] == []


def test_more_articles_when_configured(dummy_settings_env, monkeypatch):
    monkeypatch.setenv("RETRIEVAL_CONDITIONS_TOP_K", "2")
    from src.core.config import get_settings

    get_settings.cache_clear()
    service, _ = _service(
        monkeypatch,
        found=[_hit("Điều 12"), _hit("Điều 12", "Khoản 2"), _hit("Điều 21", score=0.90), _hit("Điều 14")],
    )
    assert _extra(service, "q", [_hit("Điều 173")])[0] == ["Điều 12", "Điều 21"]


def test_no_query_means_no_search(dummy_settings_env, monkeypatch):
    service, seen = _service(monkeypatch, query="", found=[_hit("Điều 12")])
    assert _extra(service, "Bộ luật Hình sự có nhiệm vụ gì?", [])[0] == []
    assert seen["embedded"] == []


def test_switched_off_means_no_call(dummy_settings_env, monkeypatch):
    monkeypatch.setenv("RETRIEVAL_CONDITIONS_TOP_K", "0")
    from src.core.config import get_settings

    get_settings.cache_clear()
    service, seen = _service(monkeypatch, found=[_hit("Điều 12")])
    assert _extra(service, "q", [])[0] == []
    assert "question" not in seen


def test_a_failed_search_only_means_no_extra_article(dummy_settings_env, monkeypatch):
    service, _ = _service(monkeypatch, error=RuntimeError("index missing"))
    assert _extra(service, "q", [_hit("Điều 173")])[0] == []


def test_a_slow_search_is_not_waited_for(dummy_settings_env, monkeypatch):
    monkeypatch.setenv("CONDITIONS_QUERY_TIMEOUT_SECONDS", "0.2")
    from src.core.config import get_settings

    get_settings.cache_clear()
    service, _ = _service(monkeypatch, found=[_hit("Điều 12")])
    release = threading.Event()
    monkeypatch.setattr(
        service.conditions_query, "write", lambda q, h="": (release.wait(5), ("tuổi", TokenUsage()))[1]
    )
    assert _extra(service, "q", [_hit("Điều 173")])[0] == []
    release.set()


def test_not_started_means_nothing(dummy_settings_env):
    assert AskService()._conditions_hits([_hit("Điều 173")])[0] == []


def test_retrieve_node_puts_the_condition_article_after_the_main_ones(
    dummy_settings_env, monkeypatch
):
    service, _ = _service(monkeypatch, found=[_hit("Điều 12")])
    monkeypatch.setattr(service, "_consume_speculative_embed", lambda query: None)
    monkeypatch.setattr(service.embedder, "embed_text", lambda text: [0.1, 0.2])
    monkeypatch.setattr(
        service.es_store,
        "hybrid_search",
        lambda vector, text, pool_size=None: [_hit("Điều 173", score=0.03), _hit("Điều 369", score=0.03)],
    )
    monkeypatch.setattr(service, "_expand_hits_to_full_articles", lambda hits: hits)
    question = "Em trai tôi lấy trộm xe máy, có bị truy cứu không?"
    service._maybe_start_conditions_search(question, "")

    result = service._retrieve_node(
        {
            "request_id": "r",
            "question": question,
            "question_vi": question,
            "retrieval_query_vi": "Lấy trộm xe máy có bị truy cứu trách nhiệm hình sự không",
            "history_text": "",
        }
    )

    assert [c.article for c in result["citations"]] == ["Điều 173", "Điều 369", "Điều 12"]
    assert "Điều 12" in result["reference_text"]


# --- The lite call itself ---------------------------------------------------


class _Models:
    def __init__(self, reply):
        self.reply = reply
        self.requests: list[dict] = []

    def generate_content(self, **kwargs):
        self.requests.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        reply = self.reply

        class _Response:
            text = reply
            usage_metadata = None

        return _Response()


@pytest.mark.real_conditions_query
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (json.dumps({"query": "  độ tuổi chịu trách   nhiệm hình sự "}), "độ tuổi chịu trách nhiệm hình sự"),
        (json.dumps({"query": ""}), ""),
        ('{"query": "độ tu', ""),
        (RuntimeError("429"), ""),
    ],
)
def test_the_call_returns_a_query_or_nothing(dummy_settings_env, reply, expected):
    service = ConditionsQueryService()
    models = _Models(reply)
    service.client = type("_Client", (), {"models": models})()

    query, _ = service.write("Em trai tôi lấy trộm xe máy?", "lịch sử")

    assert query == expected
    (request,) = models.requests
    assert request["model"] == service.settings.intent_guard_model
    assert request["config"].system_instruction == CONDITIONS_QUERY_PROMPT
    assert request["config"].thinking_config.thinking_budget == 0
    assert request["config"].http_options.timeout == 4000
    assert request["contents"].endswith("[CÂU HỎI HIỆN TẠI]\nEm trai tôi lấy trộm xe máy?")
