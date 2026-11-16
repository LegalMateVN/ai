"""Tests for the web-search fallback: WebSearchService (official domains
first, general search only when too few results, score filter, cache,
never raises) and AskService's web path (no document hits -> web ->
generate_web; NO_CONTEXT from documents -> web; nothing on the web ->
generated no_context reply).

Uses dummy_settings_env (see conftest.py) so it needs NO real Gemini or
Tavily key; Tavily is replaced by a fake httpx client.
"""

import httpx
import pytest

from src.core.config import get_settings
from src.schemas.ask import AskIntent, AskStatus, Citation
from src.services import web_search_service
from src.services.ask_service import AskService
from src.services.generation_service import NO_CONTEXT_MARKER
from src.services.intent_guard_service import IntentClassification
from src.services.web_search_service import WebResult, WebSearchService


@pytest.fixture
def web_env(dummy_settings_env, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    get_settings.cache_clear()
    web_search_service._CACHE.clear()
    yield
    web_search_service._CACHE.clear()


class _FakeHttp:
    """Answers each Tavily call from `pages` in order, recording payloads."""

    def __init__(self, *pages):
        self.pages = list(pages)
        self.payloads: list[dict] = []

    def post(self, url, json, headers, timeout):
        self.payloads.append(json)
        page = self.pages.pop(0)
        if isinstance(page, Exception):
            raise page
        return httpx.Response(200, json={"results": page}, request=httpx.Request("POST", url))


def _item(url, score=0.9, content="Nội dung quy định"):
    return {"url": url, "title": f"Bài {url}", "content": content, "score": score}


def test_official_domains_first_and_enough_results_skip_general_search(web_env):
    http = _FakeHttp([_item("https://vbpl.vn/a"), _item("https://www.thuvienphapluat.vn/b")])

    results = WebSearchService(http).search("nuôi chim yến")

    assert len(http.payloads) == 1
    assert "vbpl.vn" in http.payloads[0]["include_domains"]
    assert [r.site for r in results] == ["vbpl.vn", "thuvienphapluat.vn"]
    assert all(r.official for r in results)


def test_general_search_fills_in_and_low_scores_are_dropped(web_env):
    http = _FakeHttp(
        [_item("https://vbpl.vn/a"), _item("https://chinhphu.vn/low", score=0.2)],
        [_item("https://vbpl.vn/a"), _item("https://baomoi.com/c", score=0.7)],
    )

    results = WebSearchService(http).search("nuôi chim yến")

    assert len(http.payloads) == 2
    assert "include_domains" not in http.payloads[1]
    assert [(r.url, r.official) for r in results] == [
        ("https://vbpl.vn/a", True),
        ("https://baomoi.com/c", False),
    ]


def test_errors_return_empty_and_results_are_cached(web_env):
    assert WebSearchService(_FakeHttp(RuntimeError("timeout"), RuntimeError("timeout"))).search("q") == []

    http = _FakeHttp([_item("https://vbpl.vn/a"), _item("https://vbpl.vn/b")])
    first = WebSearchService(http).search("câu hỏi lặp lại")
    second = WebSearchService(_FakeHttp()).search("câu hỏi lặp lại")
    assert second == first


def test_disabled_without_key(dummy_settings_env):
    assert WebSearchService(_FakeHttp()).search("q") == []


# --- AskService web path -----------------------------------------------------


def _service(monkeypatch, web_results, generated):
    service = AskService()
    calls: list[dict] = []

    def _fake_classify(question, history_text="", attachments=None, practice_areas=None):
        return IntentClassification(
            intent=AskIntent.LEGAL,
            is_reformat_only=False,
            is_full_history_summary=False,
            is_greeting=False,
            language="Vietnamese",
            question_vi=question,
            retrieval_query_vi=question,
        )

    def _fake_stream(*args, web=False, **kwargs):
        calls.append({"web": web, "reference_text": args[2]})
        return iter(generated.pop(0))

    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(service.guard, "classify", _fake_classify)
    monkeypatch.setattr(service.web_search, "search", lambda query: web_results)
    monkeypatch.setattr(service.generator, "generate_answer_stream", _fake_stream)
    monkeypatch.setattr(
        service.generator,
        "compose_response_stream",
        lambda *a, **k: iter(["Chưa tìm thấy."]),
    )
    return service, calls


WEB = [
    WebResult("Luật Chăn nuôi", "https://vbpl.vn/a", "Nội dung A", 0.9, "vbpl.vn", True),
    WebResult("Bài viết", "https://baomoi.com/b", "Nội dung B", 0.7, "baomoi.com", False),
]


def test_no_document_hits_answers_from_the_web(web_env, monkeypatch):
    service, calls = _service(
        monkeypatch, WEB, [["*Thông tin từ web.*\n\n", "Theo luật [[1]]."]]
    )
    monkeypatch.setattr(service, "_retrieve_node", lambda state: {"citations": []})

    events = list(service.ask_stream("nuôi chim yến", []))

    assert calls == [{"web": True, "reference_text": calls[0]["reference_text"]}]
    assert "NGUỒN WEB 1" in calls[0]["reference_text"]
    assert "Loại: chính thống" in calls[0]["reference_text"]
    assert {"type": "status", "text": "Đang tìm kiếm trên web..."} in events
    citations = next(e for e in events if e["type"] == "citations")["citations"]
    assert [(c["source_type"], c["url"], c["site"]) for c in citations] == [
        ("web", "https://vbpl.vn/a", "vbpl.vn")
    ]
    assert events[-1]["status"] == AskStatus.ANSWERED.value


def test_irrelevant_documents_switch_to_web_before_showing_anything(web_env, monkeypatch):
    service, calls = _service(
        monkeypatch,
        WEB,
        [
            [NO_CONTEXT_MARKER, " Không có tài liệu."],
            ["*Thông tin từ web.*\n\nTheo luật [[2]]."],
        ],
    )
    doc = Citation(index=1, text="Điều 1", content="x", score=1.0)
    monkeypatch.setattr(
        service,
        "_retrieve_node",
        lambda state: {"citations": [doc], "reference_text": "TÀI LIỆU 1"},
    )

    events = list(service.ask_stream("nuôi chim yến", []))

    assert [c["web"] for c in calls] == [False, True]
    chunks = "".join(e["text"] for e in events if e["type"] == "chunk")
    assert NO_CONTEXT_MARKER not in chunks
    assert "Không có tài liệu" not in chunks
    citations = next(e for e in events if e["type"] == "citations")["citations"]
    assert [c["url"] for c in citations] == ["https://baomoi.com/b"]


def test_nothing_on_the_web_gives_the_generated_no_context_reply(web_env, monkeypatch):
    service, calls = _service(monkeypatch, [], [])
    monkeypatch.setattr(service, "_retrieve_node", lambda state: {"citations": []})

    events = list(service.ask_stream("nuôi chim yến", []))

    assert calls == []
    assert events[-1]["status"] == AskStatus.NO_CONTEXT.value


def test_graph_path_reaches_generate_web(web_env, monkeypatch):
    service, _ = _service(monkeypatch, WEB, [])
    monkeypatch.setattr(service, "_retrieve_node", lambda state: {"citations": []})
    monkeypatch.setattr(
        service.generator,
        "generate_answer",
        lambda *a, web=False, **k: "*Từ web.*\n\nTheo luật [[1]]." if web else NO_CONTEXT_MARKER,
    )
    service.app = service._build_graph()

    response = service.ask("nuôi chim yến", [])

    assert response.status == AskStatus.ANSWERED
    assert response.citations[0].source_type == "web"
