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

    def _fake_classify(
        question, history_text="", attachments=None, practice_areas=None, persona=None
    ):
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


# --- Web query (legal terms) and explicit "search the web" requests ----------


def _classify_as(monkeypatch, service, **fields):
    def _fake_classify(
        question, history_text="", attachments=None, practice_areas=None, persona=None
    ):
        base = dict(
            intent=AskIntent.LEGAL,
            is_reformat_only=False,
            is_full_history_summary=False,
            is_greeting=False,
            language="Vietnamese",
            question_vi=question,
            retrieval_query_vi=question,
        )
        base.update(fields)
        return IntentClassification(**base)

    monkeypatch.setattr(service.guard, "classify", _fake_classify)


def test_web_search_uses_web_query_then_falls_back_to_retrieval_query(web_env, monkeypatch):
    service, _ = _service(monkeypatch, [], [])
    _classify_as(monkeypatch, service, web_query_vi="tội giết người nước ngoài")
    monkeypatch.setattr(service, "_retrieve_node", lambda state: {"citations": []})
    queries: list[str] = []
    monkeypatch.setattr(
        service.web_search, "search", lambda q: queries.append(q) or []
    )

    events = list(service.ask_stream("thu tieu nguoi nuoc ngoai", []))

    assert queries == ["tội giết người nước ngoài", "thu tieu nguoi nuoc ngoai"]
    assert events[-1]["status"] == AskStatus.NO_CONTEXT.value


def test_web_query_hit_skips_the_fallback_query(web_env, monkeypatch):
    service, calls = _service(monkeypatch, WEB, [["*Từ web.*\n\nTheo luật [[1]]."]])
    _classify_as(monkeypatch, service, web_query_vi="tội giết người")
    monkeypatch.setattr(service, "_retrieve_node", lambda state: {"citations": []})
    queries: list[str] = []
    monkeypatch.setattr(
        service.web_search, "search", lambda q: queries.append(q) or WEB
    )

    list(service.ask_stream("thu tieu", []))

    assert queries == ["tội giết người"]
    assert [c["web"] for c in calls] == [True]


def test_asking_to_search_the_web_skips_the_document_store(web_env, monkeypatch):
    service, _ = _service(monkeypatch, WEB, [])
    _classify_as(
        monkeypatch,
        service,
        question_vi="tìm trên web giúp tôi",
        retrieval_query_vi="Tội giết người nước ngoài bị phạt thế nào",
        wants_web_search=True,
        web_query_vi="mức phạt tội giết người",
    )

    def _no_retrieve(state):
        raise AssertionError("document store must be skipped")

    monkeypatch.setattr(service, "_retrieve_node", _no_retrieve)
    questions: list[str] = []

    def _fake_stream(question, *args, web=False, **kwargs):
        questions.append(question)
        return iter(["*Từ web.*\n\nTheo luật [[1]]."])

    monkeypatch.setattr(service.generator, "generate_answer_stream", _fake_stream)

    events = list(service.ask_stream("tìm trên web giúp tôi", []))

    assert events[-1]["status"] == AskStatus.ANSWERED.value
    assert "Tội giết người nước ngoài bị phạt thế nào" in questions[0]
    assert questions[0].startswith("tìm trên web giúp tôi")


def test_asking_to_search_the_web_routes_the_graph_to_web_search(web_env, monkeypatch):
    service, _ = _service(monkeypatch, WEB, [])
    state = {"intent_status": AskIntent.LEGAL.value, "wants_web_search": True}
    assert service._route_intent(state) == "tim_tren_web"
    state["wants_web_search"] = False
    assert service._route_intent(state) == "hop_le"


# --- A file attached, and no legal basis anywhere ---------------------------


def _with_attachment(monkeypatch, service):
    from src.services.attachment_service import ResolvedAttachment

    contract = ResolvedAttachment(
        file_name="hop-dong.txt",
        mime_type="text/plain",
        image_bytes=None,
        extracted_text="Hợp đồng thuê nhà",
    )
    monkeypatch.setattr(
        service.attachment_service, "resolve", lambda attachments: [contract]
    )


def test_attachment_is_answered_when_neither_documents_nor_web_apply(
    web_env, monkeypatch
):
    service, calls = _service(
        monkeypatch,
        [],
        [
            [NO_CONTEXT_MARKER, " Không có tài liệu."],
            ["Hợp đồng ghi giá thuê cố định 12 tháng."],
        ],
    )
    _with_attachment(monkeypatch, service)
    monkeypatch.setattr(
        service, "_retrieve_node", lambda state: {"citations": [], "reference_text": ""}
    )

    events = list(service.ask_stream("hợp đồng này có hợp lệ không", []))

    assert [c["web"] for c in calls] == [False, False]
    chunks = "".join(e["text"] for e in events if e["type"] == "chunk")
    assert chunks == "Hợp đồng ghi giá thuê cố định 12 tháng."
    assert events[-1]["status"] == AskStatus.ANSWERED.value


def test_unrelated_attachment_still_ends_after_one_more_try(web_env, monkeypatch):
    service, calls = _service(
        monkeypatch,
        [],
        [
            [NO_CONTEXT_MARKER, " Không có tài liệu."],
            [NO_CONTEXT_MARKER, " Tôi không tìm thấy thông tin."],
        ],
    )
    _with_attachment(monkeypatch, service)
    monkeypatch.setattr(
        service, "_retrieve_node", lambda state: {"citations": [], "reference_text": ""}
    )

    events = list(service.ask_stream("nuôi chim yến", []))

    assert len(calls) == 2
    chunks = "".join(e["text"] for e in events if e["type"] == "chunk")
    assert NO_CONTEXT_MARKER not in chunks
    assert events[-1]["status"] == AskStatus.NO_CONTEXT.value


def test_graph_answers_the_attachment_too(web_env, monkeypatch):
    service, _ = _service(monkeypatch, [], [])
    _with_attachment(monkeypatch, service)
    monkeypatch.setattr(
        service, "_retrieve_node", lambda state: {"citations": [], "reference_text": ""}
    )
    answers = [f"{NO_CONTEXT_MARKER} Không có.", "Hợp đồng ghi giá cố định."]
    questions: list[str] = []

    def _fake_answer(question, *args, **kwargs):
        questions.append(question)
        return answers.pop(0)

    monkeypatch.setattr(service.generator, "generate_answer", _fake_answer)
    service.app = service._build_graph()

    response = service.ask("hợp đồng này có hợp lệ không", [])

    assert response.answer == "Hợp đồng ghi giá cố định."
    assert response.status == AskStatus.ANSWERED
    assert len(questions) == 2 and "file/ảnh đính kèm" in questions[1]
