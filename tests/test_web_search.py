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
        if len(args) > 7 and args[7]:
            calls[-1]["attachments"] = args[7]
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


# --- A file attached -------------------------------------------------------


CONTRACT = """HỢP ĐỒNG THUÊ NHÀ Ở
Bên A (cho thuê): Nguyễn Văn An. Bên B (thuê): Trần Thị Bình.
Căn nhà số 12 đường Hoa Mai, Quận 3. Điện thoại 0912 345 678.
Giá thuê 9.500.000 đồng/tháng. Ngày 01/03/2026."""


def _with_attachment(monkeypatch, service, text=CONTRACT, mime="text/plain"):
    from src.services.attachment_service import ResolvedAttachment

    contract = ResolvedAttachment("hop-dong.txt", mime, None, text)
    monkeypatch.setattr(service.attachment_service, "resolve", lambda attachments: [contract])
    return contract


def _documents(monkeypatch, service, citations=(), text=""):
    monkeypatch.setattr(
        service,
        "_retrieve_node",
        lambda state: {"citations": list(citations), "reference_text": text},
    )


def test_attachment_with_no_documents_is_answered_from_the_web_and_the_file(
    web_env, monkeypatch
):
    service, calls = _service(
        monkeypatch,
        WEB,
        [
            [NO_CONTEXT_MARKER, " Không có tài liệu."],
            ["Hợp đồng ghi 24 tháng, theo quy định.[[1]]"],
        ],
    )
    _with_attachment(monkeypatch, service)
    _documents(monkeypatch, service)

    events = list(service.ask_stream("hợp đồng này có hợp lệ không", []))

    assert [c["web"] for c in calls] == [False, True]
    # The file goes to the web answer too.
    assert calls[1]["attachments"]
    assert events[-1]["status"] == AskStatus.ANSWERED.value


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
    _documents(monkeypatch, service)

    events = list(service.ask_stream("hợp đồng này có hợp lệ không", []))

    assert [c["web"] for c in calls] == [False, False]
    chunks = "".join(e["text"] for e in events if e["type"] == "chunk")
    assert chunks == "Hợp đồng ghi giá thuê cố định 12 tháng."
    assert events[-1]["status"] == AskStatus.ANSWERED.value


def test_documents_found_are_kept_when_the_web_has_nothing(web_env, monkeypatch):
    citation = Citation(
        index=1, text="Luật Nhà ở 2023 - Điều 163", content="x", document_title="Luật Nhà ở", score=0.5
    )
    service, calls = _service(
        monkeypatch,
        [],
        [[NO_CONTEXT_MARKER, " Không có."], ["Theo Điều 163.[[1]]"]],
    )
    _with_attachment(monkeypatch, service)
    _documents(monkeypatch, service, [citation], "--- TÀI LIỆU 1")

    events = list(service.ask_stream("hợp đồng này có hợp lệ không", []))

    assert calls[1]["reference_text"] == "--- TÀI LIỆU 1"
    sent = next(e for e in events if e["type"] == "citations")["citations"]
    assert [c["text"] for c in sent] == ["Luật Nhà ở 2023 - Điều 163"]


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
    _documents(monkeypatch, service)

    events = list(service.ask_stream("nuôi chim yến", []))

    assert len(calls) == 2
    chunks = "".join(e["text"] for e in events if e["type"] == "chunk")
    assert NO_CONTEXT_MARKER not in chunks
    assert events[-1]["status"] == AskStatus.NO_CONTEXT.value


def test_without_an_attachment_nothing_changes(web_env, monkeypatch):
    service, calls = _service(monkeypatch, [], [])
    _documents(monkeypatch, service)

    events = list(service.ask_stream("nuôi chim yến", []))

    assert calls == []
    assert events[-1]["status"] == AskStatus.NO_CONTEXT.value


def test_web_query_carries_no_private_details(web_env, monkeypatch):
    service, _ = _service(monkeypatch, WEB, [["x"], ["y"]])
    contract = _with_attachment(monkeypatch, service)
    seen = []
    monkeypatch.setattr(service.web_search, "search", lambda q: seen.append(q) or WEB)

    service._web_search_node(
        {
            "question": "q",
            "web_query_vi": "hợp đồng thuê nhà của Nguyễn Văn An ở Hoa Mai giá 9.500.000 đồng "
            "ngày 01/03/2026 sđt 0912 345 678 email an@x.vn có hợp lệ không theo Luật Nhà ở 2023",
            "retrieval_query": "hợp đồng này có hợp lệ không",
            "attachments": [contract],
        }
    )

    assert "Luật Nhà ở 2023" in seen[0] and "hợp lệ" in seen[0]
    for secret in ("Nguyễn", "Hoa Mai", "9.500.000", "01/03", "0912", "an@x.vn"):
        assert secret not in seen[0]


def test_web_query_without_attachments_is_left_alone(web_env, monkeypatch):
    service, _ = _service(monkeypatch, WEB, [["x"]])
    seen = []
    monkeypatch.setattr(service.web_search, "search", lambda q: seen.append(q) or WEB)
    query = "vượt quá 9.500.000 đồng ngày 01/03/2026"

    service._web_search_node({"question": "q", "web_query_vi": query})

    assert seen == [query]


@pytest.mark.parametrize(
    "query",
    ["khoản 2 Điều 134 Bộ luật Hình sự 2015", "Nghị định 100/2019/NĐ-CP nồng độ cồn", "Luật số 12/2017/QH14"],
)
def test_laws_and_articles_survive_the_scrub(query):
    from src.services.private_details import scrub_private_details

    assert scrub_private_details(query, []) == query


def _scrub(query, text):
    from src.services.attachment_service import ResolvedAttachment
    from src.services.private_details import scrub_private_details

    return scrub_private_details(
        query, [ResolvedAttachment("a.txt", "text/plain", None, text)]
    )


@pytest.mark.parametrize(
    "file_text",
    [
        "BÊN A: NGUYỄN VĂN AN, sinh năm 1980",
        "ÔNG NGUYỄN VĂN AN - BÊN CHO THUÊ",
        "Bên A (cho thuê): Nguyễn Văn An. Bên B",
        "Người thuê Nguyễn Văn An Bên B",
    ],
)
def test_a_persons_name_goes_however_the_file_writes_it(file_text):
    query = "hợp đồng thuê nhà của Nguyễn Văn An có hợp lệ không"
    assert _scrub(query, file_text) == "hợp đồng thuê nhà của có hợp lệ không"
    assert "NGUYỄN" not in _scrub(query.replace("Nguyễn Văn An", "NGUYỄN VĂN AN"), file_text)


def test_a_name_ending_in_a_letter():
    assert "Nguyễn" not in _scrub("hợp đồng của Nguyễn Văn A có hợp lệ", "Bên A: Nguyễn Văn A")


@pytest.mark.parametrize(
    ("query", "file_text"),
    [
        # Headings and legal words of the file don't take the topic out.
        ("điều kiện mua bán căn hộ chung cư", "HỢP ĐỒNG MUA BÁN CĂN HỘ CHUNG CƯ\nCăn Hộ Chung Cư"),
        ("hồ sơ vay vốn ngân hàng", "HỒ SƠ VAY VỐN\nHồ Sơ Vay Vốn"),
        ("quy định về vũ khí", "VŨ KHÍ\nVũ Khí Quân Dụng"),
        ("thủ tục hợp đồng lao động", "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM\nHỢP ĐỒNG LAO ĐỘNG"),
        ("lưu trữ lý do cao tầng", "LƯU TRỮ LÝ DO CAO TẦNG"),
        ("bộ luật lao động điều 35", "Bộ Luật Lao Động Điều 35"),
    ],
)
def test_the_topic_is_not_taken_out(query, file_text):
    assert _scrub(query, file_text) == query


def test_a_street_or_company_goes_as_the_file_writes_it():
    text = "Căn nhà đường Hoa Mai, Công ty Ánh Dương Xanh"
    assert _scrub("thuê nhà đường Hoa Mai của Ánh Dương Xanh", text) == "thuê nhà đường của"


@pytest.mark.parametrize("address", ["số 12 ngõ 34", "số nhà 12A", "hẻm 5/6", "căn hộ 1203", "tổ 3"])
def test_house_numbers_go(address):
    assert _scrub(f"tranh chấp {address} phường này", "x") == "tranh chấp phường này"


def test_a_name_the_user_typed_is_not_looked_for():
    # A limit: only the file's names are known.
    assert "Nguyễn Văn An" in _scrub("Nguyễn Văn An có phải bồi thường không", "không có tên")


def test_taking_out_is_logged_without_what_was_taken(capsys):
    _scrub("thuê nhà của Nguyễn Văn An", "Nguyễn Văn An")
    out = capsys.readouterr().out
    assert "private details" in out and "Nguyễn" not in out


def test_a_company_written_in_capitals_goes():
    text = "BÊN A: CÔNG TY TNHH SAO MAI. BÊN B"
    assert _scrub("công ty Sao Mai sa thải trái luật", text) == "công ty sa thải trái luật"
    assert _scrub("công ty cổ phần thành lập thế nào", text) == "công ty cổ phần thành lập thế nào"


def test_a_place_named_like_a_person_goes_too():
    # Known: a place that starts with a surname reads like a person.
    assert _scrub("thuê nhà ở Hồ Chí Minh có cần công chứng", "Quận 3, TP Hồ Chí Minh") == (
        "thuê nhà ở có cần công chứng"
    )


def test_a_file_from_an_earlier_turn_is_still_looked_for(web_env, monkeypatch):
    from src.schemas.ask import AttachmentInput, ChatRole, ChatTurn

    service, _ = _service(monkeypatch, WEB, [["*Từ web.*\n\nTheo luật.[[1]]"]])
    _classify_as(
        monkeypatch,
        service,
        wants_web_search=True,
        web_query_vi="hợp đồng của Nguyễn Văn An giá 9.500.000 đồng có hợp lệ không",
    )
    seen = []
    monkeypatch.setattr(service.web_search, "search", lambda q: seen.append(q) or WEB)
    history = [
        ChatTurn(
            role=ChatRole.USER,
            content="tóm tắt hợp đồng",
            attachments=[
                AttachmentInput(
                    objectKey="k", fileName="a.txt", mimeType="text/plain",
                    extractedText=CONTRACT,
                )
            ],
        ),
        ChatTurn(role=ChatRole.ASSISTANT, content="Bên A là Nguyễn Văn An."),
    ]

    # Nothing attached this turn.
    list(service.ask_stream("tìm trên web giúp tôi", history))

    assert len(seen) == 1 and "hợp lệ" in seen[0]
    assert "Nguyễn" not in seen[0] and "9.500.000" not in seen[0]


SUMMARY = (
    "Người dùng gửi hợp đồng giữa Nguyễn Văn An và Trần Thị Bình, căn nhà số 12 "
    "ngõ 34, điện thoại 0912 345 678, email an@x.vn."
)


def test_a_file_only_the_summary_remembers_is_looked_for_too(web_env, monkeypatch):
    service, _ = _service(monkeypatch, WEB, [["x"]])
    seen = []
    monkeypatch.setattr(service.web_search, "search", lambda q: seen.append(q) or WEB)

    service._web_search_node(
        {
            "question": "có hợp lệ không",
            "web_query_vi": "hợp đồng của nguyễn văn an số 12 ngõ 34 sđt 0912 345 678 "
            "an@x.vn tiền cọc 15 triệu có hợp lệ không",
            "history_summary": SUMMARY,
        }
    )

    for secret in ("nguyễn", "số 12", "ngõ 34", "0912", "an@x.vn"):
        assert secret not in seen[0]
    assert "15 triệu" in seen[0] and "hợp lệ" in seen[0]


def test_what_the_user_types_now_is_kept_with_a_summary():
    from src.services.private_details import scrub_summary_details

    query = "trộm 15.000.000 đồng của Nguyễn Văn An"
    assert scrub_summary_details(query, SUMMARY, f"Tôi {query} thì sao") == query
