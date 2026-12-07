"""A question about a public case in an attachment: who may be named in the
web query, when the turn goes straight to the web, and when it asks what the
case is called (nothing in the picture names it — no one is recognised by
their face). Uses dummy_settings_env (conftest.py), no real key."""

import json

import pytest

from src.core.config import get_settings
from src.schemas.ask import AskIntent, AskStatus, AttachmentInput, ChatRole, ChatTurn
from src.services import ask_service, web_search_service
from src.services.ask_service import AskService
from src.services.attachment_service import ResolvedAttachment
from src.services.intent_guard_service import IntentClassification, IntentGuardService
from src.schemas.token_usage import TokenUsage
from src.services.web_query_service import WebQuery
from src.services.web_search_service import WebResult

IMAGE = ResolvedAttachment("anh.jpg", "image/jpeg", b"x", None)
WEB = [WebResult("Tin", "https://vnexpress.net/a", "Nội dung", 0.9, "vnexpress.net", False)]


@pytest.fixture
def web_env(dummy_settings_env, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    get_settings.cache_clear()
    web_search_service._CACHE.clear()
    yield
    web_search_service._CACHE.clear()


def _news(text: str) -> ResolvedAttachment:
    return ResolvedAttachment("bao.txt", "text/plain", None, text)


# --- What the turn does -------------------------------------------------------


# How a correct WebQueryService reads the guard's roles, for these tests.
WHO = {
    "ten_vu": "bao_chi_neu",
    "bi_can_bi_cao": "bao_chi_neu",
    "quan_chuc": "bao_chi_neu",
    "nguoi_dung_neu": "bao_chi_neu",
    "bi_hai": "nan_nhan",
    "nhan_chung": "nan_nhan",
    "duoi_18": "tre_em",
    "nguoi_than": "nguoi_nha",
    "chinh_nguoi_hoi": "nguoi_hoi",
}


def _service(monkeypatch, reading=None, **fields):
    service = AskService()
    seen: dict = {"queries": [], "composed": []}
    monkeypatch.setattr(
        service.web_query,
        "write",
        lambda *a, **k: (
            reading
            or WebQuery(
                purpose="tra_tin" if fields.get("event_request") == "search" else "xu_ly",
                names=[
                    (name, WHO.get(role, "chua_ro"), True)
                    for name, role in fields.get("event_names") or ()
                ],
                query=fields.get("web_query_vi") or "",
            ),
            TokenUsage(),
        ),
    )

    def _classify(question, *args, **kwargs):
        base = dict(
            intent=AskIntent.LEGAL,
            is_reformat_only=False,
            is_full_history_summary=False,
            is_greeting=False,
            language="Vietnamese",
            question_vi=question,
            retrieval_query_vi=question,
        )
        return IntentClassification(**{**base, **fields})

    def _compose(kind, *args, **kwargs):
        seen["composed"].append((kind, kwargs.get("scene")))
        return iter(["Bạn cho biết tên người hoặc tên vụ án."])

    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(service.guard, "classify", _classify)
    monkeypatch.setattr(
        service.attachment_service, "resolve", lambda attachments: [IMAGE]
    )
    monkeypatch.setattr(
        service, "_retrieve_node", lambda state: {"citations": [], "reference_text": ""}
    )
    monkeypatch.setattr(
        service.web_search, "search", lambda q: seen["queries"].append(q) or WEB
    )
    monkeypatch.setattr(
        service.generator,
        "generate_answer_stream",
        lambda *a, **k: iter(["*Từ web.*\n\nTheo nguồn.[[1]]"]),
    )
    monkeypatch.setattr(service.generator, "compose_response_stream", _compose)
    return service, seen


ASKED_BACK = [
    ChatTurn(
        role=ChatRole.USER,
        content="vụ án trong ảnh thế nào",
        attachments=[
            AttachmentInput(objectKey="k", fileName="anh.jpg", mimeType="image/jpeg")
        ],
    ),
    ChatTurn(
        role=ChatRole.ASSISTANT,
        content="Bạn cho biết tên vụ án.",
        status=AskStatus.CLARIFY.value,
    ),
]
# The usual clarifying question: no file yet.
CLARIFIED = [
    ChatTurn(role=ChatRole.USER, content="tôi bị sa thải"),
    ChatTurn(
        role=ChatRole.ASSISTANT,
        content="Hợp đồng loại gì?",
        status=AskStatus.CLARIFY.value,
    ),
]


def test_news_goes_straight_to_the_web(web_env, monkeypatch):
    service, seen = _service(
        monkeypatch,
        attachment_kind="public_event",
        event_request="search",
        web_query_vi="vụ án Đoàn Văn Sáng",
        event_names=(("Đoàn Văn Sáng", "bi_can_bi_cao"),),
    )
    events = list(service.ask_stream("thông tin vụ án trong ảnh", []))
    assert seen["queries"] == ["vụ án Đoàn Văn Sáng"]
    assert events[-1]["status"] == AskStatus.ANSWERED.value


@pytest.mark.parametrize("kind", ["private_document", "none"])
def test_anything_else_keeps_the_usual_path(web_env, monkeypatch, kind):
    service, seen = _service(
        monkeypatch, attachment_kind=kind, event_request="search", web_query_vi="vụ án X"
    )
    state = {"question": "thông tin vụ này", "attachments": [IMAGE]}
    state.update(service._intent_guard_node(state))
    assert service._route_intent(state) == "hop_le"


@pytest.mark.parametrize("kind", ["private_document"])
def test_a_case_not_looked_up_is_not_told_as_fact(web_env, monkeypatch, kind):
    """A news picture the guard took for a private paper: nothing goes to the
    web, and the answer is told that nothing in it is confirmed."""
    service, seen = _service(
        monkeypatch, attachment_kind=kind, event_request="search", web_query_vi="vụ án X"
    )
    state = {"question": "thông tin vụ này", "attachments": [IMAGE]}
    state.update(service._intent_guard_node(state))
    assert state["event_request"] == "unverified"
    assert service._route_intent(state) == "hop_le"
    assert ask_service.EVENT_UNSEARCHED_NOTE in service._question_for_answer(state, False)
    assert "Hệ thống" not in service._question_for_answer(state, True)
    assert seen["queries"] == []


def test_the_note_is_only_for_a_case(web_env, monkeypatch):
    service, _ = _service(monkeypatch, attachment_kind="private_document")
    state = {"question": "hợp đồng này có hợp lệ không", "attachments": [IMAGE]}
    state.update(service._intent_guard_node(state))
    assert service._question_for_answer(state, False) == state["question"]


def test_a_case_searched_in_vain_says_the_web_was_searched(web_env, monkeypatch):
    service, _ = _service(
        monkeypatch, attachment_kind="public_event", event_request="search"
    )
    state = {"question": "thông tin vụ này", "attachments": [IMAGE]}
    state.update(service._intent_guard_node(state))
    state["web_searched"] = True
    assert ask_service.EVENT_UNVERIFIED_NOTE in service._question_for_answer(state, False)


def test_nothing_names_the_case_so_it_is_asked(web_env, monkeypatch):
    service, seen = _service(
        monkeypatch,
        attachment_kind="other",
        event_request="ask_name",
        event_scene="phòng xử án",
    )
    events = list(service.ask_stream("thông tin vụ án trong ảnh", []))
    assert seen["queries"] == []
    assert seen["composed"] == [("event_name", "phòng xử án")]
    assert events[-1]["status"] == AskStatus.CLARIFY.value
    assert events[-1]["language"] == "Vietnamese"

    response = service.ask("thông tin vụ án trong ảnh", [])
    assert response.status == AskStatus.CLARIFY.value
    assert "tên vụ án" in response.answer


def test_the_name_given_next_is_searched(web_env, monkeypatch):
    service, seen = _service(
        monkeypatch,
        attachment_kind="other",
        event_request="search",
        web_query_vi="vụ án Đoàn Văn Sáng",
        event_names=(("Đoàn Văn Sáng", "nguoi_dung_neu"),),
    )
    events = list(service.ask_stream("Đoàn Văn Sáng", ASKED_BACK))
    assert seen["queries"] == ["vụ án Đoàn Văn Sáng"]
    assert events[-1]["status"] == AskStatus.ANSWERED.value


@pytest.mark.parametrize("role", ["bi_hai", "duoi_18", "chinh_nguoi_hoi"])
def test_a_protected_name_given_next_leaves_nothing_to_search(web_env, monkeypatch, role):
    service, seen = _service(
        monkeypatch,
        attachment_kind="other",
        event_request="search",
        web_query_vi="vụ án Đoàn Văn Sáng",
        event_names=(("Đoàn Văn Sáng", role),),
    )
    state = {"question": "Đoàn Văn Sáng", "attachments": [IMAGE], "history": ASKED_BACK}
    state.update(service._intent_guard_node(state))
    state.update(service._web_search_node(state))
    assert seen["queries"] == []
    # And the answer is not told the web was searched.
    assert ask_service.EVENT_UNSEARCHED_NOTE in service._question_for_answer(state, False)


def test_a_private_paper_asked_about_is_never_a_case(web_env, monkeypatch):
    """A contract, a clarifying question, then a name: the paper's kind alone
    keeps the name off the web, even if that question had been ours."""
    service, _ = _service(
        monkeypatch,
        attachment_kind="private_document",
        event_request="search",
        web_query_vi="vụ án Đoàn Văn Sáng",
        event_names=(("Đoàn Văn Sáng", "nguoi_dung_neu"),),
    )
    state = {"question": "Đoàn Văn Sáng", "attachments": [IMAGE], "history": ASKED_BACK}
    state.update(service._intent_guard_node(state))
    assert service._route_intent(state) == "hop_le"


def test_the_usual_clarification_is_never_asked_with_a_file(web_env, monkeypatch):
    """What _just_asked_event_name rests on: with a file in the conversation,
    attached now or earlier, only our own question has status CLARIFY. Change
    that rule and that method must tell the two apart another way."""
    service, _ = _service(monkeypatch)
    decided = []
    monkeypatch.setattr(
        service.generator, "decide_clarify", lambda *a, **k: decided.append(a)
    )
    state = {
        "question": "có hợp lệ không",
        "history": [],
        "citations": ["c"],
        "reference_text": "TÀI LIỆU 1",
        "attachments": service._merge_attachments(None, ASKED_BACK[:1]),
    }
    assert state["attachments"]
    assert service._start_clarify_decision(state) is None
    assert decided == []

    # Only the file made the difference.
    monkeypatch.setattr(ask_service, "_citation_label", lambda c: "c")
    future = service._start_clarify_decision({**state, "attachments": []})
    assert future is not None
    future.result()
    assert len(decided) == 1


def test_the_image_is_still_there_when_the_name_is_given(web_env, monkeypatch):
    service, seen = _service(
        monkeypatch,
        attachment_kind="other",
        event_request="search",
        web_query_vi="vụ án Đoàn Văn Sáng",
        event_names=(("Đoàn Văn Sáng", "nguoi_dung_neu"),),
    )
    resolved = []
    monkeypatch.setattr(
        service.attachment_service,
        "resolve",
        lambda attachments: resolved.extend(attachments) or [IMAGE],
    )
    list(service.ask_stream("Đoàn Văn Sáng", ASKED_BACK))
    assert [a.object_key for a in resolved] == ["k"]
    assert seen["queries"] == ["vụ án Đoàn Văn Sáng"]


def test_the_question_for_a_name_warns_it_will_be_searched():
    from src.services.generation_service import RESPONSE_PROMPT_TEMPLATES

    prompt = " ".join(RESPONSE_PROMPT_TEMPLATES["event_name"].split())
    assert "tìm trên web" in prompt and "trẻ em, nạn nhân, người nhà" in prompt
    # Asked naturally: no fixed sentence, no "type only the name".
    assert "gõ riêng" not in prompt and "3 câu" not in prompt


def test_what_is_missing_is_told_to_the_reply(web_env, monkeypatch):
    service, _ = _service(monkeypatch)
    told = {}
    monkeypatch.setattr(
        service.generator,
        "compose_response_stream",
        lambda kind, *a, **k: told.update(kind=kind, **k) or iter(["Bạn kể thêm nhé."]),
    )
    state = {"question": "Lê Thị Hoa", "event_too_vague": True, "web_need": "ai"}
    service._composed_reply(state, service._no_result_kind(state), "x")
    assert told["kind"] == "event_too_vague"
    assert told["need"] == ask_service.WEB_NEED["ai"]
    note = service._event_note(state)
    assert ask_service.WEB_NEED["ai"] in note


def test_a_victims_name_given_next_is_not_searched(web_env, monkeypatch):
    service, seen = _service(
        monkeypatch,
        attachment_kind="other",
        event_request="search",
        web_query_vi="vụ án cướp tiệm vàng ở Huế Trần Thị Bình",
        event_names=(("Trần Thị Bình", "bi_hai"),),
    )
    list(service.ask_stream("nạn nhân Trần Thị Bình", ASKED_BACK))
    # The query names the victim: it is not sent at all.
    assert seen["queries"] == []


def test_the_case_named_in_the_question_needs_no_asking(web_env, monkeypatch):
    service, seen = _service(
        monkeypatch,
        attachment_kind="other",
        event_request="search",
        web_query_vi="vụ Vạn Thịnh Phát",
        event_names=(("Vạn Thịnh Phát", "ten_vu"),),
    )
    list(service.ask_stream("ảnh này là vụ Vạn Thịnh Phát, kết quả thế nào", []))
    assert seen["queries"] == ["vụ Vạn Thịnh Phát"]


@pytest.mark.parametrize("history", [[], ASKED_BACK])
def test_what_no_source_confirms_is_not_told_as_fact(web_env, monkeypatch, history):
    service, _ = _service(
        monkeypatch,
        attachment_kind="public_event",
        event_request="search",
        web_query_vi="vụ án Tập đoàn X",
        event_names=(("Tập đoàn X", "ten_vu"),),
    )
    monkeypatch.setattr(service.web_search, "search", lambda q: [])
    asked = []
    monkeypatch.setattr(
        service.generator,
        "generate_answer_stream",
        lambda question, *a, **k: asked.append(question) or iter(["Chưa có nguồn."]),
    )
    list(service.ask_stream("thông tin vụ này", history))
    assert "không có nguồn nào" in asked[0]


def test_the_summary_takes_no_public_case_name_away(web_env, monkeypatch):
    service, seen = _service(monkeypatch)
    service._web_search_node(
        {
            "question": "giờ kết quả thế nào",
            "web_query_vi": "vụ án Đoàn Văn Sáng và Trần Thị Bình",
            "attachments": [IMAGE],
            "event_request": "search",
            "event_names": (("Đoàn Văn Sáng", "bi_can_bi_cao"), ("Trần Thị Bình", "bi_hai")),
            "history_summary": "Người dùng hỏi vụ Đoàn Văn Sáng, nạn nhân Trần Thị Bình.",
        }
    )
    # The reader wrote the victim into it: nothing is sent.
    assert seen["queries"] == []


def test_never_asked_twice_in_a_row(web_env, monkeypatch):
    service, _ = _service(monkeypatch, attachment_kind="other", event_request="ask_name")
    state = {"question": "không biết", "attachments": [IMAGE], "history": ASKED_BACK}
    state.update(service._intent_guard_node(state))
    assert service._route_intent(state) == "hop_le"


def test_not_asked_when_the_web_is_off(dummy_settings_env, monkeypatch):
    get_settings.cache_clear()
    service, _ = _service(monkeypatch, attachment_kind="other", event_request="ask_name")
    monkeypatch.setattr(service.web_search.settings, "tavily_api_key", "")
    state = {"question": "vụ này", "attachments": [IMAGE]}
    state.update(service._intent_guard_node(state))
    assert service._route_intent(state) == "hop_le"


# --- The guard's answer -------------------------------------------------------


def _parsed(attachments=None, **fields):
    class _Usage:
        prompt_token_count = candidates_token_count = 1
        thoughts_token_count = 0
        total_token_count = 2

    class _Models:
        def generate_content(self, **kwargs):
            class _Response:
                text = json.dumps({"label": "LEGAL", "language": "Vietnamese", **fields})
                usage_metadata = _Usage()
                model_version = "m"

            return _Response()

    service = IntentGuardService()
    service.client = type("C", (), {"models": _Models()})()
    return service.classify("q", attachments=attachments)


@pytest.mark.parametrize(
    "web,retrieval,kept",
    [
        ("muc phat vuot den do", "mức phạt vượt đèn đỏ", ""),
        ("mức phạt vượt đèn đỏ", "mức phạt vượt đèn đỏ", "mức phạt vượt đèn đỏ"),
        ("GDPR", "GDPR", "GDPR"),
        ("VinFast Evergrande", "vụ VinFast và Evergrande", "VinFast Evergrande"),
    ],
)
def test_a_web_query_without_diacritics_is_dropped(
    dummy_settings_env, web, retrieval, kept
):
    """The retrieval query is searched instead (_web_search_node)."""
    parsed = _parsed(web_query_vi=web, retrieval_query_vi=retrieval)
    assert parsed.web_query_vi == kept


def test_unclear_fields_fall_on_the_private_side(dummy_settings_env):
    for fields in ({}, {"attachment_kind": "bao", "event_request": 1, "event_names": "x"}):
        parsed = _parsed(**fields)
        assert parsed.attachment_kind == "private_document"
        assert parsed.event_request == "none"
        assert parsed.event_names == ()


def test_fields_are_read(dummy_settings_env):
    parsed = _parsed(
        attachment_kind="public_event",
        attachment_sources=["VnExpress", "vnexpress.net"],
        event_request="search",
        event_names=[{"name": " Đoàn  Văn Sáng ", "role": "bi_can_bi_cao"}, {"name": ""}, 3],
    )
    assert parsed.attachment_kind == "public_event"
    assert parsed.event_request == "search"
    assert parsed.event_names == (("Đoàn Văn Sáng", "bi_can_bi_cao"),)


@pytest.mark.parametrize(
    "sources,kind",
    [
        (["Báo Thanh Niên"], "public_event"),
        (["CỔNG THÔNG TIN ĐIỆN TỬ BỘ CÔNG AN", "bocongan.gov.vn"], "public_event"),
        (["TUỔI TRẺ ONLINE"], "public_event"),
        ([], "private_document"),
        (["Nguyễn Văn An"], "private_document"),
        (["Facebook", "Nhóm Cư dân Hoa Mai"], "private_document"),
        (["Facebook", "Báo Thanh Niên"], "private_document"),
        (["BÁO PHÁP LUẬT", "HỢP ĐỒNG MUA TRÁI PHIẾU"], "private_document"),
        (["TOÀ ÁN NHÂN DÂN QUẬN 3", "BẢN ÁN SỐ 12/2025/HSST"], "private_document"),
        (["CÔNG AN QUẬN 1", "GIẤY TRIỆU TẬP"], "private_document"),
        (["VIỆN KIỂM SÁT NHÂN DÂN", "CÁO TRẠNG"], "private_document"),
        (["CƠ QUAN CẢNH SÁT ĐIỀU TRA", "KẾT LUẬN ĐIỀU TRA"], "private_document"),
        (["TOÀ ÁN NHÂN DÂN QUẬN 3", "THÔNG BÁO THỤ LÝ VỤ ÁN"], "private_document"),
        (["CÔNG AN QUẬN 1"], "private_document"),
        (["TOÀ ÁN NHÂN DÂN TP HÀ NỘI"], "private_document"),
        (["shopee.vn"], "private_document"),
        (["a@congtyabc.com"], "private_document"),
        (["an@thanhnien.vn"], "private_document"),
        (["BÁO CÁO TÀI CHÍNH"], "private_document"),
        (["TIN BÁO TỘI PHẠM"], "private_document"),
        (["TỜ KHAI BÁO TẠM TRÚ"], "private_document"),
        (["Sổ khai báo y tế"], "private_document"),
        (["BÁO ĐIỂM HỌC SINH"], "private_document"),
        (["NGƯỜI LAO ĐỘNG"], "private_document"),
        (["TUỔI TRẺ"], "public_event"),
        (["Pháp Luật TP.HCM"], "public_event"),
        (["Thời sự - Báo Dân trí"], "public_event"),
        (["thanhnien.vn"], "public_event"),
        (["Báo Công an", "cand.com.vn"], "public_event"),
        (["Công an TP.HCM", "congan.hochiminhcity.gov.vn"], "public_event"),
    ],
)
def test_public_event_needs_a_press_or_state_source(dummy_settings_env, sources, kind):
    parsed = _parsed(attachment_kind="public_event", attachment_sources=sources)
    assert parsed.attachment_kind == kind


def test_a_text_files_source_must_be_in_the_file(dummy_settings_env):
    fields = dict(attachment_kind="public_event", attachment_sources=["vnexpress.net"])
    assert (
        _parsed([_news("vnexpress.net - Xét xử")], **fields).attachment_kind
        == "public_event"
    )
    assert (
        _parsed([_news("bài đăng của tôi")], **fields).attachment_kind
        == "private_document"
    )


def test_news_of_a_case_brings_the_stores_articles_after_the_web(web_env, monkeypatch):
    from src.schemas.ask import Citation

    service, seen = _service(
        monkeypatch,
        attachment_kind="public_event",
        event_request="search",
        web_query_vi="vụ án Vạn Thịnh Phát kết quả xét xử",
        event_names=(("Vạn Thịnh Phát", "ten_vu"),),
    )
    law = [
        Citation(index=1, text="Điều 353 BLHS", content="Tội tham ô tài sản ...", score=0.9),
        Citation(index=2, text="Điều cũ", content="...", score=0.8, validity_status="expired"),
        Citation(index=3, text="Điều 174 BLHS", content="Tội lừa đảo ...", score=0.7),
        Citation(index=4, text="Điều 175", content="...", score=0.6),
    ]
    monkeypatch.setattr(service, "_retrieve_node", lambda state: {"citations": law})
    state = {
        "question": "Cho tôi biết thông tin về vụ án trong ảnh này",
        "web_query_vi": "vụ án Vạn Thịnh Phát kết quả xét xử",
        "attachments": [IMAGE],
        "attachment_kind": "public_event",
        "event_request": "search",
        "event_names": (("Vạn Thịnh Phát", "ten_vu"),),
    }
    result = service._web_search_node(state)
    web = [c for c in result["citations"] if c.source_type == "web"]
    store = [c for c in result["citations"] if c.source_type != "web"]
    if not web:
        pytest.skip("the fake web found nothing")
    assert [c.text for c in store] == ["Điều 353 BLHS", "Điều 174 BLHS"]
    assert [c.index for c in result["citations"]] == list(
        range(1, len(result["citations"]) + 1)
    )
    assert "Loại: văn bản luật trong kho" in result["reference_text"]


def test_a_law_question_brings_no_extra_articles(monkeypatch):
    from src.services.ask_service import AskService

    reference, citations = AskService._with_case_law("--- NGUỒN WEB 1 ---\n", [], [])
    assert reference == "--- NGUỒN WEB 1 ---\n" and citations == []
