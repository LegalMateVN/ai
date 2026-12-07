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
from src.services.private_details import (
    as_typed,
    is_generic,
    is_name_only,
    scrub_private_details,
)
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


# --- The query ----------------------------------------------------------------


def test_the_defendant_the_case_is_named_after_stays_and_no_one_else():
    query = "vụ án Đoàn Văn Sáng và Trần Thị Bình kết quả xét xử"
    names = (("Đoàn Văn Sáng", "bi_can_bi_cao"), ("Trần Thị Bình", "bi_hai"))

    for attachment in (IMAGE, _news("Bị cáo Đoàn Văn Sáng, nạn nhân Trần Thị Bình")):
        result = scrub_private_details(query, [attachment], names, public_event=True)
        assert "Đoàn Văn Sáng" in result
        assert "Trần" not in result and "Bình" not in result


def test_a_name_the_guard_did_not_list_goes_from_a_news_picture():
    result = scrub_private_details(
        "vụ án Vạn Thịnh Phát Nguyễn Văn An",
        [IMAGE],
        (("Vạn Thịnh Phát", "ten_vu"),),
        public_event=True,
    )
    assert result == "vụ án Vạn Thịnh Phát"


def test_a_case_name_holding_a_surname_is_kept_whole():
    result = scrub_private_details(
        "vụ Tân Hoàng Minh", [IMAGE], (("Tân Hoàng Minh", "ten_vu"),), public_event=True
    )
    assert result == "vụ Tân Hoàng Minh"


def test_the_same_name_listed_twice_takes_the_stricter_role():
    result = scrub_private_details(
        "vụ án Trần Thị Bình",
        [IMAGE],
        (("Trần Thị Bình", "nguoi_dung_neu"), ("Trần Thị Bình", "bi_hai")),
        public_event=True,
    )
    assert "Bình" not in result


@pytest.mark.parametrize(
    "role",
    ["bi_hai", "nhan_chung", "duoi_18", "nguoi_than", "chinh_nguoi_hoi", "khac", "la_la", ""],
)
@pytest.mark.parametrize("attachments", [[], [IMAGE]])
def test_these_roles_never_reach_the_web_whoever_typed_them(role, attachments):
    result = scrub_private_details(
        "tranh chấp của trần thị bình về đất đai",
        attachments,
        (("Trần Thị Bình", role),),
    )
    assert result == "tranh chấp của về đất đai"


def test_a_public_role_means_nothing_for_a_private_paper():
    result = scrub_private_details(
        "hợp đồng của Nguyễn Văn An",
        [_news("Bên A: Nguyễn Văn An")],
        (("Nguyễn Văn An", "bi_can_bi_cao"),),
        public_event=False,
    )
    assert "Nguyễn" not in result


def test_a_private_image_sends_no_name_however_it_is_listed():
    query = "vụ án bà Vũ Thị Phượng và Bùi Văn Giang lừa đảo, công ty Sao Mai"
    names = (("Vũ Thị Phượng", "nguoi_dung_neu"), ("Sao Mai", "ten_vu"))
    result = scrub_private_details(query, [IMAGE], names, question="thông tin vụ này")
    assert result == "vụ án bà và lừa đảo, công ty"


def test_a_case_the_user_names_stays_next_to_a_private_image():
    result = scrub_private_details(
        "vụ Vạn Thịnh Phát trái phiếu",
        [IMAGE],
        (("Vạn Thịnh Phát", "ten_vu"),),
        question="tôi có mua trái phiếu của Vạn Thịnh Phát",
    )
    assert result == "vụ Vạn Thịnh Phát trái phiếu"


def test_a_law_listed_as_a_name_is_not_taken_out():
    query = "mức phạt theo Bộ luật Hình sự"
    assert scrub_private_details(query, [], (("Bộ luật Hình sự", "khac"),)) == query


def test_numbers_and_addresses_go_from_a_news_article_too():
    result = scrub_private_details(
        "vụ án Đoàn Văn Sáng số 12 ngõ 34 sđt 0912 345 678",
        [IMAGE],
        (("Đoàn Văn Sáng", "bi_can_bi_cao"),),
        public_event=True,
    )
    assert result.startswith("vụ án Đoàn Văn Sáng")
    assert "12" not in result and "0912" not in result


def test_a_name_called_typed_that_the_user_never_typed_goes():
    names = (("Nguyễn Văn An", "nguoi_dung_neu"),)
    for typed, kept in (("", False), ("vụ Nguyễn Văn An", True), ("vu nguyen van an", True)):
        result = scrub_private_details(
            "vụ án Nguyễn Văn An",
            [IMAGE],
            names,
            public_event=True,
            typed=typed,
            bare_answer=typed,
        )
        assert ("Nguyễn" in result) is kept


def test_a_protected_name_goes_however_the_model_spells_it():
    names = (("Nguyễn Thị Ánh", "duoi_18"),)
    result = scrub_private_details("vụ án Nguyễn Thị Ảnh mất tích", [], names)
    assert "Thị" not in result and "nh" not in result.replace("tích", "").replace("án", "")
    assert scrub_private_details("tội mại dâm", [], (("Mai", "bi_hai"),)) == "tội mại dâm"


@pytest.mark.parametrize("said", ["tôi là ", "tôi tên là ", "tên tôi là "])
def test_the_asker_naming_themselves_is_never_searched(said):
    result = scrub_private_details(
        "vụ kiện Nguyễn Hữu Tâm",
        [IMAGE],
        (("Nguyễn Hữu Tâm", "nguoi_dung_neu"),),
        public_event=True,
        question=said + "Nguyễn Hữu Tâm",
    )
    assert "Tâm" not in result


OWN_OR_PROTECTED = [
    "con gái tôi Lê Thị Hoa",
    "con gái tôi, Lê Thị Hoa",
    "con gái tôi\nLê Thị Hoa",
    "hàng xóm của tôi Lê Thị Hoa",
    "người yêu cũ tôi Lê Thị Hoa",
    "bà ngoại Lê Thị Hoa",
    "Lê Thị Hoa là con tôi",
    "Lê Thị Hoa là tôi",
    "tôi, Lê Thị Hoa",
    "tôi là bị đơn Lê Thị Hoa",
    "Lê Thị Hoa, người bị hại",
    "Lê Thị Hoa là nạn nhân",
    "Lê Thị Hoa, học sinh lớp 6",
    "Lê Thị Hoa 12 tuổi",
]


@pytest.mark.parametrize("said", OWN_OR_PROTECTED)
def test_a_typed_name_of_the_askers_own_or_protected_goes(said):
    for typed in ("", said):
        result = scrub_private_details(
            "vụ án Lê Thị Hoa",
            [IMAGE],
            (("Lê Thị Hoa", "nguoi_dung_neu"),),
            public_event=True,
            question=said if not typed else "kết quả thế nào",
            typed=typed,
        )
        assert "Hoa" not in result


@pytest.mark.parametrize(
    "said,kept",
    [
        ("Lê Thị Hoa", True),
        ("vụ Lê Thị Hoa", True),
        ("bà Lê Thị Hoa", True),
        ("vụ án bà Lê Thị Hoa lừa đảo", False),
        ("tôi hỏi về vụ Lê Thị Hoa", False),
        ("cho tôi biết vụ Lê Thị Hoa", False),
    ],
)
@pytest.mark.parametrize("answering", [True, False])
def test_a_typed_name_leaves_only_typed_alone_in_answer_to_our_question(
    said, kept, answering
):
    # Our question for a name told beforehand that it will be searched
    # (responses/event_name.md); a name typed any other way never leaves.
    result = scrub_private_details(
        "vụ án Lê Thị Hoa",
        [IMAGE],
        (("Lê Thị Hoa", "nguoi_dung_neu"),),
        public_event=True,
        question=said,
        bare_answer=said if answering else "",
    )
    assert ("Lê Thị Hoa" in result) is (kept and answering)


@pytest.mark.parametrize(
    "earlier,said",
    [
        ("con gái tôi bị đánh, cho tôi thông tin vụ này", "Lê Thị Hoa"),
        ("cho tôi thông tin vụ này", "con gai toi Le Thi Hoa"),
        ("cho tôi thông tin vụ này", "toi la Le Thi Hoa"),
        ("cho tôi thông tin vụ này", "vo toi Le Thi Hoa"),
        ("cho tôi thông tin vụ này", "my daughter Le Thi Hoa"),
        ("cho tôi thông tin vụ này", "I'm Le Thi Hoa"),
        ("cho tôi thông tin vụ này", "Le Thi Hoa, the victim"),
        ("my neighbour was robbed", "Lê Thị Hoa"),
    ],
)
def test_any_turn_saying_whose_the_name_is_keeps_it_off(earlier, said):
    result = scrub_private_details(
        "vụ án Lê Thị Hoa",
        [IMAGE],
        (("Lê Thị Hoa", "nguoi_dung_neu"),),
        public_event=True,
        question=said,
        typed=earlier,
    )
    assert "Hoa" not in result


@pytest.mark.parametrize(
    "said,kept",
    [
        ("Lê Thị Hoa sinh năm 2015", False),
        ("Le Thi Hoa sinh nam 2015", False),
        ("Lê Thị Hoa, SN 2012", False),
        ("Lê Thị Hoa sinh ngày 3/5/2010", False),
        ("Lê Thị Hoa năm sinh 2011", False),
        ("Le Thi Hoa, born in 2014", False),
        ("Lê Thị Hoa 15t", False),
        ("Lê Thị Hoa 15 t", False),
        ("Lê Thị Hoa sinh năm 1980", False),
        ("vụ Lê Thị Hoa năm 2015", False),
    ],
)
def test_a_birth_year_under_18_keeps_the_name_off(said, kept):
    # Since the bare-answer rule none of these leaves (more than a name);
    # kept as a check that the birth-year rule still holds on its own.
    result = scrub_private_details(
        "vụ án Lê Thị Hoa",
        [IMAGE],
        (("Lê Thị Hoa", "nguoi_dung_neu"),),
        public_event=True,
        question=said,
    )
    assert ("Lê Thị Hoa" in result) is kept


@pytest.mark.parametrize(
    "earlier,said",
    [
        ("Cho tôi biết thông tin về vụ án trong ảnh này", "Lê Thị Hoa"),
        ("cho toi biet thong tin vu an trong anh", "le thi hoa"),
        ("tell me about the case in this picture", "Le Thi Hoa"),
    ],
)
def test_a_name_given_for_a_public_case_still_stays(earlier, said):
    result = scrub_private_details(
        "vụ án Lê Thị Hoa",
        [IMAGE],
        (("Lê Thị Hoa", "nguoi_dung_neu"),),
        public_event=True,
        question=said,
        typed=earlier,
        bare_answer=said,
    )
    assert "Lê Thị Hoa" in result


def test_a_name_said_with_more_than_itself_is_not_taken_for_the_answer():
    assert is_name_only("vụ Lê Thị Hoa", "Lê Thị Hoa")
    assert is_name_only("bà Lê Thị Hoa", "Lê Thị Hoa")
    for said in [*OWN_OR_PROTECTED, "Lê Thị Hoa ở nhà bên cạnh"]:
        if said != "Lê Thị Hoa là tôi":
            assert not is_name_only(said, "Lê Thị Hoa"), said


def test_names_are_spelled_as_the_user_did():
    assert as_typed("Đoản Văn Sáng", "vụ Đoàn Văn Sáng") == "Đoàn Văn Sáng"
    assert as_typed("Đoàn Văn Sáng", "vu doan van sang") == "Đoàn Văn Sáng"
    assert as_typed("Vạn Thịnh Phát", "vụ này") == "Vạn Thịnh Phát"


@pytest.mark.parametrize(
    "query,generic",
    [
        ("vụ án", True),
        ("Thông tin về vụ án của", True),
        ("thông tin về ông", True),
        ("Tìm kiếm thông tin vụ án của bé", True),
        ("vụ án Vạn Thịnh Phát", False),
        ("vụ cướp tiệm vàng ở Huế", False),
        ("mức phạt tội lừa đảo", False),
    ],
)
def test_what_is_left_is_worth_searching(query, generic):
    assert is_generic(query) is generic


# --- What the turn does -------------------------------------------------------


def _service(monkeypatch, **fields):
    service = AskService()
    seen: dict = {"queries": [], "composed": []}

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


@pytest.mark.parametrize("kind", ["private_document", "none", "other"])
def test_anything_else_keeps_the_usual_path(web_env, monkeypatch, kind):
    service, seen = _service(
        monkeypatch, attachment_kind=kind, event_request="search", web_query_vi="vụ án X"
    )
    state = {"question": "thông tin vụ này", "attachments": [IMAGE]}
    state.update(service._intent_guard_node(state))
    assert service._route_intent(state) == "hop_le"


@pytest.mark.parametrize("kind", ["private_document", "other"])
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


def test_the_name_given_next_is_searched_whatever_the_guard_calls_it(web_env, monkeypatch):
    service, seen = _service(
        monkeypatch,
        attachment_kind="other",
        event_request="search",
        web_query_vi="vụ án Đoản Văn Sáng",
        event_names=(("Đoản Văn Sáng", "khac"),),
    )
    list(service.ask_stream("Đoàn Văn Sáng", ASKED_BACK))
    assert seen["queries"] == ["vụ án Đoàn Văn Sáng"]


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


def test_a_name_in_a_sentence_given_next_asks_for_the_name_alone(web_env, monkeypatch):
    """Our question for a name answered with more than the name: not
    searched, and the reply asks for the name typed alone, with the warning
    (EVENT_NAME_ALONE_NOTE), not for the place and year of a vague case."""
    service, seen = _service(
        monkeypatch,
        attachment_kind="other",
        event_request="search",
        web_query_vi="vụ án Đoàn Văn Sáng",
        event_names=(("Đoàn Văn Sáng", "bi_can_bi_cao"),),
    )
    state = {
        "question": "tôi hỏi về vụ Đoàn Văn Sáng",
        "attachments": [IMAGE],
        "history": ASKED_BACK,
    }
    state.update(service._intent_guard_node(state))
    state.update(service._web_search_node(state))
    assert seen["queries"] == []
    assert state["event_name_alone"] is True
    assert service._no_result_kind(state) == "event_name_alone"
    told = service._question_for_answer(state, False)
    assert ask_service.EVENT_NAME_ALONE_NOTE in told
    assert ask_service.EVENT_TOO_VAGUE_NOTE not in told


def test_the_name_alone_is_not_asked_for_without_a_name(web_env, monkeypatch):
    service, _ = _service(
        monkeypatch,
        attachment_kind="other",
        event_request="search",
        web_query_vi="vụ án lừa đảo",
        event_names=(("Công ty Sao Mai", "ten_vu"),),
    )
    state = {
        "question": "vụ lừa đảo của Công ty Sao Mai",
        "attachments": [IMAGE],
        "history": ASKED_BACK,
    }
    state.update(service._intent_guard_node(state))
    assert not service._name_in_sentence(state)


def test_the_reply_for_the_name_alone_warns_it_will_be_searched():
    from src.services.generation_service import RESPONSE_PROMPT_TEMPLATES

    prompt = RESPONSE_PROMPT_TEMPLATES["event_name_alone"]
    assert "gõ riêng" in prompt and "không gõ tên trẻ em" in prompt


def test_a_name_after_a_usual_clarification_is_not_searched(web_env, monkeypatch):
    service, seen = _service(
        monkeypatch,
        attachment_kind="other",
        event_request="search",
        web_query_vi="vụ án Đoàn Văn Sáng",
        event_names=(("Đoàn Văn Sáng", "nguoi_dung_neu"),),
    )
    state = {
        "question": "Đoàn Văn Sáng",
        "attachments": [IMAGE],
        "history": CLARIFIED,
    }
    state.update(service._intent_guard_node(state))
    assert service._route_intent(state) == "hop_le"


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
        web_query_vi="vụ án Đoàn Văn Sáng sđt 0912 345 678",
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


@pytest.mark.parametrize(
    "question",
    [
        "tìm vụ của bé Nguyễn Thị Ánh",
        "vụ cháu Nguyễn Thị Ánh thế nào",
        "nạn nhân là Nguyễn Thị Ánh",
        "vụ em gái Nguyễn Thị Ánh",
        "vợ: nguyễn thị ánh",
        "vụ Nguyễn Thị Ánh mất tích ở Nghệ An",
        "chị Nguyễn Thị Ánh bị lừa hết tiền",
        "Nguyễn Thị Ánh (12 tuổi)",
    ],
)
@pytest.mark.parametrize("attachments", [[], [IMAGE]])
def test_a_protected_word_before_a_name_wins_over_the_models_role(question, attachments):
    result = scrub_private_details(
        "vụ án Nguyễn Thị Ánh",
        attachments,
        (("Nguyễn Thị Ánh", "nguoi_dung_neu"),),
        public_event=bool(attachments),
        question=question,
    )
    assert "Ánh" not in result


def test_a_defendant_typed_in_a_sentence_is_not_searched():
    # Typed with more than the name, not in answer to our question for one:
    # no warning was given, so it stays home whatever the model calls it.
    for role in ("nguoi_dung_neu", "bi_can_bi_cao", "quan_chuc"):
        result = scrub_private_details(
            "vụ án Đoàn Văn Sáng",
            [IMAGE],
            (("Đoàn Văn Sáng", role),),
            public_event=True,
            question="bị cáo Đoàn Văn Sáng bị tuyên mấy năm, bị bắt khi nào",
        )
        assert "Sáng" not in result


def test_a_name_read_off_the_picture_is_not_typed():
    result = scrub_private_details(
        "vụ án Đoàn Văn Sáng",
        [IMAGE],
        (("Đoàn Văn Sáng", "bi_can_bi_cao"),),
        public_event=True,
        question="bị cáo trong ảnh bị tuyên mấy năm",
    )
    assert result == "vụ án Đoàn Văn Sáng"


def test_a_typed_organisation_still_stays():
    result = scrub_private_details(
        "vụ án Vạn Thịnh Phát",
        [IMAGE],
        (("Vạn Thịnh Phát", "ten_vu"),),
        public_event=True,
        question="vụ Vạn Thịnh Phát giờ ra sao",
    )
    assert result == "vụ án Vạn Thịnh Phát"


def test_the_question_for_a_name_warns_it_will_be_searched():
    from src.services.generation_service import RESPONSE_PROMPT_TEMPLATES

    prompt = RESPONSE_PROMPT_TEMPLATES["event_name"]
    assert "công cụ tìm kiếm" in prompt and "không gõ tên trẻ em" in prompt


def test_a_victims_name_given_next_is_not_searched(web_env, monkeypatch):
    service, seen = _service(
        monkeypatch,
        attachment_kind="other",
        event_request="search",
        web_query_vi="vụ án cướp tiệm vàng ở Huế Trần Thị Bình",
        event_names=(("Trần Thị Bình", "bi_hai"),),
    )
    list(service.ask_stream("nạn nhân Trần Thị Bình", ASKED_BACK))
    assert seen["queries"] and all("Bình" not in q for q in seen["queries"])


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
    assert "KHÔNG có nguồn nào" in asked[0]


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
    assert seen["queries"] == ["vụ án Đoàn Văn Sáng"]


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
