"""The web query a model writes from the whole conversation (WebQueryService)
and the one mechanical check the code does on it (WebQuery.sendable)."""

import json
from types import SimpleNamespace

import pytest

from src.schemas.token_usage import TokenUsage
from src.services.ask_service import AskService
from src.services.attachment_service import ResolvedAttachment
from src.services.web_query_service import WebQuery, WebQueryService

IMAGE = ResolvedAttachment("anh.jpg", "image/jpeg", b"x", None)


# --- What may leave -----------------------------------------------------------


def test_a_name_the_press_named_is_sent():
    reading = WebQuery(
        purpose="tra_tin",
        names=[("Trịnh Văn Quyết", "bao_chi_neu", True)],
        query="vụ Trịnh Văn Quyết FLC xét xử",
    )
    assert reading.sendable() == "vụ Trịnh Văn Quyết FLC xét xử"


def test_a_name_the_user_typed_for_a_case_in_the_news_is_sent():
    # A nickname or a case too new for the model to know: the user said it is
    # in the press, so the name they typed may be searched.
    reading = WebQuery(
        purpose="tra_tin",
        names=[("Mr Pip", "nguoi_dung_neu", True)],
        query="vụ án Mr Pip bị bắt",
    )
    assert reading.sendable() == "vụ án Mr Pip bị bắt"


def test_a_user_typed_name_the_model_is_unsure_of_is_held_back():
    reading = WebQuery(names=[("Mr Pip", "nguoi_dung_neu", False)], query="vụ án Mr Pip")
    assert reading.sendable() == ""


@pytest.mark.parametrize("who", ["nguoi_hoi", "nguoi_nha", "nan_nhan", "tre_em", "chua_ro"])
def test_a_name_not_cleared_holds_the_query_back(who):
    reading = WebQuery(names=[("Lê Thị Hoa", who, True)], query="vụ Lê Thị Hoa bị đánh")
    assert reading.sendable() == ""


def test_a_press_name_the_model_is_unsure_of_is_held_back():
    reading = WebQuery(names=[("Lê Thị Hoa", "bao_chi_neu", False)], query="vụ Lê Thị Hoa")
    assert reading.sendable() == ""


def test_spelling_does_not_hide_a_name():
    reading = WebQuery(names=[("Lê Thị Hoa", "nan_nhan", True)], query="vu  LE THI HOA ha noi")
    assert reading.sendable() == ""


def test_a_private_detail_holds_the_query_back():
    reading = WebQuery(private=["0912 345 678"], query="chủ số 0912 345 678 lừa đảo")
    assert reading.sendable() == ""


def test_the_askers_own_name_holds_the_query_back():
    reading = WebQuery(query="Nguyễn Văn An bị sa thải")
    assert reading.sendable("Nguyen Van An") == ""
    assert reading.sendable("") == "Nguyễn Văn An bị sa thải"


def test_only_whole_words_count():
    # "Lan" withheld does not stop a query about "Lạng Sơn", nor "An" one
    # about "bản án": a single word keeps its diacritics.
    reading = WebQuery(names=[("Lan", "nguoi_nha", True)], query="tai nạn ở Lạng Sơn")
    assert reading.sendable() == "tai nạn ở Lạng Sơn"
    reading = WebQuery(names=[("An", "nguoi_nha", True)], query="kháng cáo bản án")
    assert reading.sendable() == "kháng cáo bản án"
    reading = WebQuery(names=[("An", "nguoi_nha", True)], query="An bị đánh")
    assert reading.sendable() == ""


def test_a_topic_query_without_names_is_sent():
    reading = WebQuery(names=[("Lê Thị Hoa", "nan_nhan", True)], query="tội cố ý gây thương tích")
    assert reading.sendable() == "tội cố ý gây thương tích"


# --- The call -----------------------------------------------------------------


def test_the_schema_has_no_empty_enum_value():
    # Gemini answers 400 to an enum with "" in it.
    from src.services.web_query_service import WEB_QUERY_SCHEMA

    def enums(schema):
        yield from schema.enum or []
        for child in (schema.properties or {}).values():
            yield from enums(child)
        if schema.items:
            yield from enums(schema.items)

    assert all(enums(WEB_QUERY_SCHEMA))


def _client(text=None, error=None):
    def generate_content(**kwargs):
        if error:
            raise error
        usage = SimpleNamespace(
            prompt_token_count=3, candidates_token_count=2, thoughts_token_count=0,
            total_token_count=5, cached_content_token_count=0,
        )
        return SimpleNamespace(text=text, usage_metadata=usage)

    return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))


@pytest.mark.real_web_query
def test_the_reading_is_parsed(dummy_settings_env, monkeypatch):
    service = WebQueryService()
    monkeypatch.setattr(
        service,
        "client",
        _client(
            json.dumps(
                {
                    "purpose": "tra_tin",
                    "names": [
                        {"name": "Ngô Văn Quốc", "who": "bao_chi_neu", "sure": True},
                        {"name": "Trần Thị Bích Ngọc", "who": "tre_em", "sure": True},
                    ],
                    "private": [],
                    "query": "vụ cướp tiệm vàng Huế Ngô Văn Quốc",
                    "need": "nonsense",
                }
            )
        ),
    )
    reading, usage = service.write("vụ này sao rồi", "", [IMAGE], "")
    assert reading.purpose == "tra_tin"
    assert reading.names[1] == ("Trần Thị Bích Ngọc", "tre_em", True)
    assert reading.need == ""
    assert not reading.failed
    assert reading.sendable() == "vụ cướp tiệm vàng Huế Ngô Văn Quốc"


@pytest.mark.real_web_query
def test_a_failed_call_sends_nothing(dummy_settings_env, monkeypatch):
    service = WebQueryService()
    monkeypatch.setattr(service, "client", _client(error=TimeoutError("slow")))
    reading, _ = service.write("vụ này sao rồi", "", [IMAGE], "")
    assert reading.failed
    assert reading.sendable() == ""


# --- In the turn --------------------------------------------------------------


recognized_seen: list[str] = []


sources_seen: list = []


def _turn(monkeypatch, reading, **state):
    service = AskService()
    calls, queries = [], []
    recognized_seen.clear()
    sources_seen.clear()

    def write(question, history_text="", attachments=None, asker="", recognized="", image_sources=()):
        calls.append((question, history_text, asker))
        recognized_seen.append(recognized)
        sources_seen.append(tuple(image_sources))
        return reading, TokenUsage()

    monkeypatch.setattr(service.web_query, "write", write)
    monkeypatch.setattr(service.web_search, "search", lambda q: queries.append(q) or [])
    monkeypatch.setattr(service, "_case_law", lambda state: [])
    out = service._web_search_node({"question": "vụ này sao rồi", **state})
    return out, calls, queries


@pytest.mark.parametrize(
    "state",
    [
        {"attachments": [IMAGE]},
        {"event_names": (("Lê Thị Hoa", "nguoi_dung_neu"),)},
        {"history_summary": "Người dùng hỏi vụ con gái bị đánh."},
    ],
)
def test_the_reader_writes_the_query_when_something_private_may_be_there(
    dummy_settings_env, monkeypatch, state
):
    out, calls, queries = _turn(
        monkeypatch,
        WebQuery(query="tội cố ý gây thương tích"),
        web_query_vi="vụ Lê Thị Hoa",
        guard_history_text="user: con gái tôi bị đánh",
        asker_name="Nguyễn Văn An",
        **state,
    )
    assert calls == [("vụ này sao rồi", "user: con gái tôi bị đánh", "Nguyễn Văn An")]
    assert queries == ["tội cố ý gây thương tích"]
    assert out["query_purpose"] == "xu_ly"


def test_a_law_question_is_written_by_the_reader_too(dummy_settings_env, monkeypatch):
    # A name the guard did not list may still be in it.
    _, calls, queries = _turn(
        monkeypatch,
        WebQuery(names=[("Rơ Châm Hyin", "nan_nhan", True)], query="vụ Rơ Châm Hyin bị đánh"),
        web_query_vi="vụ Rơ Châm Hyin bị đánh",
    )
    assert len(calls) == 1
    assert queries == []


def test_with_nobody_named_the_guards_query_goes_first(dummy_settings_env, monkeypatch):
    _, _, queries = _turn(
        monkeypatch,
        WebQuery(query="thời hạn báo trước nghỉ việc"),
        web_query_vi="thời hạn báo trước khi nghỉ việc",
        retrieval_query="Nguyễn Văn An nghỉ việc",
        asker_name="Nguyễn Văn An",
    )
    assert queries == ["thời hạn báo trước khi nghỉ việc", "thời hạn báo trước nghỉ việc"]


def test_a_failed_reader_on_a_law_question_falls_back_to_the_guard(
    dummy_settings_env, monkeypatch
):
    _, _, queries = _turn(
        monkeypatch,
        WebQuery(failed=True),
        web_query_vi="Nguyễn Văn An bị sa thải",
        retrieval_query="sa thải trái luật",
        asker_name="Nguyễn Văn An",
    )
    assert queries == ["sa thải trái luật"]


def test_a_failed_reader_searches_nothing(dummy_settings_env, monkeypatch):
    out, _, queries = _turn(
        monkeypatch, WebQuery(failed=True), attachments=[IMAGE], web_query_vi="vụ X"
    )
    assert queries == []
    assert "event_too_vague" not in out


@pytest.mark.parametrize(
    "reading",
    [WebQuery(purpose="tra_tin"), WebQuery(need="ai"), WebQuery(need="chi_tiet")],
)
def test_nothing_sendable_for_news_or_a_need_asks_back(dummy_settings_env, monkeypatch, reading):
    out, _, queries = _turn(monkeypatch, reading, attachments=[IMAGE])
    assert queries == []
    assert out["event_too_vague"] is True


def test_a_case_with_nothing_sendable_is_unverified(dummy_settings_env, monkeypatch):
    out, _, queries = _turn(
        monkeypatch,
        WebQuery(purpose="tra_tin", names=[("Lê Thị Hoa", "nan_nhan", True)], query="vụ Lê Thị Hoa"),
        attachments=[IMAGE],
        event_request="search",
    )
    assert queries == []
    assert out["event_request"] == "unverified"
    assert out["event_too_vague"] is True


def test_a_recognised_public_figure_is_told_to_the_reader(dummy_settings_env, monkeypatch):
    _turn(
        monkeypatch,
        WebQuery(purpose="tra_tin", names=[("Trương Mỹ Lan", "bao_chi_neu", True)],
                 query="vụ án Trương Mỹ Lan Vạn Thịnh Phát"),
        attachments=[IMAGE],
        event_request="search",
        recognized_person="Trương Mỹ Lan",
    )
    assert recognized_seen == ["Trương Mỹ Lan"]


def test_a_recognised_public_figure_is_named_as_recognised_in_the_answer(dummy_settings_env):
    service = AskService()
    question = service._question_for_answer(
        {"question": "cho tôi thông tin về vụ này", "recognized_person": "Trương Mỹ Lan"},
        True,
    )
    assert "Người trong ảnh có vẻ là Trương Mỹ Lan" in question
    plain = service._question_for_answer({"question": "cho tôi thông tin về vụ này"}, True)
    assert plain == "cho tôi thông tin về vụ này"


# --- A second opinion on names the user typed -------------------------------


def test_a_user_typed_name_needs_the_guard_to_agree():
    reading = WebQuery(purpose="tra_tin", names=[("Mr Pip", "nguoi_dung_neu", True)], query="vụ án Mr Pip")
    assert reading.agreed_with((("mr pip", "nguoi_dung_neu"),)).sendable() == "vụ án Mr Pip"
    assert reading.agreed_with(()).sendable() == ""
    assert reading.agreed_with((("Mr Pip", "khac"),)).sendable() == ""


@pytest.mark.parametrize("role", ["duoi_18", "bi_hai", "nguoi_than", "nhan_chung", "chinh_nguoi_hoi"])
def test_a_name_the_guard_protects_is_never_sent(role):
    reading = WebQuery(
        purpose="tra_tin", names=[("Trần Gia Hân", "bao_chi_neu", True)], query="vụ bé Trần Gia Hân"
    )
    assert reading.agreed_with((("Trần Gia Hân", role),)).sendable() == ""
    # Even one the reader did not list.
    unlisted = WebQuery(purpose="tra_tin", query="vụ tran gia han bị bạo hành")
    assert unlisted.agreed_with((("Trần Gia Hân", role),)).sendable() == ""


def test_a_press_name_needs_no_agreement():
    reading = WebQuery(purpose="tra_tin", names=[("Trịnh Văn Quyết", "bao_chi_neu", True)], query="vụ Trịnh Văn Quyết")
    assert reading.agreed_with(()).sendable() == "vụ Trịnh Văn Quyết"


def test_a_disputed_name_is_one_the_guard_neither_agrees_with_nor_protects():
    reading = WebQuery(names=[("Mr Pip", "nguoi_dung_neu", True), ("Lê Thị Hoa", "nguoi_dung_neu", True)])
    assert reading.disputed((("Mr Pip", "khac"), ("Lê Thị Hoa", "duoi_18"))) == ["Mr Pip"]
    assert reading.disputed((("Mr Pip", "nguoi_dung_neu"), ("Lê Thị Hoa", "bi_hai"))) == []


def _tiebreak(monkeypatch, second):
    service = AskService()
    service.settings.web_query_tiebreak_model = "big"
    first = WebQuery(purpose="tra_tin", names=[("Mr Pip", "nguoi_dung_neu", True)], query="vụ án Mr Pip")
    models, queries = [], []

    def write(*args, model="", **kwargs):
        models.append(model)
        return (second if model else first), TokenUsage()

    monkeypatch.setattr(service.web_query, "write", write)
    monkeypatch.setattr(service.web_search, "search", lambda q: queries.append(q) or [])
    monkeypatch.setattr(service, "_case_law", lambda state: [])
    service._web_search_node({"question": "vụ Mr Pip rầm rộ", "event_names": (("Mr Pip", "khac"),)})
    return models, queries


def test_the_stronger_reading_settles_a_disputed_name(dummy_settings_env, monkeypatch):
    models, queries = _tiebreak(monkeypatch, WebQuery(names=[("Mr Pip", "nguoi_dung_neu", True)]))
    assert models == ["", "big"] and queries == ["vụ án Mr Pip"]


@pytest.mark.parametrize(
    "second", [WebQuery(names=[("Mr Pip", "chua_ro", False)]), WebQuery(failed=True)]
)
def test_without_the_stronger_reading_the_name_is_held(dummy_settings_env, monkeypatch, second):
    _, queries = _tiebreak(monkeypatch, second)
    assert queries == []
