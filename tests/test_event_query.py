"""The web query about a case is built from what may leave
(src/services/event_query.py), not what is left once names are taken out:
a name nothing listed stays home. Uses dummy_settings_env (conftest.py), no
real key; names are made up."""

from pathlib import Path

import pytest

from src.core.config import get_settings
from src.services import web_search_service
from src.services.ask_service import EVENT_TOO_VAGUE_NOTE, AskService
from src.services.attachment_service import ResolvedAttachment
from src.services.event_query import build_case_query, may_name_someone, tells_incident
from src.services.private_details import public_names
from src.services.web_search_service import WebResult

IMAGE = ResolvedAttachment("anh.jpg", "image/jpeg", b"x", None)
WEB = [WebResult("Tin", "https://vnexpress.net/a", "Nội dung", 0.9, "vnexpress.net", False)]
PROMPTS = Path(__file__).resolve().parent.parent / "src" / "prompts" / "generation"


# --- What leaves -----------------------------------------------------------------


@pytest.mark.parametrize(
    "query, gone",
    [
        # The leaks of plan-2026-12-04-loc-ten-triet-de.md: names the guard
        # did not list, or listed with the wrong role.
        ("vụ án Rơ Châm Hyin bị đánh ở Gia Lai", ["Rơ", "Châm", "Hyin"]),
        ("vụ án Le Thi Hoa lừa đảo ở Hà Nội", ["Le", "Thi", "Hoa"]),
        ("Lê Thị Hoa mới mười lăm tuổi bị đánh ở Hà Nội năm 2024", ["Lê", "Thị", "Hoa"]),
        ("Lê Thị Hoa đứa nhỏ nhà bên bị đánh ở Hà Nội", ["Lê", "Thị", "Hoa", "nhỏ"]),
        ("vụ Trương Thị Mây mất tích ở Nghệ An", ["Trương", "Mây"]),
        ("vụ cướp ở Huế, nạn nhân Ksor H'Bia", ["Ksor", "Bia"]),
        ("vụ lừa đảo ở Đà Nẵng của John Smith", ["John", "Smith"]),
    ],
)
def test_a_name_nothing_allows_never_leaves(query, gone):
    for search in (True, False):
        result = build_case_query(query, [], search=search)
        assert result
        assert not any(word in result.split() for word in gone), result


def test_the_parts_kept_are_in_their_order():
    assert (
        build_case_query("vụ Trương Thị Mây mất tích ở Nghệ An năm 2023", search=True)
        == "vụ mất tích Nghệ An năm 2023"
    )
    assert (
        build_case_query(
            "vụ cháy chung cư mini Khương Hạ, Hà Nội kết quả xét xử", search=True
        )
        == "vụ cháy chung cư mini Hà Nội kết quả xét xử"
    )
    # A ward before its city, no comma: the city is no one's name.
    assert (
        build_case_query("Vụ cháy chung cư mini Khương Hạ Hà Nội", search=True)
        == "Vụ cháy chung cư mini Hà Nội"
    )


def test_an_allowed_name_stays_and_is_enough_alone():
    assert (
        build_case_query("vụ án Vạn Thịnh Phát kết quả xét xử", ["Vạn Thịnh Phát"], search=True)
        == "vụ án Vạn Thịnh Phát kết quả xét xử"
    )
    assert (
        build_case_query("vụ án Vạn Thịnh Phát Nguyễn Văn An", ["Vạn Thịnh Phát"], search=True)
        == "vụ án Vạn Thịnh Phát"
    )


@pytest.mark.parametrize(
    "query",
    [
        "vụ án sinh năm 2015",
        "thông tin về vụ án trong ảnh",
        "vụ án lừa đảo",
        "vụ án ở Hà Nội",
        "vụ Hà Nam lừa đảo",
        "kết quả xét xử bị cáo Nguyễn Văn An",
    ],
)
def test_too_little_to_find_a_case_by_is_not_searched(query):
    assert build_case_query(query, [], search=True) == ""


def test_an_offence_and_a_legal_term_do_for_a_question_about_the_law():
    query = "tội cố ý gây thương tích 15% bị phạt thế nào theo Bộ luật Hình sự"
    assert build_case_query(query, search=False) == query
    # A legal term alone too: what is built holds no name.
    assert build_case_query(
        "thời hiệu truy cứu trách nhiệm hình sự vụ án hình sự", search=False
    ) == "thời hiệu truy cứu trách nhiệm hình sự vụ án"
    # Words that say nothing by themselves are not enough.
    assert build_case_query("Lê Thị Hoa 15% thế nào", search=False) == ""
    # Not to look up a case with: it would bring some other case.
    assert build_case_query("vụ án lừa đảo bị phạt thế nào", search=True) == ""


@pytest.mark.parametrize(
    "query",
    [
        "chi ha giang bi danh o ha noi 2023",
        "nguyen thi ha giang lua dao 2023",
        "Nguyễn Thị Hà Giang lừa đảo năm 2023",
        "chị Hà Giang bị đánh năm 2023",
        "bé Hà Giang bị đánh năm 2023",
        "vụ Hà Giang lừa đảo năm 2023",
        "Hà Giang Nguyễn lừa đảo năm 2023",
        "Nguyễn Hòa Bình lừa đảo năm 2023",
        "Trần Thị Bình Dương lừa đảo năm 2023",
        "quận trưởng Lê Chân lừa đảo năm 2023",
    ],
)
def test_a_person_named_like_a_place_is_not_taken_for_it(query):
    result = build_case_query(query, [], search=False)
    assert "Giang" not in result and "giang" not in result
    assert "Bình" not in result and "Chân" not in result


def test_a_place_with_a_word_for_it_stays():
    assert build_case_query("vụ lừa đảo tại Hà Nam năm 2023", search=True) == (
        "vụ lừa đảo Hà Nam năm 2023"
    )
    assert build_case_query("vụ cháy ở quận Bình Thạnh năm 2022", search=True) == (
        "vụ cháy quận Bình Thạnh năm 2022"
    )
    assert build_case_query("vụ án lừa đảo ở quận 1", search=True) == (
        "vụ án lừa đảo quận 1"
    )


def test_a_birth_year_or_a_date_is_no_year():
    for query in (
        "vụ lừa đảo bé sinh năm 2015",
        "vụ lừa đảo SN 2012",
        "vụ lừa đảo năm sinh 2010",
        "vụ lừa đảo ngày 12/3/2024",
    ):
        assert build_case_query(query, search=True) == "", query


def test_either_tone_placement_matches():
    assert build_case_query("vận chuyển ma tuý ở Thanh Hoá năm 2024", search=True) == (
        "vận chuyển ma tuý Thanh Hoá năm 2024"
    )


@pytest.mark.parametrize(
    "text",
    [
        "vụ này xử lý thế nào",
        "tìm trên web vụ cháy ở Hà Nội",
        "con tôi bị đánh ở trường",
        "Trương Thị Mây mất tích 3 ngày",
        "mat tich bao lau thi tuyen bo chet",
        "vu an nay ra sao",
        "Tim tren web vu an Le Thi Hoa lua dao",
    ],
)
def test_words_of_an_incident(text):
    assert tells_incident(text)


@pytest.mark.parametrize(
    "text",
    [
        "bị ép nghỉ việc không lý do được bồi thường thế nào",
        "thủ tục giải quyết vụ án tranh chấp đất đai không có sổ đỏ",
        "vụ kiện đòi nợ không có giấy vay cần chứng cứ gì",
        "án phí vụ án dân sự là bao nhiêu",
        "thời hạn kháng cáo vụ án ly hôn chia tài sản chung",
        "an phi vu an dan su la bao nhieu",
        "nghĩa vụ quân sự là gì",
        "dịch vụ cầm đồ cần giấy phép gì",
        "lợi dụng chức vụ để vụ lợi",
        "hợp đồng thuê nhà có cần công chứng",
        "Vũ Thị Hoa hỏi về thừa kế",
    ],
)
def test_no_incident(text):
    assert not tells_incident(text)


@pytest.mark.parametrize(
    "text, names",
    [
        ("vụ án Rơ Châm Hyin bị đánh ở Gia Lai", ()),
        ("Tim tren web vu an Le Thi Hoa lua dao", ()),
        ("tim tren web vu an le thi hoa lua dao", ()),
        ("vụ chị Mây mất tích ở Nghệ An", ()),
        ("Vụ Vạn Thịnh Phát diễn biến thế nào?", ()),
        ("vụ con bé bị đánh", (("Mây", "duoi_18"),)),
    ],
)
def test_a_sign_of_a_name(text, names):
    assert may_name_someone([text], names)


@pytest.mark.parametrize(
    "text",
    [
        "Tìm trên web: bị đánh gây thương tích 15% thì phạt thế nào theo Bộ luật Hình sự",
        "vụ cháy ở Hà Nội năm 2023 xử lý thế nào",
        "Tòa án nhân dân TP Hà Nội xử vụ án giết người thế nào",
        "Luật Đất đai quy định vụ tranh chấp ranh giới thế nào",
        "tư vấn văn bản hợp đồng, giá thị trường",
        "BLHS quy định vụ án giết người thế nào",
        # Without its diacritics it reads "truong thi nguoi": no "Trương Thị".
        "Con tôi bị đánh ở trường thì người đánh bị xử lý thế nào?",
    ],
)
def test_no_sign_of_a_name(text):
    assert not may_name_someone([text], (("Vạn Thịnh Phát", "ten_vu"),))


def test_a_case_name_the_user_types_for_their_own_is_not_public():
    names = (("Lê Thị Hoa", "ten_vu"),)
    assert public_names("vụ án Lê Thị Hoa", names, "con gái tôi Lê Thị Hoa bị đánh") == []
    names = (("Le Thi Hoa", "ten_vu"),)
    assert public_names("vụ án Le Thi Hoa", names, "con gai toi Le Thi Hoa bi danh") == []
    # A company's name stays, and so does one read off the attachment.
    names = (("Vạn Thịnh Phát", "ten_vu"),)
    assert public_names("vụ Vạn Thịnh Phát", names, "tôi mua trái phiếu của Vạn Thịnh Phát") == [
        "Vạn Thịnh Phát"
    ]
    names = (("Lê Thị Hoa", "ten_vu"),)
    assert public_names("vụ án Lê Thị Hoa", names, "tôi muốn biết vụ trong ảnh") == ["Lê Thị Hoa"]


# --- In the web search -------------------------------------------------------------


@pytest.fixture
def service(dummy_settings_env, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    get_settings.cache_clear()
    web_search_service._CACHE.clear()
    service = AskService()
    service.seen = []
    monkeypatch.setattr(
        service.web_search, "search", lambda q: service.seen.append(q) or WEB
    )
    yield service
    web_search_service._CACHE.clear()


def test_no_attachment_a_name_the_guard_did_not_list_stays_home(service):
    service._web_search_node(
        {
            "question": "Tìm trên web vụ Trương Thị Mây mất tích ở Nghệ An",
            "web_query_vi": "vụ Trương Thị Mây mất tích ở Nghệ An",
            "wants_web_search": True,
        }
    )
    assert service.seen == ["vụ mất tích Nghệ An"]


def test_no_attachment_a_question_about_the_law_is_kept(service):
    service._web_search_node(
        {
            "question": "đánh người gây thương tích 15% bị phạt thế nào",
            "web_query_vi": "tội cố ý gây thương tích 15% bị phạt thế nào theo Bộ luật Hình sự",
            "wants_web_search": True,
        }
    )
    assert service.seen == [
        "tội cố ý gây thương tích 15% bị phạt thế nào theo Bộ luật Hình sự"
    ]


@pytest.mark.parametrize(
    "query",
    [
        # Questions about the law with words of an incident and no name: the
        # guard's query is searched as on develop (review of ai#68).
        "bị ép nghỉ việc không lý do được bồi thường thế nào",
        "công ty bị ép ký đơn xin nghỉ việc có đòi trợ cấp thôi việc được không",
        "thủ tục giải quyết vụ án tranh chấp đất đai không có sổ đỏ",
        "vụ kiện đòi nợ không có giấy vay cần chứng cứ gì",
        "án phí vụ án dân sự là bao nhiêu",
        "bị lừa chuyển khoản nhầm ngân hàng có phong tỏa được không",
        "bị lừa mua đất nền dự án chưa đủ pháp lý có đòi lại tiền cọc được không",
        "vợ chồng mất tích bao lâu thì được ly hôn",
        "thời hạn kháng cáo vụ án ly hôn chia tài sản chung",
        "mức phạt nồng độ cồn xe máy gây tai nạn",
    ],
)
def test_no_attachment_a_question_about_the_law_keeps_the_guards_query(service, query):
    service._web_search_node({"question": query, "web_query_vi": query})
    assert service.seen == [query]


def test_no_incident_no_change(service):
    query = "điều kiện có hiệu lực của hợp đồng thuê nhà giữa cá nhân"
    service._web_search_node(
        {"question": "hợp đồng thuê nhà có cần công chứng", "web_query_vi": query}
    )
    assert service.seen == [query]


def test_a_private_paper_asked_about_the_law_keeps_its_query(service):
    query = "điều kiện có hiệu lực của hợp đồng thuê nhà giữa cá nhân"
    service._web_search_node(
        {
            "question": "Hợp đồng này có hợp lệ không",
            "web_query_vi": query,
            "attachments": [IMAGE],
            "attachment_kind": "private_document",
            "event_request": "none",
        }
    )
    assert service.seen == [query]


def test_a_scene_picture_is_built_too(service):
    service._web_search_node(
        {
            "question": "phòng xử này xử vụ gì",
            "web_query_vi": "phiên tòa xét xử Rơ Châm Hyin lừa đảo ở Gia Lai năm 2023",
            "attachments": [IMAGE],
            "attachment_kind": "other",
            "event_request": "none",
        }
    )
    assert service.seen == ["phiên tòa xét xử lừa đảo Gia Lai năm 2023"]


def test_a_vague_case_is_not_searched_and_the_answer_asks_for_more(service, monkeypatch):
    state = {
        "question": "Cho tôi biết thông tin về vụ án trong ảnh này",
        "web_query_vi": "vụ án Rơ Châm Hyin kết quả xét xử",
        "attachments": [IMAGE],
        "attachment_kind": "public_event",
        "event_request": "search",
    }
    state.update(service._web_search_node(state))
    assert service.seen == []
    assert state["event_request"] == "unverified" and state["event_too_vague"]
    note = service._event_note(state)
    assert EVENT_TOO_VAGUE_NOTE in note and "KHÔNG tra cứu" in note
    assert "tên người" not in EVENT_TOO_VAGUE_NOTE


def test_the_fallback_query_is_built_too(service, monkeypatch):
    monkeypatch.setattr(service.web_search, "search", lambda q: service.seen.append(q) or [])
    service._web_search_node(
        {
            "question": "vụ này giờ ra sao",
            "web_query_vi": "vụ án Vạn Thịnh Phát kết quả xét xử",
            "retrieval_query_vi": "kết quả vụ án Vạn Thịnh Phát Rơ Châm Hyin bị cáo",
            "attachments": [IMAGE],
            "attachment_kind": "public_event",
            "event_request": "search",
            "event_names": (("Vạn Thịnh Phát", "ten_vu"),),
        }
    )
    assert service.seen == [
        "vụ án Vạn Thịnh Phát kết quả xét xử",
        "kết quả vụ án Vạn Thịnh Phát bị cáo",
    ]


def test_the_answer_tells_what_only_the_file_says_as_the_files():
    for name in ("system.md", "system_web.md"):
        assert '"ảnh ghi..."' in (PROMPTS / name).read_text(encoding="utf-8")
