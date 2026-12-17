"""Where a news photo was published (ImageSourceService) and when the photo
may leave for it at all (AskService._image_sources)."""

import httpx
import pytest

from src.schemas.ask import AskIntent
from src.services import image_source_service
from src.services.ask_service import AskService
from src.services.attachment_service import ResolvedAttachment
from src.services.image_source_service import ImageSource, ImageSourceService
from src.services.intent_guard_service import IntentClassification

PHOTO = ResolvedAttachment("anh.jpg", "image/jpeg", b"photo", None)
PAGES = [
    {"url": "https://www.facebook.com/x/posts/1", "pageTitle": "Bài đăng <b>Facebook</b>"},
    {"url": "https://bocongan.gov.vn/bai-viet/1", "pageTitle": "Khởi tố <b>Nguyễn Văn Bị Cáo</b>"},
    {"url": "https://www.ebay.com/itm/1", "pageTitle": "Gaming laptop"},
    {"url": "https://m.thanhnien.vn/vu-an.htm", "pageTitle": "Xét xử vụ án X"},
    {"url": "https://thanhnien.vn/vu-an-2.htm", "pageTitle": "xét xử vụ án x"},
    {"url": "https://thanhnien.vn.evil.com/a", "pageTitle": "Giả mạo"},
]


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(image_source_service, "_CACHE", {})
    monkeypatch.setattr(image_source_service, "_USAGE", {"month": "", "calls": 0})


def _service(monkeypatch, pages=PAGES, status=200):
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(status, json={"responses": [{"webDetection": {
            "pagesWithMatchingImages": pages,
            "webEntities": [{"description": "Tên đoán từ mặt", "score": 15}],
            "bestGuessLabels": [{"label": "tên đoán từ mặt"}],
        }}]})

    monkeypatch.setenv("IMAGE_SOURCE_ENABLED", "true")
    monkeypatch.setenv("VISION_API_KEY", "test-key")
    image_source_service.get_settings.cache_clear()
    service = ImageSourceService(httpx.Client(transport=httpx.MockTransport(handler)))
    return service, sent


def test_only_press_and_state_pages_are_kept(dummy_settings_env, monkeypatch):
    service, sent = _service(monkeypatch)
    sources = service.find(b"photo")
    assert [(s.site, s.title) for s in sources] == [
        ("bocongan.gov.vn", "Khởi tố Nguyễn Văn Bị Cáo"),
        ("m.thanhnien.vn", "Xét xử vụ án X"),
    ]
    assert sent[0].url.params["key"] == "test-key"


def test_visions_own_guesses_are_never_used(dummy_settings_env, monkeypatch):
    service, _ = _service(monkeypatch)
    text = " ".join(s.title for s in service.find(b"photo"))
    assert "đoán từ mặt" not in text.casefold()


def test_the_same_photo_is_looked_up_once(dummy_settings_env, monkeypatch):
    service, sent = _service(monkeypatch)
    service.find(b"photo")
    service.find(b"photo")
    assert len(sent) == 1


def test_the_monthly_cap_stops_lookups(dummy_settings_env, monkeypatch):
    monkeypatch.setenv("IMAGE_SOURCE_MONTHLY_CAP", "1")
    service, sent = _service(monkeypatch)
    service.find(b"one")
    assert service.find(b"two") == []
    assert len(sent) == 1


def test_a_failed_call_finds_nothing(dummy_settings_env, monkeypatch):
    service, _ = _service(monkeypatch, status=500)
    assert service.find(b"photo") == []


def test_off_by_default(dummy_settings_env):
    image_source_service.get_settings.cache_clear()
    assert ImageSourceService().find(b"photo") == []


# --- When the photo may leave ------------------------------------------------


def _classification(**fields):
    base = dict(
        intent=AskIntent.LEGAL,
        is_reformat_only=False,
        is_full_history_summary=False,
        is_greeting=False,
        language="Vietnamese",
        question_vi="vụ này là gì",
        retrieval_query_vi="vụ này là gì",
        attachment_kind="other",
        event_request="ask_name",
        event_names=(),
        recognized_person="",
    )
    base.update(fields)
    return IntentClassification(**base)


def _ask(monkeypatch):
    service = AskService()
    looked = []
    monkeypatch.setattr(service.image_sources, "find", lambda image: looked.append(image) or [
        ImageSource("Khởi tố X", "bocongan.gov.vn", "https://bocongan.gov.vn/1")
    ])
    monkeypatch.setattr(type(service.image_sources), "enabled", property(lambda self: True))
    monkeypatch.setattr(type(service.web_search), "enabled", property(lambda self: True))
    return service, looked


def test_a_news_photo_with_no_name_is_looked_up(dummy_settings_env, monkeypatch):
    service, looked = _ask(monkeypatch)
    sources = service._image_sources({"attachments": [PHOTO]}, _classification())
    assert looked == [b"photo"] and sources[0].site == "bocongan.gov.vn"


@pytest.mark.parametrize(
    "fields",
    [
        {"attachment_kind": "private_document"},
        {"attachment_kind": "none"},
        {"intent": AskIntent.OUT_OF_SCOPE},
        {"recognized_person": "Trương Mỹ Lan"},
        {"event_request": "none"},
        {"event_request": "search", "event_names": (("Vạn Thịnh Phát", "ten_vu"),)},
    ],
)
def test_the_photo_does_not_leave_otherwise(dummy_settings_env, monkeypatch, fields):
    service, looked = _ask(monkeypatch)
    assert service._image_sources({"attachments": [PHOTO]}, _classification(**fields)) == ()
    assert looked == []


def test_several_photos_are_not_looked_up(dummy_settings_env, monkeypatch):
    service, looked = _ask(monkeypatch)
    assert service._image_sources({"attachments": [PHOTO, PHOTO]}, _classification()) == ()
    assert looked == []


def test_the_answer_names_the_papers_not_the_face(dummy_settings_env):
    service = AskService()
    question = service._question_for_answer(
        {
            "question": "vụ này là gì",
            "image_sources": (ImageSource("Khởi tố X", "bocongan.gov.vn", "u"),),
        },
        True,
    )
    assert "bocongan.gov.vn: Khởi tố X" in question
    assert "không nói là nhận ra khuôn mặt" in question


# --- Which photo, when earlier messages' photos ride along -------------------

OLD = ResolvedAttachment("cu.jpg", "image/jpeg", b"old", None, earlier=True)
NEW = ResolvedAttachment("moi.jpg", "image/jpeg", b"new", None)


def test_the_photo_sent_with_the_question_is_looked_up(dummy_settings_env, monkeypatch):
    service, looked = _ask(monkeypatch)
    service._image_sources({"attachments": [OLD, OLD, NEW]}, _classification())
    assert looked == [b"new"]


def test_the_photo_the_guard_points_at_is_looked_up(dummy_settings_env, monkeypatch):
    service, looked = _ask(monkeypatch)
    third = ResolvedAttachment("3.jpg", "image/jpeg", b"third", None, earlier=True)
    service._image_sources(
        {"attachments": [OLD, OLD, third]}, _classification(image_ref=3)
    )
    assert looked == [b"third"]


def test_a_lone_earlier_photo_is_still_looked_up(dummy_settings_env, monkeypatch):
    service, looked = _ask(monkeypatch)
    service._image_sources({"attachments": [OLD]}, _classification())
    assert looked == [b"old"]


def test_several_earlier_photos_and_none_pointed_at(dummy_settings_env, monkeypatch):
    service, looked = _ask(monkeypatch)
    assert service._image_sources({"attachments": [OLD, OLD]}, _classification()) == ()
    assert looked == []


def test_attachments_of_earlier_messages_are_marked(dummy_settings_env, monkeypatch):
    from src.schemas.ask import AttachmentInput

    service = AskService()
    monkeypatch.setattr(
        service.attachment_service,
        "resolve",
        lambda items: [ResolvedAttachment(a.file_name, a.mime_type, b"x", None) for a in items],
    )

    def item(key):
        return AttachmentInput(objectKey=key, fileName=f"{key}.jpg", mimeType="image/jpeg")

    current = [item("b")]
    resolved = service._resolve_attachments([item("a"), item("b")], current)
    assert [(r.file_name, r.earlier) for r in resolved] == [("a.jpg", True), ("b.jpg", False)]


def test_photos_are_labelled_once_there_is_more_than_one():
    from src.services.attachment_service import build_multimodal_contents

    single = build_multimodal_contents("hỏi", [NEW])
    assert len(single) == 2 and not isinstance(single[1], str)
    labels = [
        part
        for part in build_multimodal_contents("hỏi", [OLD, NEW])
        if isinstance(part, str) and part.startswith("[ẢNH")
    ]
    assert labels == ["[ẢNH 1 — gửi ở tin nhắn trước]", "[ẢNH 2 — gửi kèm câu hỏi hiện tại]"]


@pytest.mark.parametrize(
    "raw, expected", [(2, 2), ("1", 1), (3, 0), (0, 0), (True, 0), (None, 0), ("x", 0)]
)
def test_the_guards_photo_number_must_exist(raw, expected):
    from src.services.intent_guard_service import _image_ref

    assert _image_ref(raw, [OLD, NEW]) == expected
