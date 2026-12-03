"""Which text the answer gets for an article that was amended
(amendment_resolver.resolve_amendments), with a fake store."""

from datetime import date

import pytest

from src.schemas.ingestion import IngestDocumentRequest, UpdateDocumentMetadataRequest
from src.services.amendment_resolver import (
    asked_about,
    resolve_amendments,
    same_law,
)
from src.services.ask_service import AskService
from src.services.citation_formatter import CitationFormatter
from src.services.document_validity import validity_lines

TODAY = date(2026, 12, 3)
# Two files of one law, with the same number and the same title.
CODE_1, CODE_2, LAW_2017, LAW_2025, OTHER = 2, 3, 20, 21, 30


def _document(document_id: int) -> dict:
    return {
        CODE_1: {
            "document_title": "Bộ luật Hình sự 2015",
            "document_number": "100/2015/QH13",
            "effective_date": "2018-01-01",
            "validity_status": "partially_expired",
            "amended_by_ids": [LAW_2017, LAW_2025],
        },
        CODE_2: {
            "document_title": "Bộ luật Hình sự 2015",
            "document_number": "100/2015/QH13",
            "effective_date": "2018-01-01",
            "validity_status": "partially_expired",
            "amended_by_ids": [LAW_2017, LAW_2025],
        },
        LAW_2017: {
            "document_title": "Luật sửa đổi Bộ luật Hình sự 2017",
            "document_number": "12/2017/QH14",
            "effective_date": "2018-01-01",
            "amends_ids": [CODE_1, CODE_2],
            "amends_law_number": "100/2015/QH13",
            "amends_law_name": "Bộ luật Hình sự",
        },
        LAW_2025: {
            "document_title": "Luật sửa đổi Bộ luật Hình sự 2025",
            "document_number": "86/2025/QH15",
            "effective_date": "2025-07-01",
            "amends_ids": [CODE_1, CODE_2],
            "amends_law_name": "Bộ luật Hình sự",
        },
        OTHER: {"document_title": "Luật Đầu tư", "document_number": "143/2025/QH15"},
    }[document_id]


def _article(document_id: int, number: str, **extra) -> dict:
    return {
        "content": f"Điều {number} gốc",
        "metadata": {
            **_document(document_id),
            "document_id": document_id,
            "article": f"Điều {number}",
            "parent_id": f"{document_id}::Điều {number}",
            **extra,
        },
    }


def _item(document_id: int, clause: int, *changes, **extra) -> dict:
    amendments = [
        {"article": f"Điều {number}", "scope": scope, "clauses": list(clauses)}
        for scope, number, *clauses in changes
    ]
    return {
        "content": f"Khoản {clause}",
        "metadata": {
            **_document(document_id),
            "document_id": document_id,
            "article": "Điều 1",
            "clause": f"Khoản {clause}",
            "parent_id": f"{document_id}::Điều 1::Khoản {clause}",
            "amends_articles": [a["article"] for a in amendments],
            "amendments": amendments,
            **extra,
        },
    }


class FakeStore:
    def __init__(self, *sources):
        self.sources = list(sources)
        self.calls = []

    def find_amendments(self, document_ids, articles):
        self.calls.append(("amendments", document_ids, articles))
        return [
            s
            for s in self.sources
            if s["metadata"]["document_id"] in document_ids
            and set(s["metadata"].get("amends_articles") or []) & set(articles)
        ]

    def find_articles(self, document_ids, articles):
        self.calls.append(("articles", document_ids, articles))
        return [
            s
            for s in self.sources
            if s["metadata"]["document_id"] in document_ids
            and s["metadata"]["article"] in articles
        ]


def _resolve(hits, store, max_units=8, max_reverse_articles=3):
    resolved = resolve_amendments(
        [(h, 0.03) for h in hits], store, max_units, max_reverse_articles, TODAY
    )
    return [source for source, _ in resolved]


def _parents(sources):
    return [s["metadata"]["parent_id"] for s in sources]


WHOLE_134 = _item(LAW_2017, 22, ("whole", "134"))


def test_rewritten_article_replaces_the_original():
    found = _resolve([_article(CODE_1, "134"), _article(OTHER, "5")], FakeStore(WHOLE_134))

    assert _parents(found) == ["20::Điều 1::Khoản 22", "30::Điều 5"]
    # The date, so the answer can say an older act may be under the old law.
    assert validity_lines(found[0]["metadata"], TODAY)[-1] == (
        "Sửa đổi: Điều 134 của Bộ luật Hình sự 2015 (100/2015/QH13) đã được thay toàn bộ "
        "bằng nội dung dưới đây (có hiệu lực từ ngày 01/01/2018)"
    )


def test_note_is_shown_for_documents_without_validity_data():
    unit = _item(LAW_2017, 5, ("part", "12", "Khoản 2"))
    base = _article(CODE_1, "12")
    for source in (unit, base):
        for key in ("document_number", "effective_date", "validity_status"):
            source["metadata"].pop(key, None)
    unit["metadata"]["amends_law_number"] = None

    for source in _resolve([base], FakeStore(unit)):
        assert validity_lines(source["metadata"], TODAY)[0].startswith("Sửa đổi: ")


def test_rewriting_law_without_a_date_is_logged(capsys):
    _resolve(
        [_article(CODE_1, "134")],
        FakeStore(_item(LAW_2017, 22, ("whole", "134"), effective_date=None)),
    )

    assert "Điều 134 is rewritten by" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("question", "when"),
    [
        ("Dùng dao đâm người bị thương 15% vào tháng 3 năm 2017 thì xử theo luật nào?", (2017, 3, 1)),
        ("Ngày 15/6/2016 tôi đánh bạc", (2016, 6, 1)),
        ("hồi 2016 tôi bị đánh", (2016, 1, 1)),
        ("Năm 2024 vận chuyển ma túy thì có bị tử hình không?", (2024, 1, 1)),
        ("Theo Bộ luật Hình sự 2015, hành vi năm 2016 bị xử thế nào", (2016, 1, 1)),
        ("Khoản 2 Điều 134 Bộ luật Hình sự 2015 quy định thế nào?", None),
        ("Điều 134 Bộ luật Hình sự năm 2015, sửa đổi bổ sung năm 2017", None),
        ("Luật số 12/2017/QH14 sửa điều nào", None),
        ("BLHS 2015 còn tử hình tội tham ô không", None),
        ("trộm cắp tài sản 2.000.000 đồng", None),
        ("lương 2000 đô một tháng", (2000, 1, 1)),  # only keeps the original
        ("Em tôi sinh tháng 3 năm 2010, hôm qua lấy trộm xe máy", None),
        ("Tôi sinh năm 1990 đánh người vào năm 2016", (2016, 1, 1)),
        ("Con tôi sinh ngày 15/06/2009 đánh bạn", None),
        ("Đủ 16 tuổi đánh người 15%", None),
    ],
)
def test_the_time_a_question_names(question, when):
    assert asked_about(question, TODAY) == (date(*when) if when else TODAY)


def test_question_about_before_the_amendment_gets_both_texts():
    hits = [(_article(CODE_1, "134"), 0.03)]
    store = FakeStore(WHOLE_134)

    def parents(question):
        return _parents(
            s for s, _ in resolve_amendments(hits, store, 8, 3, TODAY, question)
        )

    both = ["2::Điều 134", "20::Điều 1::Khoản 22"]
    assert parents("đâm người vào tháng 3 năm 2017") == both
    assert parents("đâm người vào tháng 3 năm 2018") == both[1:]
    assert parents("đâm người thì bị xử thế nào") == both[1:]


def test_every_chunk_of_the_replaced_article_goes():
    hits = [_article(CODE_1, "134", clause="Khoản 2"), _article(CODE_1, "134", clause="Khoản 1")]

    assert _parents(_resolve(hits, FakeStore(WHOLE_134))) == ["20::Điều 1::Khoản 22"]


def test_changed_clause_comes_with_the_original():
    found = _resolve(
        [_article(CODE_2, "353")],
        FakeStore(_item(LAW_2025, 22, ("part", "353", "Khoản 4", "Khoản 5"))),
    )

    assert _parents(found) == ["3::Điều 353", "21::Điều 1::Khoản 22"]
    assert "86/2025/QH15) (có hiệu lực từ ngày 01/07/2025)" in found[0]["metadata"][
        "amendment_notes"
    ][0]
    assert found[1]["metadata"]["amendment_notes"] == [
        "Nội dung dưới đây sửa đổi, bổ sung Khoản 4, Khoản 5, Điều 353 của Bộ luật Hình sự 2015 "
        "(100/2015/QH13) (có hiệu lực từ ngày 01/07/2025)"
    ]


def test_amended_twice_the_later_rewrite_is_the_only_text():
    # Điều 250: clauses changed in 2017, the whole article in 2025.
    store = FakeStore(
        _item(LAW_2017, 67, ("part", "250", "Khoản 1")), _item(LAW_2025, 18, ("whole", "250"))
    )

    assert _parents(_resolve([_article(CODE_2, "250")], store)) == ["21::Điều 1::Khoản 18"]


def test_amended_twice_the_rewrite_then_a_clause_of_it():
    # Điều 317: rewritten in 2017, three clauses changed again in 2025.
    store = FakeStore(
        _item(LAW_2017, 119, ("whole", "317")), _item(LAW_2025, 21, ("part", "317", "Khoản 1"))
    )

    assert _parents(_resolve([_article(CODE_2, "317")], store)) == [
        "21::Điều 1::Khoản 21",
        "20::Điều 1::Khoản 119",
    ]


def test_older_amendment_found_by_the_search_gives_way():
    old = _item(LAW_2017, 67, ("part", "250", "Khoản 1"))
    store = FakeStore(old, _item(LAW_2025, 18, ("whole", "250")), _article(CODE_2, "250"))

    assert _parents(_resolve([old], store)) == ["21::Điều 1::Khoản 18"]


def test_repeal_keeps_the_original_with_a_note():
    found = _resolve(
        [_article(CODE_2, "292")], FakeStore(_item(LAW_2017, 141, ("repeal", "292")))
    )

    assert _parents(found) == ["3::Điều 292", "20::Điều 1::Khoản 141"]
    assert "đã bị bãi bỏ theo nội dung dưới đây (có hiệu lực từ ngày 01/01/2018)" in (
        found[1]["metadata"]["amendment_notes"][0]
    )


@pytest.mark.parametrize(
    "dates",
    [
        {"effective_date": "2027-03-01"},  # not yet in force
        {"effective_date": None},  # can't tell
        {"validity_status": "expired"},
    ],
)
def test_law_not_known_to_be_in_force_replaces_nothing(dates):
    store = FakeStore(_item(LAW_2025, 22, ("whole", "134"), **dates))

    assert "2::Điều 134" in _parents(_resolve([_article(CODE_1, "134")], store))


def test_law_not_in_force_does_not_hide_the_one_that_is():
    store = FakeStore(
        WHOLE_134, _item(LAW_2025, 18, ("whole", "134"), effective_date="2027-03-01")
    )

    assert _parents(_resolve([_article(CODE_1, "134")], store)) == ["20::Điều 1::Khoản 22"]


def test_item_on_another_law_is_not_about_this_one():
    # Điều 2 of the 2025 law changes Điều 9 of Luật Đặc xá.
    store = FakeStore(
        _item(
            LAW_2025,
            2,
            ("part", "9", "Khoản 2"),
            amends_law_number="30/2018/QH14",
            amends_law_name="Luật Đặc xá",
        )
    )

    hits = [_article(CODE_1, "9")]
    assert _resolve(hits, store) == hits


def test_item_whose_article_could_not_be_read_changes_nothing():
    unread = _item(LAW_2017, 19)
    del unread["metadata"]["amends_articles"], unread["metadata"]["amendments"]
    hits = [_article(CODE_1, "25"), unread]

    assert _resolve(hits, FakeStore(unread)) == hits


def test_article_never_amended_is_left_as_it_was():
    hits = [_article(CODE_1, "1"), _article(OTHER, "5")]

    assert _resolve(hits, FakeStore(WHOLE_134)) == hits


def test_no_linked_document_asks_nothing():
    store = FakeStore(WHOLE_134)
    hits = [_article(CODE_1, "134", amended_by_ids=None), _article(OTHER, "5")]

    assert _resolve(hits, store) == hits
    assert store.calls == []


def test_linked_but_not_to_this_document():
    store = FakeStore(WHOLE_134)
    hits = [_article(CODE_1, "134", amended_by_ids=[LAW_2025])]

    assert _resolve(hits, store) == hits


def test_the_original_is_fetched_for_a_changed_clause():
    item = _item(LAW_2025, 22, ("part", "353", "Khoản 4"))
    store = FakeStore(item, _article(CODE_2, "353"))

    assert _parents(_resolve([item], store)) == ["21::Điều 1::Khoản 22", "3::Điều 353"]


def test_the_original_is_not_fetched_for_a_rewritten_article():
    store = FakeStore(WHOLE_134, _article(CODE_1, "134"))

    assert _parents(_resolve([WHOLE_134], store)) == ["20::Điều 1::Khoản 22"]


def test_the_other_way_round_is_capped():
    items = [_item(LAW_2025, n, ("part", str(n), "Khoản 1")) for n in range(300, 306)]
    store = FakeStore(*items, *(_article(CODE_2, str(n)) for n in range(300, 306)))

    found = _resolve(items, store, max_reverse_articles=2)

    assert sum("::Điều 30" in p and "Khoản" not in p for p in _parents(found)) == 2
    many = _item(LAW_2017, 2, *(("phrase", str(n)) for n in range(300, 306)))
    assert _resolve([many], store, max_reverse_articles=2) == [many]


def test_too_many_amendments_never_drop_the_original_without_its_new_text():
    hits = [_article(CODE_1, "134"), _article(CODE_1, "9")]
    store = FakeStore(WHOLE_134, _item(LAW_2017, 2, ("whole", "9")))

    assert _parents(_resolve(hits, store, max_units=1)) == [
        "20::Điều 1::Khoản 22",
        "2::Điều 9",
    ]


def test_one_item_on_two_articles_found_is_one_block_with_both_notes():
    item = _item(LAW_2017, 1, ("phrase", "176", "Khoản 1"), ("phrase", "177", "Khoản 1"))
    found = _resolve([_article(CODE_1, "176"), _article(CODE_1, "177")], FakeStore(item))

    assert _parents(found) == ["2::Điều 176", "20::Điều 1::Khoản 1", "2::Điều 177"]
    assert len(found[1]["metadata"]["amendment_notes"]) == 2


@pytest.mark.parametrize(
    ("number", "name", "expected"),
    [
        ("100/2015/QHI3", None, True),  # OCR
        ("30/2018/QH14", "Bộ luật Hình sự", False),
        (None, "Bộ luật Hình sự", True),
        (None, "Luật Đặc xá", False),
        (None, "Bộ luật", False),
    ],
)
def test_same_law(number, name, expected):
    unit = {"amends_law_number": number, "amends_law_name": name, "amends_ids": [2, 3]}
    assert same_law(unit, _document(CODE_1)) is expected


def test_same_law_is_not_one_whose_name_goes_on():
    unit = {"amends_law_name": "Luật Nhà ở"}
    assert same_law(unit, {"document_title": "Luật Nhà ở 2023"})
    assert same_law(unit, {"document_title": "Luật Nhà ở (phần 2)"})
    assert not same_law(unit, {"document_title": "Luật Nhà ở xã hội"})


def test_item_that_names_no_law_is_used_when_its_document_amends_only_one():
    base = _document(CODE_1)
    label = "Bộ luật Hình sự 2015 (100/2015/QH13)"
    assert same_law({"amends_ids": [2]}, base)
    assert same_law({"amends_ids": [2, 3], "amends": [label, label]}, base)
    assert not same_law(
        {"amends_ids": [2, 9], "amends": [label, "Luật Đặc xá (30/2018/QH14)"]}, base
    )
    assert not same_law({"amends_ids": [2, 9], "amends": ["Luật A", "Luật B"]}, base)


# --- around it --------------------------------------------------------------


def test_a_failing_lookup_leaves_the_hits(dummy_settings_env, monkeypatch):
    service = AskService()

    def fail(*args, **kwargs):
        raise RuntimeError("Elasticsearch down")

    monkeypatch.setattr(service.es_store, "find_amendments", fail)
    hits = [(_article(CODE_1, "134"), 0.03)]
    assert service._with_amendments(hits) == hits


def test_block_and_citation_of_an_amending_item(dummy_settings_env, monkeypatch):
    service = AskService()
    chunks = [
        {
            "content": f"Điều 1. Sửa đổi\n22. Sửa đổi Điều 134 như sau: “Điều 134\n{n}. Khoản",
            "metadata": {**WHOLE_134["metadata"], "chunk_level": "point", "chunk_index": n},
        }
        for n in (1, 2)
    ]
    monkeypatch.setattr(
        service.es_store,
        "get_chunks_by_parent_ids",
        lambda parent_ids: {"20::Điều 1::Khoản 22": chunks},
    )
    monkeypatch.setattr(service.es_store, "find_amendments", lambda *_: [chunks[0]])

    hits = service._with_amendments([(_article(CODE_1, "134"), 0.03)])
    reference, [citation] = service._build_reference(
        service._expand_hits_to_full_articles(hits)
    )

    assert "Khoản 22 Điều 1 (sửa Điều 134)" in reference
    assert "Điều 134 của Bộ luật Hình sự 2015 (100/2015/QH13) đã được thay" in reference
    assert citation.clause == "Khoản 22"
    assert "1. Khoản\n2. Khoản" in citation.content


def test_citation_label_of_an_ordinary_article_is_unchanged():
    assert (
        CitationFormatter().format_label({"document_title": "Luật", "article": "Điều 5"})
        == "Luật - Điều 5"
    )


def test_link_ids_from_fe_be():
    request = IngestDocumentRequest.model_validate(
        {
            "documentId": 3,
            "objectKey": "k",
            "amends": [" Luật A "],
            "amendsIds": [2, 3],
            "amendedByIds": [],
        }
    )
    metadata = request.validity_metadata()
    assert metadata["amends"] == ["Luật A"]
    assert metadata["amends_ids"] == [2, 3]
    assert metadata["amended_by_ids"] is None


def test_link_ids_set_after_ingestion():
    # pushMetadata, when the link is made once both documents are there.
    update = UpdateDocumentMetadataRequest.model_validate({"amendedByIds": [20, 21]})
    assert update.validity_metadata(only_set=True) == {"amended_by_ids": [20, 21]}


def test_update_metadata_writes_the_ids_as_they_are(dummy_settings_env, monkeypatch):
    from src.services.ingestion_service import IngestionService

    service = IngestionService()
    written = []
    for store in (service.postgres_store, service.elasticsearch_store):
        monkeypatch.setattr(store, "init_store", lambda: None)
        monkeypatch.setattr(
            store,
            "update_document_metadata_by_document_id",
            lambda document_id, fields: written.append(fields) or 1,
        )

    service.update_document_metadata(2, {"amended_by_ids": [20, 21]})

    assert written == [{"amended_by_ids": [20, 21]}] * 2
