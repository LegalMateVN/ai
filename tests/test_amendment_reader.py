"""What an item of an amending law changes. The lines are copied from the
OCR of Luật 12/2017/QH14 and Luật 86/2025/QH15, misreadings included."""

import pytest

from src.schemas.ingestion import ParsedDocument, ParsedPage
from src.services.amendment_reader import (
    ADD,
    PART,
    PHRASE,
    REPEAL,
    WHOLE,
    AmendedLaw,
    read_item,
    read_law,
)
from src.services.legal_chunker import LegalChunker


def _read(text: str):
    return [
        (a.scope, a.article, a.clauses) for a in read_item(text.split("\n")).amendments
    ]


@pytest.mark.parametrize(
    ("text", "article"),
    [
        (
            "22. Sửa đổi, bd sung Điều 134 như sau:\n"
            "“Điều 134. Tội cố ý gây thương tích hoặc gây tốn hai cho sức khỏe của\n"
            "1. Người nào cố ý gây thương tích",
            "Điều 134",
        ),
        ("4. Sửa aii, bỗ sung Điều 14 như sau:\n“Điều 14. Chuẩn bị phạm tội", "Điều 14"),
        ("8. Sửa đôi, bd sung Điều 61 như sau:\n“Điền 61. Không áp dụng thời hiệu", "Điều 61"),
        ("46. Sửa déi, bổ sung Điều 199 như sau: “Điều 199. Tội vi phạm", "Điều 199"),
        ("117. Sửa đổi, bd sung Điều 315 như sau: + “biều 315. Tội vi phạm", "Điều 315"),
        ("126. Stra déi, bd sung Điều 341 như sau:\n“Điều 341. Tội làm gia con dấu", "Điều 341"),
    ],
)
def test_whole_article(text, article):
    assert _read(text) == [(WHOLE, article, [])]


@pytest.mark.parametrize(
    ("text", "article", "clauses"),
    [
        # Reads like a whole article, then changes one point of it.
        (
            "1. Sửa đổi, bổ sung Điều 3 như sau:\n"
            "a) Sửa đổi, bd sung điểm d khoản 1 Điều 3 như sau:\n"
            "“đ) Nghiêm tri người phạm tội ding thủ đoạn xảo quyệt”;\n"
            "b) Sửa đổi, bd sung điểm d khoản 2 Điều 3 như sau:",
            "Điều 3",
            ["Điểm d Khoản 1", "Điểm d Khoản 2"],
        ),
        # Quotes the article's title, but only changes it and clause 1.
        (
            "48. Sửa đổi, bộ sung tên điều và khoản 1 Điều 206 như sau: “Điều 206. Tội vi\n"
            "phạm quy định về hoạt động ngân hàng\n1. Người nào",
            "Điều 206",
            ["Tên điều", "Khoản 1"],
        ),
        (
            "45. Sửa đổi, bd sung Điều 195 như sau:\n"
            "a) Sửa đổi, bổ sung tên điều, các khoản 1, 2 và 3 Điều 195 như sau:\n"
            "“Điều 195. Tội sản xuất, buôn bán hàng giả",
            "Điều 195",
            ["Tên điều", "Khoản 1", "Khoản 2", "Khoản 3"],
        ),
        # Other articles in the quoted text are not changed.
        (
            "30. Sửa đổi, bổ. sung các khoản 1, 2 và 3 Điều 157 như sau:\n"
            "“1, Người nào bắt, giữ người trái pháp luật, nếu không thuộc trường hợp quy\n"
            "định tại Điều 153 và Điều 377 của Bộ luật này",
            "Điều 157",
            ["Khoản 1", "Khoản 2", "Khoản 3"],
        ),
        ("7. Sửa đỗi, bd sung khoản | Điều 114 như sau:\n*1, Người nao", "Điều 114", ["Khoản 1"]),
        ("103. Sửa đổi, bỗ sung các khoản 1, 2, 3 và 4 Điền 301 như sau:\n“1.", "Điều 301",
         ["Khoản 1", "Khoản 2", "Khoản 3", "Khoản 4"]),
        ("12. Sửa đổi, bố sung điểm d khoản 1 Điều §4 như sau:\n“d) Tích cực", "Điều 84",
         ["Điểm d Khoản 1"]),
        ("120. Sửa đổi, bé sung khoản 1 1 Điều 321 như sau:\n“1, Người", "Điều 321", ["Khoản 1"]),
        ("_ 3. Sửa đổi, bổ sung khoản 6 Điều 62 như sau:\n“6, Người", "Điều 62", ["Khoản 6"]),
        (
            "60. Sửa đổi, bd sung Điền 2° 238 như sau:\n"
            "a) Sửa đổi, bd sung các khoản 1, 2 và 3 Điều 238 như sau:",
            "Điều 238",
            ["Khoản 1", "Khoản 2", "Khoản 3"],
        ),
        # A sub-instruction without the article is about the item's own.
        (
            "4. Sửa đối, bd sung khoản 1 và khoản 6 Điều 63 như sau:\n"
            "a) Sửa đổi, bỗ sung khoản 1 như sau:",
            "Điều 63",
            ["Khoản 1", "Khoản 6"],
        ),
        # Added to an article that stays.
        ("102. Bổ sung khoản 4 vào Điều 300 như sau:\n“4. Pháp nhân", "Điều 300", ["Khoản 4"]),
        ("101. Bé sung điểm d vào khoản 2 Điều 299 như sau:\n“d)", "Điều 299", ["Điểm d Khoản 2"]),
        ("e) Bé sung khoản 3a vào sau khoản 3 Điều 33 như sau:\n“3a.", "Điều 33", ["Khoản 3a"]),
        # The quoted heading isn't there: not sure it is the whole article.
        ("5. Sửa đổi, bổ sung Điều 88 như sau:\n“1. Nội dung mới", "Điều 88", []),
        # …or is another number.
        ("5. Sửa đổi, bổ sung Điều 88 như sau:\n“Điều 83. Tội", "Điều 88", []),
    ],
)
def test_part_of_an_article(text, article, clauses):
    [(scope, read_article, read_clauses)] = _read(text)
    assert (scope, read_article) == (PART, article)
    assert list(dict.fromkeys(read_clauses)) == clauses


def test_added_article_is_not_the_one_before_it():
    assert _read(
        "20. Bổ sung Điều 256a vào sau Điều 256 như sau:\n“Điều 256a. Tội sử dụng"
    ) == [(ADD, "Điều 256a", [])]


def test_repealed_article_next_to_repealed_clauses():
    assert _read(
        "g) Bãi bỏ điểm d khoản 1 Điều 80, điểm c khoản 1 Điều 192 và Điều 205."
    ) == [
        (PART, "Điều 80", ["Điểm d Khoản 1"]),
        (PART, "Điều 192", ["Điểm c Khoản 1"]),
        (REPEAL, "Điều 205", []),
    ]
    assert _read("141. Bãi bỏ Diéu 292.") == [(REPEAL, "Điều 292", [])]


def test_repeal_ordered_by_an_item_that_first_amends_is_read_as_part():
    # On purpose: "part" keeps the original article.
    [(scope, article, _)] = _read("5. Sửa đổi, bổ sung và bãi bỏ Điều 88 như sau:\n“1. Nội dung")
    assert (scope, article) == (PART, "Điều 88")


def test_removed_words_do_not_repeal_the_article():
    assert _read("đ) Bỏ cụm từ “của Nhà nước” tại tên điều Điều 220 và Điều 221;") == [
        (PHRASE, "Điều 220", ["Tên điều"]),
        (PHRASE, "Điều 221", []),
    ]


def test_phrase_change_reads_neither_the_quoted_words_nor_page_numbers():
    assert _read(
        "đ) Bé sung cum từ “Điều 219 và” vào trước cụm từ “Điều 220 của Bộ luật\n"
        "này” tại khoản 1 Điêu 177;"
    ) == [(PHRASE, "Điều 177", ["Khoản 1"])]
    assert _read(
        "s) Bổ sung tir “khác” vào sau cụm từ “hoặc gây thiệt hại” tại khoản 1 Điều\n"
        "356, khoản 1 Điều 357;\n124"
    ) == [(PHRASE, "Điều 356", ["Khoản 1"]), (PHRASE, "Điều 357", ["Khoản 1"])]


def test_text_that_orders_no_change_reads_nothing():
    assert _read("1. Người nào sửa đổi Điều 5 thì bị phạt") == []
    assert _read("2. Sửa đổi, bổ sung một số điều, khoản của Luật Đặc xá như sau:") == []


@pytest.mark.parametrize(
    ("text", "law"),
    [
        (
            "Điều 1. Sửa đỗi, bd sung, bãi bỏ một số điều của Bộ luật Hình sự SỐ 100/2015/QH13",
            AmendedLaw("100/2015/QH13", "Bộ luật Hình sự"),
        ),
        (
            "Điều 1. Sửa đổi, bd sung một số điều của Bộ luật Hình sự",
            AmendedLaw(None, "Bộ luật Hình sự"),
        ),
        # The law, not the ones that amended it before.
        (
            "1. Sửa đổi một số điều của Luật Thi hành án hình sự số 41/2019/QH14 đã được "
            "sửa đổi, bỗ sung một số điều bởi Luật số 59/2024/QH15 như sau:",
            AmendedLaw("41/2019/QH14", "Luật Thi hành án hình sự"),
        ),
        (
            "3. Sửa đối một số điều của Luật Phòng, chống mua bán người số 53/2024/QH15 như sau:",
            AmendedLaw("53/2024/QH15", "Luật Phòng, chống mua bán người"),
        ),
        (
            "1. Sửa đổi, bổ sung một số điều, khoản Luật Phòng thủ dân sự số 18/2023/QH15 đã được",
            AmendedLaw("18/2023/QH15", "Luật Phòng thủ dân sự"),
        ),
        ("Điều 2. Sửa doi một số điều của các luật có liên quan", AmendedLaw(None, None)),
        ("5. Sửa đổi khoản 1 Điều 6 của Luật này như sau:", AmendedLaw(None, None)),
        (
            "Điều 4. Sửa đổi một số điều của Luật Đầu tư, Luật Xây dựng số 50/2014/QH13",
            AmendedLaw(None, None),
        ),
    ],
)
def test_amended_law(text, law):
    assert read_law(text) == law


# --- in the chunks ----------------------------------------------------------


def _chunks(text: str):
    document = ParsedDocument(text=text, pages=[ParsedPage(page_number=1, text=text)])
    return LegalChunker().chunk(document, source_file="law.pdf", title="Luật")


LAW = (
    "Điều 1. Sửa đổi, bd sung một số điều của Bộ luật Hình sự\n"
    "17. Sửa đổi, bd sung khoản 1 Điều 240 như sau:\n"
    "“1. Người nào làm lây lan dịch bệnh thì bị phạt tiền.”.\n"
    "18. Sửa đôi, bd sung các điều 248, 249 và 250 như sau: “Điều 248. Tội sản xuất trái phép\n"
    "1. Người nào sản xuất trái phép chất ma túy theo quy định tại\n"
    "Điều 249 của Bộ luật này, thì bị phạt tù.\n"
    # the opening quote of the next two is lost
    "Điều 249. Tội tàng trữ trái phép chất ma túy\n"
    "1. Người nào tàng trữ trái phép chất ma túy thì bị phạt tù.\n"
    "22\n"
    "Điều 250. Tội vận chuyển trái phép chất ma túy\n"
    "1. Người nào vận chuyển trái phép chất ma túy thì bị phạt tù.”.\n"
    "19. Sửa đổi, bổ sung khoản 1 Điều 25 như sau:\n"
    "“1. Nội dung mới của khoản này.”.\n"
    "20. Sửa đổi, bổ sung khoản 4 Điều 353 như sau:\n"
    "“4. Phạm tội thì bị phạt tù 20 năm hoặc tù chung thân.”.\n"
    "Điều 2. Sửa doi, bố sung một số điều của các luật có liên quan\n"
    "1. Sửa đổi, bd sung một số điều, khoản của Luật Đặc xá số 30/2018/QH14\n"
    "như sau:\n"
    "a) Sửa đỗi, bé sung khoản 2 Điều 9 như sau:\n"
    "“2. Các nội dung công bố; a) Bỏ khoản tiền; b) Nội dung khác.”;\n"
    "b) Sửa đôi, bố sung Điều 27 và Điều 28 như sau:\n"
    "“Điều 27. Tiếp nhận hồ sơ\n"
    "1. Cơ quan tiếp nhận hồ sơ.\n"
    "Điều 28. Giải quyết hồ sơ\n"
    "1. Cơ quan giải quyết hồ sơ.”;\n"
    "c) Bãi bỏ Điều 52.\n"
    "Điều 3. Hiệu lực thi hành\n"
    "Luật này có hiệu lực thi hành từ ngày 01 tháng 7 năm 2025.\n"
)


def _units():
    units = {}
    for chunk in _chunks(LAW):
        units.setdefault(chunk.metadata.get("parent_id", "").split("::", 1)[-1], chunk)
    return units


def test_item_on_several_articles_is_one_unit_per_article():
    units = _units()

    unit = units["Điều 1::Khoản 18::Điều 250"]
    assert unit.metadata["amends_articles"] == ["Điều 250"]
    assert unit.metadata["amendments"] == [
        {"article": "Điều 250", "scope": WHOLE, "clauses": []}
    ]
    assert unit.metadata["clause"] == "Khoản 18"
    assert "vận chuyển trái phép" in unit.content
    assert "tàng trữ" not in unit.content
    # a reference to Điều 249 in the text of Điều 248 does not start it
    assert "thì bị phạt tù" in units["Điều 1::Khoản 18::Điều 248"].content
    assert "Điều 249 của Bộ luật" in units["Điều 1::Khoản 18::Điều 248"].content


def test_number_out_of_order_names_no_article():
    # "Điều 25" between Điều 250 and Điều 353: OCR lost a digit.
    metadata = _units()["Điều 1::Khoản 19"].metadata

    assert "amends_articles" not in metadata
    assert "amendments" not in metadata
    assert _units()["Điều 1::Khoản 20"].metadata["amends_articles"] == ["Điều 353"]


def test_points_of_an_item_are_units_with_the_law_they_change():
    units = _units()

    assert units["Điều 1::Khoản 17"].metadata["amends_law_name"] == "Bộ luật Hình sự"
    point = units["Điều 2::Khoản 1::Điểm a"]
    assert point.metadata["amends_articles"] == ["Điều 9"]
    assert point.metadata["amends_law_number"] == "30/2018/QH14"
    assert (point.metadata["clause"], point.metadata["point"]) == ("Khoản 1", "Điểm a")
    assert "Luật Đặc xá số 30/2018/QH14" in point.content
    assert units["Điều 2::Khoản 1::Điểm b::Điều 28"].metadata["amendments"] == [
        {"article": "Điều 28", "scope": WHOLE, "clauses": []}
    ]
    assert units["Điều 2::Khoản 1::Điểm c"].metadata["amendments"] == [
        {"article": "Điều 52", "scope": REPEAL, "clauses": []}
    ]


def test_no_text_is_lost_in_splitting():
    text = "\n".join(chunk.content for chunk in _chunks(LAW))

    for line in LAW.split("\n"):
        for part in line.split(" như sau: "):
            assert part in text, part


def test_an_ordinary_law_names_no_amended_article():
    chunks = _chunks(
        "Điều 1. Phạm vi điều chỉnh\n1. Luật này quy định về khoản 1 Điều 5.\n"
        "Điều 2. Đối tượng áp dụng\n1. Luật này áp dụng với mọi cá nhân.\n"
    )

    assert all("amends_articles" not in chunk.metadata for chunk in chunks)


def test_items_on_different_laws_are_not_ordered_against_each_other():
    units = {
        c.metadata["clause"]: c.metadata
        for c in _chunks(
            "Điều 93. Sửa đối, bổ sung, bãi bỏ một số điều, khoản, điểm của các luật\n"
            "3. Bãi bỏ khoản 1 Điều 79 của Luật Điện lực số 61/2024/QH15.\n"
            "4. Bãi bỏ khoản 1 Điều 56 của Luật Đường sắt số 95/2025/QH15.\n"
        )
    }

    assert units["Khoản 3"]["amends_articles"] == ["Điều 79"]
    assert units["Khoản 4"]["amends_articles"] == ["Điều 56"]
    assert units["Khoản 4"]["amends_law_number"] == "95/2025/QH15"


def test_clause_about_amending_a_contract_is_not_an_amending_item():
    chunks = _chunks(
        "Điều 84. Sửa đỗi hợp đồng xây dựng\n"
        "1. Sửa đổi hợp đồng xây dựng bao gồm điều chỉnh về khối lượng, tiến độ.\n"
        + "2. Các bên có thể thỏa thuận sửa đổi hợp đồng xây dựng. " + "x " * 900 + "\n"
        "3. Ngoài các quy định nêu tại khoản 1 và khoản 2 Điều này, còn tuân thủ.\n"
    )

    assert [c.metadata["clause"] for c in chunks] == ["Khoản 1", "Khoản 2", "Khoản 3"]
    assert all("amends_articles" not in c.metadata for c in chunks)
