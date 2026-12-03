"""Heading detection on real-world line shapes.

The lines below are copied from documents in the live corpus (OCR'd PDFs of
Bộ luật Hình sự 2015 and Luật sửa đổi, bổ sung Bộ luật Hình sự 2017), where
wrapped body lines used to be taken for headings: an amending law's whole
body was chunked under "Điều 110" / "Điều 354", and a list inside Điều 12
became a second "Điều 173".
"""

import pytest

from src.schemas.ingestion import ParsedDocument, ParsedPage
from src.services.legal_chunker import LegalChunker
from src.services.legal_structure_detector import (
    LegalHeadingType,
    LegalStructureDetector,
)

detector = LegalStructureDetector()


@pytest.mark.parametrize(
    ("line", "kind", "number"),
    [
        ("Điều 173. Tội trộm cắp tài sản", LegalHeadingType.ARTICLE, "173"),
        ("ĐIỀU 5: Giải thích từ ngữ", LegalHeadingType.ARTICLE, "5"),
        ("Điều 12.", LegalHeadingType.ARTICLE, "12"),
        ("Article 3. Scope", LegalHeadingType.ARTICLE, "3"),
        ("PHẦN THỨ NHẤT", LegalHeadingType.PART, "THỨ NHẤT"),
        ("Phần thứ hai", LegalHeadingType.PART, "thứ hai"),
        ("Chương I", LegalHeadingType.CHAPTER, "I"),
        ("CHƯƠNG XIV", LegalHeadingType.CHAPTER, "XIV"),
        ("Chương II. NHỮNG QUY ĐỊNH CHUNG", LegalHeadingType.CHAPTER, "II"),
        ("Mục 5", LegalHeadingType.SECTION, "5"),
        ("Mục 1. TỘI GIẾT NGƯỜI", LegalHeadingType.SECTION, "1"),
        ("1. Người nào cố ý gây thương tích", LegalHeadingType.CLAUSE, "1"),
        ("a) Dùng hung khí nguy hiểm", LegalHeadingType.POINT, "a"),
    ],
)
def test_real_headings_are_detected(line, kind, number):
    heading = detector.detect(line)
    assert heading is not None
    assert heading.type == kind
    assert heading.number == number


@pytest.mark.parametrize(
    "line",
    [
        # wrapped body lines that start with a heading word
        "Điều 110 của Bộ luật này, thì bị phạt tù từ 02 năm đến 07 năm.",
        "Điều 354 của Bộ luật này.”.",
        "Điều 173 (tội trộm cắp tài sản); Điều 178 (tội hủy hoại hoặc cố ý làm hư hỏng",
        "Điều 56 Bộ luật này",
        "phần hình phạt tù chưa chấp hành của bản án trước theo quy định tại Điều 56",
        "phần kết hợp trên thị trường liên quan 30% trở lên thuộc một trong các trường",
        "Chương XIII, Chương XXVI, khoản 3 và khoản 4 Điều 353, khoản 3 và khoản 4",
        "chương này",
        "Chương II được áp dụng theo quy định",
        "Chương XIII Bộ luật này",
        "Mục 2 Chương này quy định",
        "Phần I Điều 5",
        "mục 2 Chương này",
        # an amended article quoted by an amending law
        "“Điều 341. Tội làm giả con dấu, tài liệu của cơ quan, tổ chức",
    ],
)
def test_wrapped_body_lines_are_not_headings(line):
    heading = detector.detect(line)
    assert heading is None or heading.type in (
        LegalHeadingType.CLAUSE,
        LegalHeadingType.POINT,
    )


def _chunk(text: str):
    document = ParsedDocument(text=text, pages=[ParsedPage(page_number=1, text=text)])
    return LegalChunker().chunk(document, source_file="law.pdf", title="Luật")


def test_wrapped_article_reference_stays_in_its_article():
    chunks = _chunk(
        "Điều 12. Tuổi chịu trách nhiệm hình sự\n"
        "1. Người từ đủ 16 tuổi trở lên phải chịu trách nhiệm hình sự về mọi tội\n"
        "phạm, trừ những tội phạm mà Bộ luật này có quy định khác.\n"
        "2. Người từ đủ 14 tuổi đến dưới 16 tuổi phải chịu trách nhiệm hình sự về\n"
        "tội phạm rất nghiêm trọng, đặc biệt nghiêm trọng quy định tại một trong các\n"
        "Điều 173 (tội trộm cắp tài sản); Điều 178 (tội hủy hoại tài sản).\n"
        "Điều 13. Phạm tội do dùng rượu, bia hoặc chất kích thích mạnh khác\n"
        "Người phạm tội trong tình trạng mất khả năng nhận thức vẫn phải chịu.\n"
    )

    articles = {chunk.metadata["article"] for chunk in chunks}
    assert articles == {"Điều 12", "Điều 13"}
    assert "Điều 173 (tội trộm cắp" in "\n".join(c.content for c in chunks)


AMENDING_LAW = (
    "Điều 1. Sửa đổi, bổ sung một số điều của Bộ luật Hình sự số 100/2015/QH13\n"
    "125. Sửa đổi, bổ sung Điều 337 như sau:\n"
    "“Điều 337. Tội cố ý làm lộ bí mật nhà nước\n"
    "1. Người nào cố ý làm lộ bí mật nhà nước, nếu không thuộc trường hợp quy định tại\n"
    "Điều 110 của Bộ luật này, thì bị phạt tù từ 02 năm đến 07 năm.\n"
    "2. Phạm tội thuộc một trong các trường hợp sau đây, thì bị phạt tù từ 05\n"
    "năm đến 10 năm:\n"
    "a) Bí mật nhà nước thuộc độ tối mật;\n"
    "b) Lợi dụng chức vụ, quyền hạn.”.\n"
    "126. Sửa đổi, bổ sung Điều 341 như sau:\n"
    "“Điều 341. Tội làm giả con dấu, tài liệu của cơ quan, tổ chức\n"
    "1. Người nào làm giả con dấu, tài liệu hoặc giấy tờ khác của cơ quan, tổ\n"
    "chức, thì bị phạt tiền từ 30.000.000 đồng đến 100.000.000 đồng.\n"
    "2. Phạm tội thuộc một trong các trường hợp sau đây, thì bị phạt tù từ 02\n"
    "năm đến 05 năm:\n"
    "a) Có tổ chức;\n"
    "b) Phạm tội 02 lần trở lên.”.\n"
    "Điều 2. Hiệu lực thi hành\n"
    "Luật này có hiệu lực thi hành từ ngày 01 tháng 01 năm 2018.\n"
)


def test_amending_law_keeps_its_own_articles():
    chunks = _chunk(AMENDING_LAW)

    assert {chunk.metadata["article"] for chunk in chunks} == {"Điều 1", "Điều 2"}


def test_amending_law_item_is_one_clause_with_its_quoted_text():
    # Long enough for Điều 1 to be split into clauses.
    chunks = _chunk(AMENDING_LAW.replace("tổ\nchức,", "tổ\nchức," + " x" * 1000, 1))

    by_clause = {
        chunk.metadata["clause"]: chunk.content
        for chunk in chunks
        if chunk.metadata["article"] == "Điều 1"
    }
    assert set(by_clause) == {"Khoản 125", "Khoản 126"}
    assert "Điều 341. Tội làm giả con dấu" in by_clause["Khoản 126"]
    assert "b) Phạm tội 02 lần trở lên" in by_clause["Khoản 126"]


def test_mid_line_quote_covers_the_following_lines():
    chunks = _chunk(
        "Điều 1. Sửa đổi Bộ luật\n"
        "5. Sửa đổi Điều 9 như sau: “Điều 9. Tội phạm\n"
        "1. Tội phạm được phân thành 04 loại.”.\n"
        "Điều 2. Hiệu lực\n"
        "Luật này có hiệu lực từ ngày ký ban hành trở đi.\n"
    )

    assert {chunk.metadata["article"] for chunk in chunks} == {"Điều 1", "Điều 2"}


def test_unclosed_quote_ends_at_the_next_amending_item():
    chunks = _chunk(
        "Điều 1. Sửa đổi Bộ luật\n"
        "5. Sửa đổi, bổ sung Điều 9 như sau:\n"
        "“Điều 9. Tội phạm được phân thành 04 loại\n"
        "6. Sửa đổi, bổ sung Điều 10 như sau:\n"
        "“Điều 10. Cố ý phạm tội”.\n"
        "Điều 2. Hiệu lực\n"
        "Luật này có hiệu lực từ ngày ký ban hành trở đi.\n"
    )

    assert {chunk.metadata["article"] for chunk in chunks} == {"Điều 1", "Điều 2"}


# --- OCR'd scans (lines copied from tesseract's output) ---------------------


def _articles(chunks):
    return list(dict.fromkeys(chunk.metadata.get("article") for chunk in chunks))


def _all_text(chunks):
    return "\n".join(chunk.content for chunk in chunks)


def test_misread_article_headings_are_found_by_their_place_in_the_sequence():
    chunks = _chunk(
        "Điều 148. Tội lây truyền HIV cho người khác\n"
        "1. Người nào biết mình bị nhiễm HIV mà cố ý lây truyền.\n"
        "Điều 149, Tội cổ ý truyền HIV cho người khác\n"
        "1. Người nào cố ý truyền HIV cho người khác.\n"
        "Điền 150. Tội mua bán người\n"
        "1. Người nào dùng vũ lực để mua bán người.\n"
        "Điều'151: Tội mua bán người dưới 16 tuổi\n"
        "1. Người nào mua bán người dưới 16 tuổi.\n"
        "Diều 152. Tội đánh tráo người dưới 01 tuổi\n"
        "1. Người nào đánh tráo người dưới 01 tuổi.\n"
    )

    assert _articles(chunks) == [f"Điều {n}" for n in range(148, 153)]


def test_repeated_article_number_is_the_one_before():
    chunks = _chunk(
        "Điều 422. Tội chống loài người\n1. Người nào trong thời bình.\n"
        "Điều 424. Tội phạm chiến tranh\n1. Người nào trong chiến tranh.\n"
        "Điều 424. Tội tuyển mộ lính đánh thuê\n1. Người nào tuyển mộ.\n"
        "Điều 425. Tội làm lính đánh thuê\n1. Người nào làm lính.\n"
    )

    assert _articles(chunks) == ["Điều 422", "Điều 423", "Điều 424", "Điều 425"]


def test_wrapped_reference_written_like_a_heading_is_body_text():
    chunks = _chunk(
        "Điều 12. Tuổi chịu trách nhiệm hình sự\n"
        "1. Người từ đủ 14 tuổi chịu trách nhiệm về tội quy định tại\n"
        "Điều 173. Người dưới 14 tuổi không phải chịu trách nhiệm.\n"
        "Điều 13. Phạm tội do dùng rượu, bia\n"
        "Người phạm tội vẫn phải chịu trách nhiệm hình sự.\n"
    )

    assert _articles(chunks) == ["Điều 12", "Điều 13"]


def test_stray_quote_does_not_swallow_the_articles_after_it():
    articles = "".join(
        f"Điều {n}. Tội thứ {n}\n1. Người nào phạm tội này thì bị phạt tù.\n"
        for n in range(415, 427)
    )
    chunks = _chunk(
        "Điều 414. Tội làm mất vũ khí quân dụng\n"
        "2. Phạm tội gây hậu quả rất nghiêm trọng.\n"
        "302 “\n" + articles
    )

    assert _articles(chunks) == [f"Điều {n}" for n in range(414, 427)]


def test_text_that_looks_like_a_chapter_heading_does_not_cut_the_article():
    body = "".join(f"{n}. Nội dung khoản {n} của điều này.\n" for n in range(2, 14))
    chunks = _chunk(
        "Chương I\nNHỮNG QUY ĐỊNH CHUNG\n"
        "Điều 1. Phạm vi\n1. Áp dụng cho các tội quy định tại\nChương XIII\n" + body
    )

    assert _articles(chunks) == ["Điều 1"]
    assert chunks[0].metadata["chapter"] == "Chương I"
    assert "khoản 13" in _all_text(chunks)


OCR_AMENDING_LAW = (
    "Luật số: 12/2017/QH14\n"
    "Điều 1. Sửa đỗi, bd sung, bãi bỏ một số điều của Bộ luật Hình sự SỐ\n"
    "100/2015/QH13\n"
    "1. Sửa đổi, bổ sung Điều 3 như sau:\n"
    "a) Sửa đổi, bd sung điểm d khoản 1 Điều 3 như sau:\n"
    "“đ) Nghiêm trị người phạm tội dùng thủ đoạn xảo quyệt.”;\n"
    "_ 2. Stra déi, bd sung Điều 134 như saut.\n"
    "“Điều 134. Tội cố ý gây thương tích\n"
    "1. Người nào cố ý gây thương tích, thì bị phạt cải tạo không giam giữ đến\n"
    "03 năm hoặc phạt tù từ 06 tháng đến 03 năm" + " x" * 700 + ":\n"
    "a) Dùng vũ khí, vật liệu nổ, hung khí nguy hiểm\n"
    "2. Phạm tội thuộc một trong các trường hợp sau đây, thì bị phạt tù từ 02\n"
    "năm đến 06 năm:\n"
    "a) Gây thương tích mà tỷ lệ tổn thương cơ thể từ 11% đến 30%.\n"
    # the next quoted article lost its opening quote
    "3. Sửa aii, bỗ sung Điều 135 như sau:\n"
    "Điều 135. Tội cố ý gây thương tích trong trạng thái bị kích động\n"
    "1. Người nào gây thương tích do bị kích động, theo quy định tại\n"
    "Điều 110 của Bộ luật này, thì bị phạt tiền.”.\n"
    "4. Bé sung Điều 217a như sau:\n"
    "“Điều 217a. Tội vi phạm quy định về kinh doanh đa cấp\n"
    "1. Người nào tổ chức kinh doanh đa cấp.”\n"
    "Điều 2. Hiệu lực thi hành\n"
    "Luật này có hiệu lực thi hành từ ngày 01 tháng 01 năm 2018.\n"
)


def test_ocr_amending_law_is_chunked_item_by_item():
    chunks = _chunk(OCR_AMENDING_LAW)

    assert _articles(chunks) == ["Điều 1", "Điều 2"]
    items = {
        clause: [c for c in chunks if c.metadata["clause"] == clause]
        for clause in dict.fromkeys(
            c.metadata["clause"] for c in chunks if c.metadata["article"] == "Điều 1"
        )
    }
    assert list(items) == ["Khoản 1", "Khoản 2", "Khoản 3", "Khoản 4"]
    # The sentence range of one quoted clause stays with the article it is in.
    penalty = next(c for c in items["Khoản 2"] if "02\nnăm đến 06 năm" in c.content)
    assert "“Điều 134. Tội cố ý gây thương tích" in penalty.content
    assert "Điều 110 của Bộ luật này" in _all_text(items["Khoản 3"])


def test_each_amending_item_is_its_own_unit():
    # The answer reads back every chunk sharing a parent_id
    # (AskService._expand_hits_to_full_articles): one per item, not the law.
    chunks = [c for c in _chunk(OCR_AMENDING_LAW) if c.metadata["article"] == "Điều 1"]

    by_parent = {}
    for chunk in chunks:
        by_parent.setdefault(chunk.metadata["parent_id"], set()).add(
            chunk.metadata["clause"]
        )
    assert len(by_parent) == 4
    assert all(len(clauses) == 1 for clauses in by_parent.values())


def test_amending_law_without_its_first_page_keeps_its_text():
    lost = "".join(
        f"{n}. Sửa đổi, bổ sung khoản 1 Điều {n} như sau:\n"
        f"“1. Nội dung mới của điều {n}, " + "từ " * 60 + "”\n"
        for n in range(5, 25)
    )
    chunks = _chunk(
        lost + "Điều 2. Hiệu lực thi hành\nLuật này có hiệu lực từ ngày ký.\n"
    )

    text = _all_text(chunks)
    assert all(f"Nội dung mới của điều {n}," in text for n in range(5, 25))
    assert "Điều 2" in _articles(chunks)


def test_title_page_before_the_first_article_is_not_a_chunk():
    chunks = _chunk("QUỐC HỘI\nLuật số: 1/2026\nĐiều 1. Phạm vi\nLuật này quy định.\n")

    assert _articles(chunks) == ["Điều 1"]


def test_amending_heading_in_an_ordinary_law_keeps_its_clauses():
    body = "".join(f"{n}. Nội dung khoản {n} " + "x " * 400 + "\n" for n in (1, 2, 3))
    chunks = _chunk(
        "Điều 20. Sửa đổi, bổ sung quyết định theo pháp luật\n" + body
    )

    assert [c.metadata["clause"] for c in chunks] == ["Khoản 1", "Khoản 2", "Khoản 3"]


def test_no_chunk_is_longer_than_the_embedding_model_reads():
    lines = "".join(f"Dòng nội dung số {n} của khoản này\n" for n in range(400))
    chunks = _chunk("Điều 1. Phạm vi\n1. Khoản dài\n" + lines)

    assert max(len(c.content) for c in chunks) <= 3500
    assert all(c.content.startswith("Điều 1. Phạm vi") for c in chunks)
    assert "Dòng nội dung số 399 " in _all_text(chunks)


def _law_16(heading_41: str) -> str:
    return (
        "Điều 40. Hội nghị, hội thảo của tổ chức tôn giáo\n"
        "1. Tổ chức tôn giáo có trách nhiệm thông báo theo khoản 2 Điều 41 của Luật này.\n"
        "2. Tổ chức tôn giáo tổ chức hội thảo gửi văn bản đề nghị.\n"
        f"{heading_41}\n"
        "chức được cấp chứng nhận đăng ký hoạt động tôn giáo\n"
        "1. Tổ chức tôn giáo gửi hồ sơ đề nghị đến cơ quan có thẩm quyền.\n"
        "2. Thẩm quyền chấp thuận được quy định như sau.\n"
        "Điều 42. Cuộc lễ, giảng đạo ngoài cơ sở tôn giáo\n"
        "1. Tổ chức tôn giáo thông báo trước khi tổ chức cuộc lễ.\n"
    )


def test_article_number_read_as_letters_is_the_one_missing():
    chunks = _chunk(_law_16("Điều al. Đại hội của té chức tôn giáo, tổ chức tôn giáo trực thuộc, tô"))

    assert _articles(chunks) == ["Điều 40", "Điều 41", "Điều 42"]
    by_article = {c.metadata["article"]: c.content for c in chunks}
    assert "Thẩm quyền chấp thuận" in by_article["Điều 41"]
    assert "Thẩm quyền chấp thuận" not in by_article["Điều 40"]


@pytest.mark.parametrize(
    "heading",
    [
        "Đại hội của tổ chức tôn giáo, tổ chức tôn giáo trực thuộc, tô",  # no heading at all
        "Điều này. Đại hội của tổ chức tôn giáo",  # a word, not a number
        "điều al. đại hội của tổ chức tôn giáo",
    ],
)
def test_missing_article_is_not_guessed(heading, capsys):
    chunks = _chunk(_law_16(heading))

    assert "Điều 41" not in _articles(chunks)
    assert "Điều 41 is missing" in capsys.readouterr().out
    assert "Thẩm quyền chấp thuận" in _all_text(chunks)


def test_two_unreadable_headings_are_not_guessed():
    text = _law_16("Điều al. Đại hội của tổ chức tôn giáo, tổ chức tôn giáo trực thuộc, tô")
    text = text.replace(
        "Điều 42.", "Điều bl. Hội đoàn của tổ chức tôn giáo\n1. Quy định khác.\nĐiều 42."
    )

    assert "Điều 41" not in _articles(_chunk(text))


ANNEXED_LAW = (
    "Điều 51. Hiệu lực thi hành\nLuật này có hiệu lực thi hành từ ngày ký ban hành.\n"
    "Điều 52. Điều khoản chuyển tiếp\n"
    "1. Nhà đầu tư đã được cấp Giấy phép đầu tư tiếp tục thực hiện theo\n"
    "Phụ lục IV và trình Quốc hội sửa đổi, bổ sung Điều này.\n"
    "2. Dự án được tiếp tục thực hiện theo quy định.\n"
    "CHỦ TỊCH QUỐC HỘI\n"
    "Phụ lục I\n"
    "CÁC CHẤT MA TÚY CẤM ĐẦU TƯ KINH DOANH\n"
    "(Ban hành kèm theo Luật Đầu tư số 143/2025/QH15)\n"
    + "".join(f"{n} Chất số {n} trong danh mục này có tên dài\n" for n in range(1, 120))
    + "Phụ lục II\nDANH MỤC HÓA CHẤT, KHOÁNG VẬT CẤM\n1 Amiang\n"
)


def test_annexes_are_not_part_of_the_last_article():
    chunks = _chunk(ANNEXED_LAW)

    last = [c for c in chunks if c.metadata.get("article") == "Điều 52"]
    assert "Giấy phép đầu tư" in _all_text(last)
    assert "Chất số" not in _all_text(last)
    # Text that only starts like an annex heading stays.
    assert "Phụ lục IV và trình Quốc hội" in _all_text(last)

    first = [c for c in chunks if c.metadata.get("section") == "Phụ lục I"]
    assert len(first) > 1
    assert all(c.content.startswith("Phụ lục I") for c in first)
    assert all(c.metadata.get("article") is None for c in first)
    assert all("parent_id" not in c.metadata for c in first)
    assert "Amiang" in _all_text(
        [c for c in chunks if c.metadata.get("section") == "Phụ lục II"]
    )


def test_annex_text_is_all_kept():
    text = _all_text(_chunk(ANNEXED_LAW))

    assert all(line in text for line in ANNEXED_LAW.splitlines())


def test_annex_chunks_get_the_documents_validity_like_any_other(
    dummy_settings_env, monkeypatch
):
    import src.services.ingestion_service as ingestion_module

    service = ingestion_module.IngestionService.__new__(ingestion_module.IngestionService)
    saved = []
    noop = type("_Store", (), {"__getattr__": lambda self, name: lambda *a, **k: None})()
    service.minio_service = service.postgres_store = noop
    service.chunker = LegalChunker()
    service.embedder = type("_E", (), {"embed_text": lambda self, text: [0.0]})()
    monkeypatch.setattr(
        noop.__class__, "save_chunks", lambda self, rows: saved.extend(rows), raising=False
    )
    monkeypatch.setattr(
        noop.__class__, "is_cancel_requested", lambda self, i: False, raising=False
    )
    service.elasticsearch_store = noop
    document = ParsedDocument(
        text=ANNEXED_LAW, pages=[ParsedPage(page_number=1, text=ANNEXED_LAW)]
    )

    service._store_parsed_document(
        document, 5, "k", "luat143.pdf", "Luật Đầu tư 2025",
        {"effective_date": "2026-03-01", "amended_by_ids": [20]},
    )

    annexes = [c for c, _ in saved if (c.metadata.get("section") or "").startswith("Phụ lục")]
    assert annexes
    assert all(
        c.metadata["effective_date"] == "2026-03-01" and c.metadata["amended_by_ids"] == [20]
        for c, _ in saved
    )
