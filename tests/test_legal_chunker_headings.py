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
