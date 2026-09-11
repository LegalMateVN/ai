from src.services.citation_formatter import CitationFormatter


def test_format_label_point_without_clause_is_not_dropped():
    # Bug thật: nhiều điều liệt kê thẳng "a) b) c)..." dưới article, không
    # qua "Khoản" trung gian — clause=None nhưng point vẫn có giá trị. Trước
    # fix, nhánh cũ rơi thẳng xuống "chỉ có article", làm mất point khiến 2
    # điểm khác nhau của cùng 1 điều hiện ra nhãn giống hệt nhau.
    formatter = CitationFormatter()

    label_d = formatter.format_label(
        {"document_title": "X", "article": "Điều 3", "clause": None, "point": "Điểm đ"}
    )
    label_g = formatter.format_label(
        {"document_title": "X", "article": "Điều 3", "clause": None, "point": "Điểm g"}
    )

    assert label_d != label_g
    assert "Điểm đ" in label_d
    assert "Điểm g" in label_g


def test_format_label_full_hierarchy_unchanged():
    formatter = CitationFormatter()

    label = formatter.format_label(
        {
            "document_title": "X",
            "article": "Điều 3",
            "clause": "Khoản 1",
            "point": "Điểm a",
        }
    )

    assert label == "X - Điểm a Khoản 1 Điều 3"


def test_format_label_clause_only_unchanged():
    formatter = CitationFormatter()

    label = formatter.format_label(
        {"document_title": "X", "article": "Điều 3", "clause": "Khoản 1", "point": None}
    )

    assert label == "X - Khoản 1 Điều 3"


def test_format_label_article_only_unchanged():
    formatter = CitationFormatter()

    label = formatter.format_label(
        {"document_title": "X", "article": "Điều 3", "clause": None, "point": None}
    )

    assert label == "X - Điều 3"
