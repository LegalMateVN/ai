from src.services.citation_formatter import CitationFormatter


def test_format_label_point_without_clause_is_not_dropped():
    # A real bug: many articles list "a) b) c)..." directly under the
    # article, with no intermediate "Khoản" level — clause=None but point
    # still has a value. Before the fix, the old branching fell straight
    # through to "article only", dropping the point and making two
    # different points of the same article show up with the exact same
    # label.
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
