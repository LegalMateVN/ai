from docx.oxml import parse_xml

from src.services.parsers.docx_list_numbering import DocxListNumberer

NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
)


def _numbering_xml(body: str) -> str:
    return f"<w:numbering {NS}>{body}</w:numbering>"


class FakeNumberingPart:
    def __init__(self, element) -> None:
        self.element = element


class FakePart:
    def __init__(self, element) -> None:
        self.numbering_part = FakeNumberingPart(element)


class FakeDocument:
    """Stands in for docx.Document — DocxListNumberer only needs
    `document.part.numbering_part.element`, not the whole real python-docx
    machinery (the style/paragraph builder doesn't produce
    paragraph-level numPr when building a brand-new docx in a test, see
    the debugging discussion — only a REAL docx file with numPr directly
    on each paragraph reflects the behavior that actually needs
    testing)."""

    def __init__(self, numbering_xml: str) -> None:
        self.part = FakePart(parse_xml(numbering_xml))


# Mirrors the exact real numbering.xml structure of the legal code that
# hit the bug: numId=5 -> abstractNumId=2, level 0 = "Khoản" (decimal,
# "%1."), level 1 = "Điểm" (lowerLetter, "%2)") — see
# docx_list_numbering.py.
KHOAN_DIEM_XML = _numbering_xml(
    """
    <w:abstractNum w:abstractNumId="2">
      <w:lvl w:ilvl="0">
        <w:start w:val="1"/>
        <w:numFmt w:val="decimal"/>
        <w:lvlText w:val="%1."/>
      </w:lvl>
      <w:lvl w:ilvl="1">
        <w:start w:val="1"/>
        <w:numFmt w:val="lowerLetter"/>
        <w:lvlText w:val="%2)"/>
      </w:lvl>
    </w:abstractNum>
    <w:num w:numId="5">
      <w:abstractNumId w:val="2"/>
    </w:num>
    """
)


def test_clause_and_point_numbering_matches_word_rendering():
    numberer = DocxListNumberer(FakeDocument(KHOAN_DIEM_XML))

    assert numberer.next_marker("5", 0) == "1."
    assert numberer.next_marker("5", 1) == "a)"
    assert numberer.next_marker("5", 1) == "b)"
    assert numberer.next_marker("5", 1) == "c)"


def test_deeper_level_counter_resets_when_shallower_level_advances():
    numberer = DocxListNumberer(FakeDocument(KHOAN_DIEM_XML))

    numberer.next_marker("5", 0)  # "1."
    numberer.next_marker("5", 1)  # "a)"
    numberer.next_marker("5", 1)  # "b)"

    assert numberer.next_marker("5", 0) == "2."
    # Moving to Khoản 2 -> Điểm must reset to "a)", not continue with "c)".
    assert numberer.next_marker("5", 1) == "a)"


def test_unknown_num_id_returns_none():
    numberer = DocxListNumberer(FakeDocument(KHOAN_DIEM_XML))

    assert numberer.next_marker("999", 0) is None


def test_bullet_level_returns_none_not_a_structural_marker():
    numberer = DocxListNumberer(
        FakeDocument(
            _numbering_xml(
                """
                <w:abstractNum w:abstractNumId="9">
                  <w:lvl w:ilvl="0">
                    <w:numFmt w:val="bullet"/>
                    <w:lvlText w:val="•"/>
                  </w:lvl>
                </w:abstractNum>
                <w:num w:numId="1">
                  <w:abstractNumId w:val="9"/>
                </w:num>
                """
            )
        )
    )

    assert numberer.next_marker("1", 0) is None


def test_start_override_is_respected():
    numberer = DocxListNumberer(
        FakeDocument(
            _numbering_xml(
                """
                <w:abstractNum w:abstractNumId="3">
                  <w:lvl w:ilvl="0">
                    <w:start w:val="1"/>
                    <w:numFmt w:val="decimal"/>
                    <w:lvlText w:val="%1."/>
                  </w:lvl>
                </w:abstractNum>
                <w:num w:numId="7">
                  <w:abstractNumId w:val="3"/>
                  <w:lvlOverride w:ilvl="0">
                    <w:startOverride w:val="5"/>
                  </w:lvlOverride>
                </w:num>
                """
            )
        )
    )

    assert numberer.next_marker("7", 0) == "5."
    assert numberer.next_marker("7", 0) == "6."


def test_roman_and_upper_letter_formats():
    numberer = DocxListNumberer(
        FakeDocument(
            _numbering_xml(
                """
                <w:abstractNum w:abstractNumId="4">
                  <w:lvl w:ilvl="0">
                    <w:start w:val="1"/>
                    <w:numFmt w:val="upperRoman"/>
                    <w:lvlText w:val="%1."/>
                  </w:lvl>
                  <w:lvl w:ilvl="1">
                    <w:start w:val="1"/>
                    <w:numFmt w:val="upperLetter"/>
                    <w:lvlText w:val="%2."/>
                  </w:lvl>
                </w:abstractNum>
                <w:num w:numId="2">
                  <w:abstractNumId w:val="4"/>
                </w:num>
                """
            )
        )
    )

    assert numberer.next_marker("2", 0) == "I."
    assert numberer.next_marker("2", 0) == "II."
    assert numberer.next_marker("2", 1) == "A."
