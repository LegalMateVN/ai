from types import SimpleNamespace

from src.services.parsers.pdf_parser import PdfParser


def _make_parser(monkeypatch, poppler_path=None):
    monkeypatch.setattr(
        "src.services.parsers.pdf_parser.get_settings",
        lambda: SimpleNamespace(
            tesseract_cmd=None,
            pdf_text_min_chars=20,
            poppler_path=poppler_path,
            ocr_lang="vie+eng",
        ),
    )
    return PdfParser()


def test_extract_page_text_uses_pdftotext_not_pypdf(monkeypatch):
    # pypdf's PageObject.extract_text() inserts a stray space between some
    # accented characters (e.g. "đất" -> "đ ất") - this test just needs to
    # confirm _extract_page_text no longer goes through pypdf, and instead
    # calls pdftotext (poppler) correctly with the right page to extract.
    parser = _make_parser(monkeypatch)

    calls = []

    def fake_run(cmd, input, capture_output, check):  # noqa: A002
        calls.append(cmd)
        return SimpleNamespace(stdout="đất nước".encode("utf-8"))

    monkeypatch.setattr("subprocess.run", fake_run)

    text = parser._extract_page_text(b"fake-pdf-bytes", 3)

    assert text == "đất nước"
    assert calls == [["pdftotext", "-f", "3", "-l", "3", "-", "-"]]


def test_extract_page_text_uses_poppler_path_when_set(monkeypatch):
    parser = _make_parser(monkeypatch, poppler_path="/opt/poppler/bin")

    calls = []
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, input, capture_output, check: calls.append(cmd)
        or SimpleNamespace(stdout=b""),
    )

    parser._extract_page_text(b"fake-pdf-bytes", 1)

    assert calls[0][0] in ("/opt/poppler/bin/pdftotext", "\\opt\\poppler\\bin\\pdftotext")
