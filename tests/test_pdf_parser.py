from types import SimpleNamespace

from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, NumberObject

from src.services.parsers.pdf_parser import PdfParser


def _make_parser(monkeypatch, poppler_path=None):
    monkeypatch.setattr(
        "src.services.parsers.pdf_parser.get_settings",
        lambda: SimpleNamespace(
            tesseract_cmd=None,
            pdf_text_min_chars=20,
            pdf_scan_text_max_chars=500,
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


def _page(**images):
    """A page drawing the given images: name=(width, height)."""
    writer = PdfWriter()
    page = writer.add_blank_page(595, 842)
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/XObject"): DictionaryObject(
                {
                    NameObject(f"/{name}"): DictionaryObject(
                        {
                            NameObject("/Subtype"): NameObject("/Image"),
                            NameObject("/Width"): NumberObject(width),
                            NameObject("/Height"): NumberObject(height),
                        }
                    )
                    for name, (width, height) in images.items()
                }
            )
        }
    )
    return page


SIGNATURE = (
    "Ký bởi: Cổng Thông tin điện tử Chính phủ\n"
    "Email: thongtinchinhphu@chinhphu.vn\n"
    "Cơ quan: Văn phòng Chính phủ\n"
    "Thời gian ký: 01.08.2017 10:08:23 +07:00"
)


def test_signed_scan_is_ocred_though_the_signature_is_text(monkeypatch):
    parser = _make_parser(monkeypatch)

    assert parser._needs_ocr(SIGNATURE, _page(scan=(1704, 2200)))


def test_text_page_is_not_ocred(monkeypatch):
    parser = _make_parser(monkeypatch)

    # a short last page, with a seal
    assert not parser._needs_ocr(SIGNATURE, _page(seal=(300, 300)))
    # a scan that already has an OCR text layer
    assert not parser._needs_ocr("nội dung " * 100, _page(scan=(1704, 2200)))
    assert parser._needs_ocr("", _page())
