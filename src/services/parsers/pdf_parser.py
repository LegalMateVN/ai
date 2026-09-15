import subprocess
from io import BytesIO
from pathlib import Path
from typing import Callable

import pytesseract
from pdf2image import convert_from_bytes
from pypdf import PdfReader

from src.core.config import get_settings
from src.schemas.ingestion import ParsedDocument, ParsedPage


class PdfParser:
    def __init__(self) -> None:
        self.settings = get_settings()

        if self.settings.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self.settings.tesseract_cmd

    def parse(
        self,
        source: str | Path | bytes,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> ParsedDocument:
        document_bytes = source if isinstance(source, bytes) else Path(source).read_bytes()
        reader = PdfReader(BytesIO(document_bytes))
        total_pages = len(reader.pages)

        pages: list[ParsedPage] = []

        for index in range(1, total_pages + 1):
            # Called before processing a page (not after) so cancellation
            # stops immediately, without paying for one more OCR pass
            # before actually stopping.
            if progress_callback:
                progress_callback(index, total_pages)

            text = self._extract_page_text(document_bytes, index)

            if len(text.strip()) < self.settings.pdf_text_min_chars:
                ocr_text = self._ocr_page(document_bytes, index)
                if ocr_text.strip():
                    text = ocr_text

            if text.strip():
                pages.append(
                    ParsedPage(
                        page_number=index,
                        text=text.strip(),
                    )
                )

        full_text = "\n".join(page.text for page in pages)

        return ParsedDocument(
            text=full_text,
            pages=pages,
        )

    # pypdf's PageObject.extract_text() (used previously) has a known bug:
    # with certain fonts/kerning tables (including fonts common in
    # Vietnamese legal documents scanned or exported from Word), it
    # inserts a stray space RIGHT IN THE MIDDLE of an accented word (e.g.
    # "đất" -> "đ ất") — directly tested and confirmed: for the exact same
    # PDF file, `pdftotext` (poppler, the same binary pdf2image/_ocr_page
    # below already uses) extracts "đất" correctly, with no stray space at
    # all. This spacing bug reaches all the way to citation.content shown
    # to the user and also breaks the FE's scroll-to-position matching (see
    # citation-match.ts in fe-be) — unrelated to
    # DocumentConversionService's LibreOffice/font Docker setup on the
    # NestJS side (2 completely separate pipelines).
    def _extract_page_text(self, document_bytes: bytes, page_number: int) -> str:
        binary = (
            str(Path(self.settings.poppler_path) / "pdftotext")
            if self.settings.poppler_path
            else "pdftotext"
        )
        result = subprocess.run(
            [binary, "-f", str(page_number), "-l", str(page_number), "-", "-"],
            input=document_bytes,
            capture_output=True,
            check=False,
        )
        return result.stdout.decode("utf-8", errors="replace")

    def _ocr_page(self, document_bytes: bytes, page_number: int) -> str:
        images = convert_from_bytes(
            document_bytes,
            first_page=page_number,
            last_page=page_number,
            poppler_path=self.settings.poppler_path,
        )

        if not images:
            return ""

        return pytesseract.image_to_string(
            images[0],
            lang=self.settings.ocr_lang,
        )
