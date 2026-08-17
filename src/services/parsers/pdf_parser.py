from pathlib import Path

import pytesseract
from pdf2image import convert_from_path
from pypdf import PdfReader

from src.core.config import get_settings
from src.schemas.ingestion import ParsedDocument, ParsedPage


class PdfParser:
    def __init__(self) -> None:
        self.settings = get_settings()

        if self.settings.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self.settings.tesseract_cmd

    def parse(self, file_path: str | Path) -> ParsedDocument:
        path = Path(file_path)
        reader = PdfReader(path)

        pages: list[ParsedPage] = []

        for index, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if len(text.strip()) < self.settings.pdf_text_min_chars:
                ocr_text = self._ocr_page(path, index)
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

    def _ocr_page(self, file_path: Path, page_number: int) -> str:
        images = convert_from_path(
            file_path,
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