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

        for index, page in enumerate(reader.pages, start=1):
            # Gọi trước khi xử lý trang (không phải sau) để việc hủy dừng
            # ngay, không tốn thêm 1 lượt OCR nữa trước khi dừng hẳn.
            if progress_callback:
                progress_callback(index, total_pages)

            text = page.extract_text() or ""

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
