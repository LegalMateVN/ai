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
            # Gọi trước khi xử lý trang (không phải sau) để việc hủy dừng
            # ngay, không tốn thêm 1 lượt OCR nữa trước khi dừng hẳn.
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

    # pypdf's PageObject.extract_text() (dùng trước đây) có bug đã biết: với
    # 1 số font/kerning table (kể cả font phổ biến trong văn bản pháp luật VN
    # scan/xuất từ Word), nó chèn nhầm khoảng trắng NGAY GIỮA 1 từ có dấu
    # (vd "đất" -> "đ ất") — đã test trực tiếp và xác nhận: cùng 1 file PDF,
    # `pdftotext` (poppler, cùng binary pdf2image/_ocr_page bên dưới đã dùng)
    # trích ra đúng "đất" liền, không hề chèn khoảng trắng lạ. Lỗi khoảng
    # trắng này lan tới tận citation.content hiển thị cho người dùng và làm
    # sai luôn cả việc so khớp cuộn-tới-đúng-vị-trí ở FE (xem citation-match.ts
    # bên fe-be) — không liên quan gì tới LibreOffice/font Docker của
    # DocumentConversionService bên NestJS (2 pipeline hoàn toàn tách biệt).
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
