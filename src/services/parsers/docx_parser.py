from io import BytesIO
from pathlib import Path
from typing import Callable

from docx import Document

from src.schemas.ingestion import ParsedDocument, ParsedPage


class DocxParser:
    def parse(
        self,
        source: str | Path | bytes,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> ParsedDocument:
        document_source = BytesIO(source) if isinstance(source, bytes) else Path(source)
        document = Document(document_source)
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        text = "\n".join(paragraphs)

        return ParsedDocument(
            text=text,
            pages=[
                ParsedPage(
                    page_number=None,
                    text=text,
                )
            ],
        )
