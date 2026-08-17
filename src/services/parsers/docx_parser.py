from pathlib import Path

from docx import Document

from src.schemas.ingestion import ParsedDocument, ParsedPage


class DocxParser:
    def parse(self, file_path: str | Path) -> ParsedDocument:
        path = Path(file_path)

        document = Document(path)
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