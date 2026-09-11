from pathlib import Path
from typing import Callable, Protocol

from src.schemas.ingestion import ParsedDocument
from src.services.parsers.docx_parser import DocxParser
from src.services.parsers.pdf_parser import PdfParser
from src.services.parsers.txt_parser import TxtParser


class DocumentParser(Protocol):
    def parse(
        self,
        source: str | Path | bytes,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> ParsedDocument:
        pass


class DocumentParserFactory:
    @staticmethod
    def get_parser(file_name: str | Path) -> DocumentParser:
        suffix = Path(file_name).suffix.lower()

        if suffix == ".txt":
            return TxtParser()

        if suffix == ".docx":
            return DocxParser()

        if suffix == ".pdf":
            return PdfParser()

        raise ValueError(f"Unsupported document file type: {suffix}")
