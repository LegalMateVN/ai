from pathlib import Path

from src.schemas.ingestion import ParsedDocument, ParsedPage


class TxtParser:
    def parse(self, file_path: str | Path) -> ParsedDocument:
        path = Path(file_path)

        text = path.read_text(encoding="utf-8")

        return ParsedDocument(
            text=text,
            pages=[
                ParsedPage(
                    page_number=None,
                    text=text,
                )
            ],
        )