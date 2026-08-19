from pathlib import Path

from src.schemas.ingestion import ParsedDocument, ParsedPage


class TxtParser:
    def parse(self, source: str | Path | bytes) -> ParsedDocument:
        if isinstance(source, bytes):
            text = source.decode("utf-8")
        else:
            path = Path(source)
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
