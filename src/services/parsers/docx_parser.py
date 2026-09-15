from io import BytesIO
from pathlib import Path
from typing import Callable

from docx import Document
from docx.oxml.ns import qn

from src.schemas.ingestion import ParsedDocument, ParsedPage
from src.services.parsers.docx_list_numbering import DocxListNumberer


class DocxParser:
    def parse(
        self,
        source: str | Path | bytes,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> ParsedDocument:
        document_source = BytesIO(source) if isinstance(source, bytes) else Path(source)
        document = Document(document_source)
        numberer = DocxListNumberer(document)

        paragraphs: list[str] = []
        for p in document.paragraphs:
            text = p.text.strip()
            if not text:
                continue

            # `p.text` NEVER contains a Word auto-numbered list's number
            # (e.g. the "1." of a "Khoản" using a Numbered List instead of
            # being typed by hand) — that number is drawn by Word itself at
            # display time based on numbering.xml, it isn't part of the
            # paragraph's actual text. Missing this number makes
            # LegalStructureDetector fail to recognize Khoản/Điểm ->
            # citation loses "Khoản", can't scroll to the right spot (see
            # docx_list_numbering.py). Reconstruct it and prepend it,
            # matching exactly what a reader sees in Word.
            marker = self._list_marker(p, numberer)
            if marker:
                text = f"{marker} {text}"

            paragraphs.append(text)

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

    def _list_marker(self, paragraph, numberer: DocxListNumberer) -> str | None:
        p_pr = paragraph._p.pPr
        num_pr = p_pr.numPr if p_pr is not None else None
        if num_pr is None:
            return None

        num_id_el = num_pr.find(qn("w:numId"))
        ilvl_el = num_pr.find(qn("w:ilvl"))
        if num_id_el is None or ilvl_el is None:
            return None

        num_id = num_id_el.get(qn("w:val"))
        ilvl_raw = ilvl_el.get(qn("w:val"))
        if num_id is None or ilvl_raw is None:
            return None

        return numberer.next_marker(num_id, int(ilvl_raw))
