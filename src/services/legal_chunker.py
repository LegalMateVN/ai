import re
from pathlib import Path

from src.schemas.ingestion import LegalChunk, ParsedDocument
from src.services.legal_structure_detector import (
    LegalHeading,
    LegalHeadingType,
    LegalStructureDetector,
)

OPENING_QUOTES = ("“", '"')
CLOSING_QUOTES = ("”", '"')
# A line of an amending law that starts its next item ("127. Sửa đổi, bổ
# sung Điều 342 như sau:") — ends a quoted passage even when OCR lost its
# closing quote, so one missing "”" can't swallow the rest of the document.
AMENDMENT_ITEM_RE = re.compile(
    r"^\d+[.,]\s+(Sửa đổi|Bổ sung|Bãi bỏ|Thay thế|Thay cụm|Bỏ cụm)",
    re.IGNORECASE,
)
# Safety cap on a quoted passage, in lines (the longest amended article is
# well under this).
MAX_QUOTED_LINES = 400


class LegalChunker:
    def __init__(self) -> None:
        self.detector = LegalStructureDetector()

    def chunk(
        self,
        parsed_document: ParsedDocument,
        source_file: str,
        document_id: int | None = None,
        object_key: str | None = None,
        title: str | None = None,
    ) -> list[LegalChunk]:
        document_title = title or Path(source_file).stem

        # (line, page_number) pairs in document order — reproduces exactly
        # the same line sequence as parsed_document.text.splitlines() would
        # (each ParsedPage.text is already .strip()'d by the parser, see
        # pdf_parser.py, so joining pages with "\n" and splitting again
        # can't differ from splitting each page's own lines and
        # concatenating them), but keeps each line's page attached so every
        # chunk below can record the page it starts on. This is what lets a
        # SCANNED PDF still navigate to roughly the right spot: the FE's
        # citation viewer normally finds the exact passage by searching the
        # rendered PDF's own text layer, but a scanned page has none — a
        # known `page` lets it fall back to jumping to the right PAGE
        # instead of guessing (see citation-match.ts / pdf-citation-viewer.tsx
        # on the fe-be side).
        tagged_lines: list[tuple[str, int | None]] = [
            (line.strip(), page.page_number)
            for page in parsed_document.pages
            for line in page.text.splitlines()
            if line.strip()
        ]

        current = {
            "part": None,
            "chapter": None,
            "section": None,
            "sub_section": None,
            "article": None,
            "article_title": None,
        }

        # (metadata, tagged_lines) per article — kept as tagged lines
        # (not yet joined into a plain string) so the child-chunk splitters
        # below can still tell which page each line came from.
        parent_records: list[tuple[dict, list[tuple[str, int | None]]]] = []
        current_article_lines: list[tuple[str, int | None]] = []
        current_article_metadata: dict | None = None

        def flush_current_article() -> None:
            nonlocal current_article_lines, current_article_metadata

            if not current_article_lines or not current_article_metadata:
                return

            article_text = "\n".join(line for line, _ in current_article_lines).strip()

            if len(article_text) < 20:
                current_article_lines = []
                current_article_metadata = None
                return

            parent_records.append(
                (current_article_metadata.copy(), current_article_lines)
            )

            current_article_lines = []
            current_article_metadata = None

        headings = self._detect_headings([line for line, _ in tagged_lines])

        for (line, page_number), heading in zip(tagged_lines, headings):
            if heading and heading.type == LegalHeadingType.PART:
                flush_current_article()
                current["part"] = line
                current["chapter"] = None
                current["section"] = None
                current["sub_section"] = None
                continue

            if heading and heading.type == LegalHeadingType.CHAPTER:
                flush_current_article()
                current["chapter"] = line
                current["section"] = None
                current["sub_section"] = None
                continue

            if heading and heading.type == LegalHeadingType.SECTION:
                flush_current_article()
                current["section"] = line
                current["sub_section"] = None
                continue

            if heading and heading.type == LegalHeadingType.SUBSECTION:
                flush_current_article()
                current["sub_section"] = line
                continue

            if heading and heading.type == LegalHeadingType.ARTICLE:
                flush_current_article()

                current["article"] = f"Điều {heading.number}"
                current["article_title"] = heading.title

                current_article_metadata = {
                    "document_id": document_id,
                    "object_key": object_key,
                    "document_title": document_title,
                    "part": current["part"],
                    "chapter": current["chapter"],
                    "section": current["section"],
                    "sub_section": current["sub_section"],
                    "article": current["article"],
                    "article_title": current["article_title"],
                    "chunk_level": "article",
                    "source_file": source_file,
                    "page": page_number,
                }

                current_article_lines = [(line, page_number)]
                continue

            if current_article_metadata:
                current_article_lines.append((line, page_number))

        flush_current_article()

        child_chunks: list[LegalChunk] = []

        for parent_metadata, parent_lines in parent_records:
            child_chunks.extend(
                self._split_article_into_child_chunks(parent_metadata, parent_lines)
            )

        return child_chunks

    def _detect_headings(self, lines: list[str]) -> list[LegalHeading | None]:
        """The heading each line starts, or None — and always None for a
        line inside a quoted passage. An amending law quotes the new text
        of every article it changes (“Điều 341. Tội làm giả… 1. Người
        nào…”.); those quoted "Điều" / "1." lines belong to the amending
        item that quotes them, not to the amending law's own structure, so
        they must not open a new article, clause or point.
        """
        headings: list[LegalHeading | None] = []
        inside_quote = False
        quoted_lines = 0

        for line in lines:
            if inside_quote and (
                AMENDMENT_ITEM_RE.match(line) or quoted_lines >= MAX_QUOTED_LINES
            ):
                inside_quote = False

            if inside_quote:
                headings.append(None)
                quoted_lines += 1
                if line.endswith(CLOSING_QUOTES) or any(
                    q in line for q in ("”.", "”;", "”,", '".')
                ):
                    inside_quote = False
                continue

            if line.startswith(OPENING_QUOTES):
                headings.append(None)
                rest = line[1:]
                if not any(q in rest for q in CLOSING_QUOTES):
                    inside_quote = True
                    quoted_lines = 0
                continue

            headings.append(self.detector.detect(line))
            # "…như sau: “Điều 341. …" — a quote opened mid-line and still
            # open at its end covers the following lines.
            opened_at = line.rfind("“")
            if opened_at != -1 and "”" not in line[opened_at:]:
                inside_quote = True
                quoted_lines = 0

        return headings

    def _split_article_into_child_chunks(
        self,
        parent_metadata: dict,
        parent_lines: list[tuple[str, int | None]],
    ) -> list[LegalChunk]:
        parent_meta = parent_metadata
        parent_text = "\n".join(line for line, _ in parent_lines)

        max_article_chars = 1800
        max_clause_chars = 1200

        parent_id = f"{parent_meta['source_file']}::{parent_meta['article']}"

        if len(parent_text) <= max_article_chars:
            child_meta = parent_meta.copy()
            child_meta["chunk_level"] = "article_child"
            child_meta["parent_id"] = parent_id
            child_meta["clause"] = None
            child_meta["point"] = None
            # "page" already carries the article's own start page, copied
            # from parent_meta above — the whole article fits in one chunk
            # so its start page is the only page worth pointing to.

            return [
                LegalChunk(
                    content=parent_text,
                    metadata=child_meta,
                )
            ]

        if not parent_lines:
            return []

        article_heading, article_heading_page = parent_lines[0]
        body_lines = parent_lines[1:]

        child_chunks: list[LegalChunk] = []
        current_clause_number: str | None = None
        current_clause_page: int | None = None
        current_lines: list[tuple[str, int | None]] = []

        def flush_current_clause() -> None:
            nonlocal current_clause_number, current_lines, current_clause_page

            if not current_lines:
                return

            child_text = (
                article_heading
                + "\n"
                + "\n".join(line for line, _ in current_lines).strip()
            )

            child_meta = parent_meta.copy()
            child_meta["chunk_level"] = "clause"
            child_meta["parent_id"] = parent_id
            child_meta["clause"] = (
                f"Khoản {current_clause_number}" if current_clause_number else None
            )
            child_meta["point"] = None
            child_meta["page"] = (
                current_clause_page
                if current_clause_page is not None
                else article_heading_page
            )

            clause_chunk = LegalChunk(
                content=child_text,
                metadata=child_meta,
            )

            child_chunks.extend(
                self._split_clause_into_point_chunks(
                    clause_chunk,
                    [(article_heading, article_heading_page), *current_lines],
                    max_clause_chars=max_clause_chars,
                )
            )

            current_lines = []

        clause_headings = self._detect_headings([text for text, _ in body_lines])

        for (text, page_number), heading in zip(body_lines, clause_headings):
            if heading and heading.type == LegalHeadingType.CLAUSE:
                flush_current_clause()
                current_clause_number = heading.number
                current_clause_page = page_number
                current_lines = [(text, page_number)]
                continue

            if current_lines:
                current_lines.append((text, page_number))
            else:
                current_clause_number = None
                current_clause_page = page_number
                current_lines = [(text, page_number)]

        flush_current_clause()

        if not child_chunks:
            child_meta = parent_meta.copy()
            child_meta["chunk_level"] = "article_child"
            child_meta["parent_id"] = parent_id
            child_meta["clause"] = None
            child_meta["point"] = None

            child_chunks.append(
                LegalChunk(
                    content=parent_text,
                    metadata=child_meta,
                )
            )

        return child_chunks

    def _split_clause_into_point_chunks(
        self,
        clause_chunk: LegalChunk,
        tagged_lines: list[tuple[str, int | None]],
        max_clause_chars: int,
    ) -> list[LegalChunk]:
        clause_text = clause_chunk.content
        clause_meta = clause_chunk.metadata

        if len(clause_text) <= max_clause_chars:
            return [clause_chunk]

        if len(tagged_lines) <= 2:
            return [clause_chunk]

        article_heading, _article_heading_page = tagged_lines[0]
        clause_heading, clause_heading_page = tagged_lines[1]
        body_lines = tagged_lines[2:]

        point_chunks: list[LegalChunk] = []
        current_point_number: str | None = None
        current_point_page: int | None = None
        current_lines: list[tuple[str, int | None]] = []

        def flush_current_point() -> None:
            nonlocal current_point_number, current_lines, current_point_page

            if not current_lines:
                return

            point_text = (
                article_heading
                + "\n"
                + clause_heading
                + "\n"
                + "\n".join(line for line, _ in current_lines).strip()
            )

            point_meta = clause_meta.copy()
            point_meta["chunk_level"] = "point"
            point_meta["point"] = (
                f"Điểm {current_point_number}" if current_point_number else None
            )
            point_meta["page"] = (
                current_point_page
                if current_point_page is not None
                else clause_heading_page
            )

            point_chunks.append(
                LegalChunk(
                    content=point_text,
                    metadata=point_meta,
                )
            )

            current_lines = []

        point_headings = self._detect_headings([text for text, _ in body_lines])

        for (text, page_number), heading in zip(body_lines, point_headings):
            if heading and heading.type == LegalHeadingType.POINT:
                flush_current_point()
                current_point_number = heading.number
                current_point_page = page_number
                current_lines = [(text, page_number)]
                continue

            if current_lines:
                current_lines.append((text, page_number))
            else:
                current_point_number = None
                current_point_page = page_number
                current_lines = [(text, page_number)]

        flush_current_point()

        if not point_chunks:
            return [clause_chunk]

        return point_chunks
