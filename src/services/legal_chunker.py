from pathlib import Path

from src.schemas.ingestion import LegalChunk, ParsedDocument
from src.services.legal_structure_detector import (
    LegalHeadingType,
    LegalStructureDetector,
)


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
        text = parsed_document.text
        document_title = title or Path(source_file).stem

        current = {
            "part": None,
            "chapter": None,
            "section": None,
            "sub_section": None,
            "article": None,
            "article_title": None,
        }

        parent_chunks: list[LegalChunk] = []
        current_article_lines: list[str] = []
        current_article_metadata: dict | None = None

        def flush_current_article() -> None:
            nonlocal current_article_lines, current_article_metadata

            if not current_article_lines or not current_article_metadata:
                return

            article_text = "\n".join(current_article_lines).strip()

            if len(article_text) < 20:
                current_article_lines = []
                current_article_metadata = None
                return

            parent_chunks.append(
                LegalChunk(
                    content=article_text,
                    metadata=current_article_metadata.copy(),
                )
            )

            current_article_lines = []
            current_article_metadata = None

        for raw_line in text.splitlines():
            line = raw_line.strip()

            if not line:
                continue

            heading = self.detector.detect(line)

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
                }

                current_article_lines = [line]
                continue

            if current_article_metadata:
                current_article_lines.append(line)

        flush_current_article()

        child_chunks: list[LegalChunk] = []

        for parent_chunk in parent_chunks:
            child_chunks.extend(self._split_article_into_child_chunks(parent_chunk))

        return child_chunks

    def _split_article_into_child_chunks(
        self,
        parent_chunk: LegalChunk,
    ) -> list[LegalChunk]:
        parent_text = parent_chunk.content
        parent_meta = parent_chunk.metadata

        max_article_chars = 1800
        max_clause_chars = 1200

        parent_id = f"{parent_meta['source_file']}::{parent_meta['article']}"

        if len(parent_text) <= max_article_chars:
            child_meta = parent_meta.copy()
            child_meta["chunk_level"] = "article_child"
            child_meta["parent_id"] = parent_id
            child_meta["clause"] = None
            child_meta["point"] = None

            return [
                LegalChunk(
                    content=parent_text,
                    metadata=child_meta,
                )
            ]

        lines = parent_text.splitlines()

        if not lines:
            return []

        article_heading = lines[0].strip()
        body_lines = lines[1:]

        child_chunks: list[LegalChunk] = []
        current_clause_number: str | None = None
        current_lines: list[str] = []

        def flush_current_clause() -> None:
            nonlocal current_clause_number, current_lines

            if not current_lines:
                return

            child_text = article_heading + "\n" + "\n".join(current_lines).strip()

            child_meta = parent_meta.copy()
            child_meta["chunk_level"] = "clause"
            child_meta["parent_id"] = parent_id
            child_meta["clause"] = (
                f"Khoản {current_clause_number}"
                if current_clause_number
                else None
            )
            child_meta["point"] = None

            clause_chunk = LegalChunk(
                content=child_text,
                metadata=child_meta,
            )

            child_chunks.extend(
                self._split_clause_into_point_chunks(
                    clause_chunk,
                    max_clause_chars=max_clause_chars,
                )
            )

            current_lines = []

        for line in body_lines:
            text = line.strip()

            if not text:
                continue

            heading = self.detector.detect(text)

            if heading and heading.type == LegalHeadingType.CLAUSE:
                flush_current_clause()
                current_clause_number = heading.number
                current_lines = [text]
                continue

            if current_lines:
                current_lines.append(text)
            else:
                current_clause_number = None
                current_lines = [text]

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
        max_clause_chars: int,
    ) -> list[LegalChunk]:
        clause_text = clause_chunk.content
        clause_meta = clause_chunk.metadata

        if len(clause_text) <= max_clause_chars:
            return [clause_chunk]

        lines = clause_text.splitlines()

        if len(lines) <= 2:
            return [clause_chunk]

        article_heading = lines[0].strip()
        clause_heading = lines[1].strip()
        body_lines = lines[2:]

        point_chunks: list[LegalChunk] = []
        current_point_number: str | None = None
        current_lines: list[str] = []

        def flush_current_point() -> None:
            nonlocal current_point_number, current_lines

            if not current_lines:
                return

            point_text = (
                article_heading
                + "\n"
                + clause_heading
                + "\n"
                + "\n".join(current_lines).strip()
            )

            point_meta = clause_meta.copy()
            point_meta["chunk_level"] = "point"
            point_meta["point"] = (
                f"Điểm {current_point_number}"
                if current_point_number
                else None
            )

            point_chunks.append(
                LegalChunk(
                    content=point_text,
                    metadata=point_meta,
                )
            )

            current_lines = []

        for line in body_lines:
            text = line.strip()

            if not text:
                continue

            heading = self.detector.detect(text)

            if heading and heading.type == LegalHeadingType.POINT:
                flush_current_point()
                current_point_number = heading.number
                current_lines = [text]
                continue

            if current_lines:
                current_lines.append(text)
            else:
                current_point_number = None
                current_lines = [text]

        flush_current_point()

        if not point_chunks:
            return [clause_chunk]

        return point_chunks