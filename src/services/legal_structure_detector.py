import re
from dataclasses import dataclass
from enum import StrEnum


class LegalHeadingType(StrEnum):
    PART = "part"
    CHAPTER = "chapter"
    SECTION = "section"
    SUBSECTION = "subsection"
    ARTICLE = "article"
    CLAUSE = "clause"
    POINT = "point"


@dataclass(frozen=True)
class LegalHeading:
    type: LegalHeadingType
    raw_text: str
    number: str | None = None
    title: str | None = None


class LegalStructureDetector:
    def detect(self, line: str) -> LegalHeading | None:
        text = line.strip()

        if not text:
            return None

        heading = self._detect_part(text)
        if heading:
            return heading

        heading = self._detect_chapter(text)
        if heading:
            return heading

        heading = self._detect_section(text)
        if heading:
            return heading

        heading = self._detect_subsection(text)
        if heading:
            return heading

        heading = self._detect_article(text)
        if heading:
            return heading

        heading = self._detect_clause(text)
        if heading:
            return heading

        heading = self._detect_point(text)
        if heading:
            return heading

        return None

    def _detect_part(self, text: str) -> LegalHeading | None:
        match = re.match(
            r"^(PHẦN|PART)\s+(.+)$",
            text,
            re.IGNORECASE,
        )
        if not match:
            return None

        return LegalHeading(
            type=LegalHeadingType.PART,
            raw_text=text,
            number=match.group(2).strip(),
        )

    def _detect_chapter(self, text: str) -> LegalHeading | None:
        match = re.match(
            r"^(CHƯƠNG|CHAPTER)\s+([IVXLCDM\d]+)\.?\s*(.*)$",
            text,
            re.IGNORECASE,
        )
        if not match:
            return None

        return LegalHeading(
            type=LegalHeadingType.CHAPTER,
            raw_text=text,
            number=match.group(2).strip(),
            title=match.group(3).strip() or None,
        )

    def _detect_section(self, text: str) -> LegalHeading | None:
        match = re.match(
            r"^(MỤC|SECTION)\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$",
            text,
            re.IGNORECASE,
        )
        if not match:
            return None

        return LegalHeading(
            type=LegalHeadingType.SECTION,
            raw_text=text,
            number=match.group(2).strip(),
            title=match.group(3).strip() or None,
        )

    def _detect_subsection(self, text: str) -> LegalHeading | None:
        match = re.match(
            r"^(TIỂU MỤC|SUBSECTION)\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$",
            text,
            re.IGNORECASE,
        )
        if not match:
            return None

        return LegalHeading(
            type=LegalHeadingType.SUBSECTION,
            raw_text=text,
            number=match.group(2).strip(),
            title=match.group(3).strip() or None,
        )

    def _detect_article(self, text: str) -> LegalHeading | None:
        match = re.match(
            r"^(ĐIỀU|ARTICLE)\s+(\d+[a-zA-Z]?)\.?\s*(.*)$",
            text,
            re.IGNORECASE,
        )
        if not match:
            return None

        return LegalHeading(
            type=LegalHeadingType.ARTICLE,
            raw_text=text,
            number=match.group(2).strip(),
            title=match.group(3).strip() or None,
        )

    def _detect_clause(self, text: str) -> LegalHeading | None:
        match = re.match(r"^(?:\(?(\d+)\)?[.)])\s+(.+)$", text)
        if not match:
            return None

        return LegalHeading(
            type=LegalHeadingType.CLAUSE,
            raw_text=text,
            number=match.group(1).strip(),
            title=match.group(2).strip() or None,
        )

    def _detect_point(self, text: str) -> LegalHeading | None:
        match = re.match(r"^([a-zA-ZđĐ])[.)]\s+(.+)$", text)
        if not match:
            return None

        return LegalHeading(
            type=LegalHeadingType.POINT,
            raw_text=text,
            number=match.group(1).strip(),
            title=match.group(2).strip() or None,
        )