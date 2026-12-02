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

    # Heading lines are told apart from body text that merely starts with
    # the same word: a PDF wraps long sentences, so lines like "Điều 110 của
    # Bộ luật này, thì bị phạt tù…", "phần hình phạt tù chưa chấp hành…" or
    # "Chương XIII, Chương XXVI, khoản 3…" are common inside an article.
    # Taking those for headings split articles at the wrong place and gave
    # chunks the wrong "Điều" (an amending law's whole body ended up under
    # "Điều 110" and "Điều 354"). So a heading keyword must be capitalised
    # (never matched case-insensitively), an article number must be followed
    # by "." or ":" ("Điều 173."), and a part/chapter/section number must end
    # the line or be followed by "." / ":" / "-" or a capitalised title.
    _HEADING_NUMBER_END = (
        r"(?:\s*$|\s*[.:\-–]\s*(?P<title_sep>.*)$|\s+(?P<title>[A-ZÀ-Ỹ].*)$)"
    )

    def _match_division(self, keywords: str, number: str, text: str):
        return re.match(
            rf"^(?:{keywords})\s+(?P<number>{number}){self._HEADING_NUMBER_END}",
            text,
        )

    @staticmethod
    def _division_title(match: re.Match) -> str | None:
        title = match.group("title_sep") or match.group("title") or ""
        return title.strip() or None

    def _detect_part(self, text: str) -> LegalHeading | None:
        match = self._match_division(
            "PHẦN|Phần|PART|Part",
            r"THỨ\s+[A-ZÀ-Ỹ]+|[Tt]hứ\s+\w+|[IVXLCDM]+|\d+",
            text,
        )
        if not match:
            return None

        return LegalHeading(
            type=LegalHeadingType.PART,
            raw_text=text,
            number=match.group("number").strip(),
            title=self._division_title(match),
        )

    def _detect_chapter(self, text: str) -> LegalHeading | None:
        match = self._match_division(
            "CHƯƠNG|Chương|CHAPTER|Chapter", r"[IVXLCDM]+|\d+", text
        )
        if not match:
            return None

        return LegalHeading(
            type=LegalHeadingType.CHAPTER,
            raw_text=text,
            number=match.group("number").strip(),
            title=self._division_title(match),
        )

    def _detect_section(self, text: str) -> LegalHeading | None:
        match = self._match_division("MỤC|Mục|SECTION|Section", r"\d+|[IVXLCDM]+", text)
        if not match:
            return None

        return LegalHeading(
            type=LegalHeadingType.SECTION,
            raw_text=text,
            number=match.group("number").strip(),
            title=self._division_title(match),
        )

    def _detect_subsection(self, text: str) -> LegalHeading | None:
        match = self._match_division(
            "TIỂU MỤC|Tiểu mục|SUBSECTION|Subsection", r"\d+|[IVXLCDM]+", text
        )
        if not match:
            return None

        return LegalHeading(
            type=LegalHeadingType.SUBSECTION,
            raw_text=text,
            number=match.group("number").strip(),
            title=self._division_title(match),
        )

    def _detect_article(self, text: str) -> LegalHeading | None:
        match = re.match(
            r"^(?:ĐIỀU|Điều|ARTICLE|Article)\s+(\d+[a-zA-Z]?)\s*[.:]\s*(.*)$",
            text,
        )
        if not match:
            return None

        return LegalHeading(
            type=LegalHeadingType.ARTICLE,
            raw_text=text,
            number=match.group(1).strip(),
            title=match.group(2).strip() or None,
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
