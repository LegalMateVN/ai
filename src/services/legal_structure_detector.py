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


@dataclass(frozen=True)
class ArticleCandidate:
    number: int
    suffix: str
    title: str | None
    strict: bool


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
        r"(?:\s*$|\s*[.:\-–]\s*(?P<title_sep>.*)$|\s+(?P<title>\S.*)$)"
    )
    # "Mục 2 Chương này", "Chương XIII Bộ luật này", "Phần I Điều 5": a
    # reference to another division, not a title. The words are capitalised
    # too, so the capital letter alone doesn't tell them from a title.
    _REFERENCE_TITLE = re.compile(
        r"^(?:Phần|Chương|Mục|Tiểu mục|Điều|Khoản)\s+(?:\d|[IVXLCDM]+\b|này|thứ)"
        r"|^(?:Bộ luật|Luật|Nghị định|Nghị quyết|Pháp lệnh|Thông tư)\s+(?:này|số|\d)"
    )

    def _match_division(self, keywords: str, number: str, text: str):
        match = re.match(
            rf"^(?:{keywords})\s+(?P<number>{number}){self._HEADING_NUMBER_END}",
            text,
        )
        if not match:
            return None
        title = match.group("title")
        # isupper(), not a "[A-ZÀ-Ỹ]" range: that range also holds the
        # lowercase accented letters ("Chương II được áp dụng…").
        if title and (not title[0].isupper() or self._REFERENCE_TITLE.match(title)):
            return None
        return match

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

    # An article heading as OCR may have written it: "Diều 234. …",
    # "Điền 155. …", "Điều 149, Tội…", "Điều 5 Giải thích từ ngữ". Too loose on its own —
    # LegalChunker only accepts one that continues the article numbering.
    _LOOSE_ARTICLE = re.compile(
        r"^[^\w“\"'‘’«]{0,4}[ĐDÐ][iíì][êềếễểệeéèẻẽẹ][un]['’\s]\s*(\d+)\s*([a-zđ])?\s*[.,:;]?\s+(.+)$"
    )

    # The same with a number OCR turned into letters: "Điều al. Đại hội của…"
    # (41) — letters that look like digits, so not "Điều này.". Only its place
    # in the sequence can say which number it was.
    _UNNUMBERED_ARTICLE = re.compile(
        r"^[^\w“\"'‘’«]{0,4}[ĐDÐ][iíì][êềếễểệeéèẻẽẹ][un]['’\s]\s*(?=\d*[a-zA-Z])([\daloiszbgqALOISZBGQ]{1,3})\s*[.,:]\s+(.+)$"
    )

    def unnumbered_article_title(self, line: str) -> str | None:
        """The title of a line that looks like an article heading whose
        number can't be read; None otherwise."""
        match = self._UNNUMBERED_ARTICLE.match(line.strip())
        if not match:
            return None
        title = match.group(2)
        if not title[0].isupper() or self._REFERENCE_TITLE.match(title):
            return None
        return title

    def article_candidate(self, line: str) -> ArticleCandidate | None:
        """The article this line may start, or None. `strict`: written
        exactly as a heading ("Điều 12." / "Điều 12: …")."""
        text = line.strip()
        heading = self._detect_article(text)
        if heading:
            number = re.match(r"(\d+)([a-zA-Z]?)", heading.number)
            return ArticleCandidate(
                number=int(number.group(1)),
                suffix=number.group(2),
                title=heading.title,
                strict=True,
            )
        match = self._LOOSE_ARTICLE.match(text)
        if not match:
            return None
        title = match.group(3)
        if not title[0].isupper() or self._REFERENCE_TITLE.match(title):
            return None
        return ArticleCandidate(
            number=int(match.group(1)),
            suffix=match.group(2) or "",
            title=title,
            strict=False,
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
