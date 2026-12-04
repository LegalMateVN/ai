import re
import unicodedata
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from src.schemas.ingestion import LegalChunk, ParsedDocument
from src.services.amendment_reader import (
    ADD,
    REPEAL,
    WHOLE,
    Amendment,
    AmendedLaw,
    ItemReading,
    drop_uncertain,
    fold,
    is_instruction,
    names_article,
    read_item,
    read_law,
    split_articles,
    split_instruction,
    sub_items,
)
from src.services.legal_structure_detector import (
    ArticleCandidate,
    LegalHeadingType,
    LegalStructureDetector,
)

DIVISION_TYPES = (
    LegalHeadingType.PART,
    LegalHeadingType.CHAPTER,
    LegalHeadingType.SECTION,
    LegalHeadingType.SUBSECTION,
)
# A division heading ("Chương XIV") is followed by its title, then by an
# article. Without an article this close it is body text that only looks
# like one, and must not cut the article it is in.
DIVISION_LOOKAHEAD_LINES = 8
# Text before the first article heading: a law's title page is shorter than
# this and is dropped; more means a heading was missed (a scan whose first
# page is unreadable), so the text is kept, without an article.
MAX_PREAMBLE_CHARS = 3000
UNLABELLED_CHUNK_CHARS = 1500
# No chunk is longer than this: the embedding model only reads its first
# 2048 tokens.
MAX_CHUNK_CHARS = 3500
# Less than this share of the document in its chunks is logged.
MIN_KEPT_TEXT_RATIO = 0.95

# An item of an amending article: "22. Sửa đổi, bổ sung Điều 134 như sau:".
# Matched on text without diacritics, and loosely, for OCR ("Sửa aii, bỗ
# sung", "Stra déi, bd sung").
_ITEM_NUMBER = re.compile(r"^[^a-zA-Z0-9À-ỹ“\"'‘’«]{0,3}(\d{1,3})\s?[.,]\s+(.+)$")
_AMENDING_TITLE = re.compile(
    r"^(?:s\w{1,4}\s+\w{1,4},?\s+b\w{1,2}\s+sung|sua\s+doi|b\w{1,2}\s+sung|thay\s+th|bai\s+bo|bo\s+)"
    r".*\b(?:luat|nghi dinh|nghi quyet|phap lenh|thong tu|cum tu|mot so tu)\b"
)
_AS_FOLLOWS = re.compile(r"nhu\s+sau\W*\w?\W*$")
# "Phụ lục II" alone on its line, after the last article, and its title in
# capitals: a table of the law, not a clause of its last article. "Phụ lục II
# Công ước…" and "Phụ lục IV và trình Quốc hội…" are text.
_ANNEX = re.compile(r"^phu\s+luc(?:\s+(?:[ivxlc]{1,5}|\d{1,2}))?[.:]?$")
_QUOTED_CLAUSE = re.compile(
    r"^[^\w]{0,3}(?:\d{1,2}[.,]\s+\S|[a-zđ]\)\s+(?:Sửa|Bổ|Bố|Bỗ|Thay|Bãi))"
)


@dataclass
class _AmendingUnit:
    """What the answer reads back in full: one change of an amending law."""

    parent_suffix: str  # "Khoản 18::Điều 250"
    clause: str | None
    point: str | None
    lines: list[tuple[str, int | None]]
    reading: ItemReading
    law: AmendedLaw
    # Read from an item directly under the article, so its number can be
    # checked against the items around it.
    ordered: bool = True


@dataclass(frozen=True)
class _Article:
    label: str  # "134", "217a"
    title: str | None
    # Amends other laws: its items quote the new text of whole articles.
    amending: bool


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
        parent_records: list[
            tuple[dict, list[tuple[str, int | None]], bool]
        ] = []
        current_article_lines: list[tuple[str, int | None]] = []
        current_article_metadata: dict | None = None
        current_article_amending = False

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
                (
                    current_article_metadata.copy(),
                    current_article_lines,
                    current_article_amending,
                )
            )

            current_article_lines = []
            current_article_metadata = None

        texts = [line for line, _ in tagged_lines]
        articles = self._find_articles(texts)
        divisions = self._find_divisions(texts, articles)
        annexes = self._find_annexes(texts, articles)
        annex_records: list[tuple[str, list[tuple[str, int | None]]]] = []
        preamble: list[tuple[str, int | None]] = []

        for index, (line, page_number) in enumerate(tagged_lines):
            if index in annexes:
                flush_current_article()
                annex_records.append((line, []))
            if annex_records:
                annex_records[-1][1].append((line, page_number))
                continue

            division = divisions.get(index)
            if division:
                flush_current_article()
                if division == LegalHeadingType.PART:
                    current["part"] = line
                    current["chapter"] = None
                    current["section"] = None
                    current["sub_section"] = None
                elif division == LegalHeadingType.CHAPTER:
                    current["chapter"] = line
                    current["section"] = None
                    current["sub_section"] = None
                elif division == LegalHeadingType.SECTION:
                    current["section"] = line
                    current["sub_section"] = None
                else:
                    current["sub_section"] = line
                continue

            article = articles.get(index)
            if article:
                flush_current_article()

                current["article"] = f"Điều {article.label}"
                current["article_title"] = article.title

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
                current_article_amending = article.amending

                current_article_lines = [(line, page_number)]
                continue

            if current_article_metadata:
                current_article_lines.append((line, page_number))
            elif not parent_records:
                preamble.append((line, page_number))

        flush_current_article()

        child_chunks: list[LegalChunk] = []

        if parent_records and (
            sum(len(line) for line, _ in preamble) > MAX_PREAMBLE_CHARS
        ):
            child_chunks.extend(
                self._unlabelled_chunks(
                    preamble,
                    {
                        "document_id": document_id,
                        "object_key": object_key,
                        "document_title": document_title,
                        "chunk_level": "unlabelled",
                        "source_file": source_file,
                    },
                )
            )

        for parent_metadata, parent_lines, amending in parent_records:
            if amending:
                child_chunks.extend(
                    self._split_amending_article(parent_metadata, parent_lines)
                )
            else:
                child_chunks.extend(
                    self._split_article_into_child_chunks(parent_metadata, parent_lines)
                )

        for label, lines in annex_records:
            child_chunks.extend(
                self._annex_chunks(
                    label,
                    lines,
                    {
                        "document_id": document_id,
                        "object_key": object_key,
                        "document_title": document_title,
                        "section": label,
                        "chunk_level": "unlabelled",
                        "source_file": source_file,
                    },
                )
            )

        chunks = [piece for chunk in child_chunks for piece in self._cap_length(chunk)]
        self._warn_if_text_was_lost(source_file, texts, chunks)
        return chunks

    def _find_articles(self, texts: list[str]) -> dict[int, _Article]:
        """Which lines start an article of the document itself, by line.

        Articles are numbered in sequence, which is what tells a heading
        from a line that only looks like one (a wrapped reference, the
        quoted article of an amending law) and lets a heading OCR misread
        ("Điều 149, Tội…") still be found.
        """
        candidates: dict[int, ArticleCandidate] = {}
        for index, text in enumerate(texts):
            candidate = self.detector.article_candidate(text)
            if candidate:
                candidates[index] = candidate

        # The next strict candidate with a title after each candidate.
        following: dict[int, int | None] = {}
        next_number: int | None = None
        for index in sorted(candidates, reverse=True):
            following[index] = next_number
            candidate = candidates[index]
            if candidate.strict and candidate.title:
                next_number = candidate.number

        articles: dict[int, _Article] = {}
        current: int | None = None
        amending = False

        for index in sorted(candidates):
            candidate = candidates[index]
            number = self._article_number(
                candidate,
                current,
                following[index],
                amending=amending,
                previous_line=texts[index - 1] if index else "",
                next_line=texts[index + 1] if index + 1 < len(texts) else "",
            )
            if number is None:
                continue
            current = number
            amending = self._is_amending(candidate, texts, index)
            articles[index] = _Article(
                label=f"{number}{candidate.suffix}",
                title=candidate.title,
                amending=amending,
            )

        articles.update(self._unnumbered_articles(texts, articles))
        return articles

    def _unnumbered_articles(
        self, texts: list[str], articles: dict[int, _Article]
    ) -> dict[int, _Article]:
        """Article headings whose number OCR turned into letters ("Điều al."
        between Điều 40 and Điều 42). Only where exactly one number is
        missing and exactly one such line, followed by a clause, is there."""
        found: dict[int, _Article] = {}
        ordered = sorted(articles)
        for start, end in zip(ordered, ordered[1:]):
            before, after = articles[start], articles[end]
            if before.amending or not (before.label.isdigit() and after.label.isdigit()):
                continue
            if int(after.label) != int(before.label) + 2:
                continue
            headings = [
                (index, title)
                for index in range(start + 1, end)
                if (title := self.detector.unnumbered_article_title(texts[index]))
                and any(re.match(r"1[.,]\s", t) for t in texts[index + 1 : index + 4])
            ]
            if len(headings) == 1:
                index, title = headings[0]
                found[index] = _Article(str(int(before.label) + 1), title, amending=False)
            else:
                print(
                    f"[chunker] Điều {int(before.label) + 1} is missing between "
                    f"Điều {before.label} and Điều {after.label}"
                )
        return found

    @staticmethod
    def _find_annexes(texts: list[str], articles: dict[int, _Article]) -> set[int]:
        """Lines that start an annex: after the last article, see _ANNEX."""
        if not articles:
            return set()
        found: set[int] = set()
        for index in range(max(articles) + 1, len(texts) - 1):
            if not texts[index][:1].isupper() or not _ANNEX.match(fold(texts[index])):
                continue
            letters = [c for c in texts[index + 1] if c.isalpha()]
            if len(letters) >= 8 and sum(c.isupper() for c in letters) >= 0.7 * len(letters):
                found.add(index)
        return found

    def _annex_chunks(
        self, label: str, lines: list[tuple[str, int | None]], metadata: dict
    ) -> list[LegalChunk]:
        """An annex, in blocks that each start with its label and title. It
        has no parent_id: the answer gets the block that matched, not a
        whole table."""
        title = lines[1][0] if len(lines) > 1 else ""
        heading = f"{label}. {title}".strip(". ")
        return [
            LegalChunk(
                content=f"{heading}\n{chunk.content}" if position else chunk.content,
                metadata=chunk.metadata,
            )
            for position, chunk in enumerate(self._unlabelled_chunks(lines, metadata))
        ]

    @staticmethod
    def _article_number(
        candidate: ArticleCandidate,
        current: int | None,
        following: int | None,
        *,
        amending: bool,
        previous_line: str,
        next_line: str,
    ) -> int | None:
        """The candidate's article number (corrected when OCR clearly
        misread it), or None when it isn't an article heading here."""
        number = candidate.number

        if not candidate.title and not next_line[:1].isupper():
            # "Điều 12." alone on its line: the title is on the next line.
            if not (next_line.startswith("1.") and number != current):
                return None

        if current is None:
            return number if candidate.strict else None

        if amending:
            # Inside an amending article only the law's own next article
            # counts; every other "Điều N." is quoted text whose opening
            # quote OCR may have lost.
            if number != current + 1 or _AS_FOLLOWS.search(fold(previous_line)):
                return None
            return number

        if number == current + 1:
            return number
        if not candidate.strict or not candidate.title:
            return None
        if candidate.suffix and number == current:  # Điều 217, Điều 217a
            return number
        if number == 1 and following in (2, None):  # an attached regulation
            return number
        if number > current and following == number and number == current + 2:
            return current + 1  # 424 twice: the first one is 423
        if following == current + 1:
            return None  # the numbering carries on without this line
        if following is not None and current + 1 < following <= number:
            return current + 1
        if number <= current:
            return current + 1 if following == current + 2 else None
        return number

    def _is_amending(
        self, candidate: ArticleCandidate, texts: list[str], index: int
    ) -> bool:
        title = " ".join([candidate.title or "", *texts[index + 1 : index + 3]])
        if _AMENDING_TITLE.match(fold(title)):
            return True
        return any(
            self._amending_item_number(line) is not None
            for line in texts[index + 1 : index + 7]
        )

    @staticmethod
    def _amending_item_number(line: str) -> int | None:
        match = _ITEM_NUMBER.match(line)
        if not match:
            return None
        return int(match.group(1)) if is_instruction(match.group(2)) else None

    def _find_divisions(
        self, texts: list[str], articles: dict[int, _Article]
    ) -> dict[int, LegalHeadingType]:
        """Part / chapter / section headings, by line — only those an
        article (or another division leading to one) follows closely."""
        divisions: dict[int, LegalHeadingType] = {}
        next_heading: int | None = None
        for index in range(len(texts) - 1, -1, -1):
            if index in articles:
                next_heading = index
                continue
            if (
                next_heading is None
                or next_heading - index > DIVISION_LOOKAHEAD_LINES
            ):
                continue
            heading = self.detector.detect(texts[index])
            if heading and heading.type in DIVISION_TYPES:
                divisions[index] = heading.type
                next_heading = index
        return divisions

    def _unlabelled_chunks(
        self, lines: list[tuple[str, int | None]], metadata: dict
    ) -> list[LegalChunk]:
        chunks: list[LegalChunk] = []
        block: list[tuple[str, int | None]] = []
        for line in [*lines, None]:
            size = sum(len(text) + 1 for text, _ in block)
            if block and (line is None or size + len(line[0]) > UNLABELLED_CHUNK_CHARS):
                chunks.append(
                    LegalChunk(
                        content="\n".join(text for text, _ in block),
                        metadata={**metadata, "page": block[0][1]},
                    )
                )
                block = []
            if line is not None:
                block.append(line)
        return chunks

    def _split_amending_article(
        self,
        parent_metadata: dict,
        parent_lines: list[tuple[str, int | None]],
    ) -> list[LegalChunk]:
        """An amending article, one item ("22. Sửa đổi, bổ sung Điều 134
        như sau: …") at a time. Each item has its own parent_id: it is the
        unit the answer reads back in full, not the article — "Điều 1" of
        an amending law is the whole law.
        """
        heading_line = parent_lines[0]
        items: list[tuple[int | None, list[tuple[str, int | None]]]] = []
        previous = 0
        for line in parent_lines[1:]:
            number = self._amending_item_number(line[0])
            # A quoted article may hold a line that reads like an item, so
            # the numbers must go up.
            if number is not None and number > previous:
                previous = number
                items.append((number, [line]))
            elif items:
                items[-1][1].append(line)
            else:
                items.append((None, [line]))

        if not any(number is not None for number, _ in items):
            return self._split_article_into_child_chunks(parent_metadata, parent_lines)

        # "Điều 1. Sửa đổi … của Bộ luật Hình sự số / 100/2015/QH13"
        title = [heading_line[0]]
        if items[0][0] is None:
            title.extend(line for line, _ in items[0][1][:3])
        article_law = read_law(" ".join(title))

        units: list[_AmendingUnit] = []
        for position, (number, lines) in enumerate(items):
            if number is None and sum(len(text) for text, _ in lines) < 200:
                continue  # the rest of the article's title
            units.extend(self._amending_units(number, position, lines, article_law))

        self._drop_uncertain_targets(parent_metadata, units)
        return [
            chunk
            for unit in units
            for chunk in self._amending_unit_chunks(parent_metadata, heading_line, unit)
        ]

    def _amending_units(
        self,
        number: int | None,
        position: int,
        lines: list[tuple[str, int | None]],
        article_law: AmendedLaw,
    ) -> list[_AmendingUnit]:
        clause = f"Khoản {number}" if number is not None else None
        suffix = clause or f"mục {position}"
        texts = [line for line, _ in lines]
        if clause is None:
            return [
                _AmendingUnit(suffix, None, None, lines, ItemReading(), article_law)
            ]

        # "2. Sửa đổi một số điều của Luật Đặc xá như sau: a) Sửa đổi khoản 2
        # Điều 9 …": one unit per point, each led by the instruction.
        points = sub_items(texts)
        heading = " ".join(texts[: points[0][1]]) if points else ""
        if points and not names_article(heading):
            law = self._law_of(heading, article_law)
            units: list[_AmendingUnit] = []
            for order, (letter, start) in enumerate(points):
                end = points[order + 1][1] if order + 1 < len(points) else len(lines)
                units.extend(
                    self._units_of_instruction(
                        f"{clause}::Điểm {letter}",
                        clause,
                        f"Điểm {letter}",
                        lines[start:end],
                        law,
                        lead=heading,
                        ordered=False,
                    )
                )
            return units
        law = self._law_of(split_instruction(texts)[0], article_law)
        return self._units_of_instruction(suffix, clause, None, lines, law)

    @staticmethod
    def _law_of(instruction: str, article_law: AmendedLaw) -> AmendedLaw:
        law = read_law(instruction)
        return article_law if law == AmendedLaw(None, None) else law

    @staticmethod
    def _units_of_instruction(
        suffix: str,
        clause: str,
        point: str | None,
        lines: list[tuple[str, int | None]],
        law: AmendedLaw,
        lead: str = "",
        ordered: bool = True,
    ) -> list[_AmendingUnit]:
        texts = [unicodedata.normalize("NFC", line) for line, _ in lines]
        reading = read_item(texts)

        def unit(suffix, first, rest, reading) -> _AmendingUnit:
            if lead:
                first = (f"{lead} {first[0]}", first[1])
            return _AmendingUnit(
                suffix, clause, point, [first, *rest], reading, law, ordered
            )

        starts = split_articles(texts, reading.amendments)
        if starts is None:
            return [unit(suffix, lines[0], lines[1:], reading)]

        # "18. Sửa đổi, bổ sung các điều 248, 249 … như sau:": one unit per
        # article, each led by the instruction.
        instruction, _ = split_instruction(texts)
        units: list[_AmendingUnit] = []
        for order, amendment in enumerate(reading.amendments):
            index, offset = starts[order]
            end = starts[order + 1][0] if order + 1 < len(starts) else len(lines)
            units.append(
                unit(
                    f"{suffix}::{amendment.article}",
                    (f"{instruction} {texts[index][offset:]}", lines[index][1]),
                    lines[index + 1 : end],
                    ItemReading([Amendment(amendment.article, WHOLE)], confirmed=True),
                )
            )
        return units

    @staticmethod
    def _drop_uncertain_targets(
        parent_metadata: dict, units: list[_AmendingUnit]
    ) -> None:
        ordered = [unit for unit in units if unit.ordered]
        for _, same_law in groupby(ordered, key=lambda unit: unit.law):
            drop_uncertain([unit.reading for unit in same_law])
        # Listed for whoever uploaded the law: an article wrongly read as
        # wholly replaced would hide the original.
        by_scope: dict[str, list[str]] = {WHOLE: [], REPEAL: [], ADD: []}
        for unit in units:
            for amendment in unit.reading.amendments:
                if amendment.scope in by_scope:
                    by_scope[amendment.scope].append(amendment.article)
        unknown = [
            unit.parent_suffix
            for unit in units
            if unit.clause and not unit.reading.amendments
        ]
        notes = [f"{s}: {', '.join(names)}" for s, names in by_scope.items() if names]
        if unknown:
            notes.append(f"no amended article read for {', '.join(unknown)}")
        print(
            f"[chunker] {parent_metadata['source_file']} {parent_metadata['article']}: "
            + "; ".join([f"{len(units)} amending items", *notes])
        )

    def _amending_unit_chunks(
        self,
        parent_metadata: dict,
        heading_line: tuple[str, int | None],
        unit: _AmendingUnit,
    ) -> list[LegalChunk]:
        heading = heading_line[0]
        lines = unit.lines
        base = {
            **parent_metadata,
            "parent_id": (
                f"{parent_metadata['source_file']}::{parent_metadata['article']}"
                f"::{unit.parent_suffix}"
            ),
            "clause": unit.clause,
            "point": unit.point,
        }
        if unit.reading.amendments:
            # Which articles, for the search; how, for choosing the text in
            # force. Which document that law is, the search finds out from
            # the links the admin made (they can change; this text can't).
            base["amends_articles"] = [a.article for a in unit.reading.amendments]
            base["amendments"] = [a.as_metadata() for a in unit.reading.amendments]
            base["amends_law_number"] = unit.law.number
            base["amends_law_name"] = unit.law.name

        text = "\n".join(line for line, _ in lines)
        if len(text) <= 1200:
            return [
                LegalChunk(
                    content=f"{heading}\n{text}",
                    metadata={**base, "chunk_level": "clause", "page": lines[0][1]},
                )
            ]

        # One chunk per clause of the quoted article, each led by the item
        # and the quoted article's title on one line ("22. Sửa đổi, bổ sung
        # Điều 134 như sau: “Điều 134. Tội cố ý gây thương tích…").
        first = next(
            (
                index
                for index, (line, _) in enumerate(lines[1:], start=1)
                if _QUOTED_CLAUSE.match(line)
            ),
            None,
        )
        if first is None or first > 5:
            first = 1
        item_heading = " ".join(line for line, _ in lines[:first])
        blocks: list[list[tuple[str, int | None]]] = []
        for line in lines[first:]:
            if not blocks or _QUOTED_CLAUSE.match(line[0]):
                blocks.append([line])
            else:
                blocks[-1].append(line)

        return [
            LegalChunk(
                content="\n".join(
                    [heading, item_heading, *(line for line, _ in block)]
                ),
                metadata={**base, "chunk_level": "point", "page": block[0][1]},
            )
            for block in blocks
        ]

    @staticmethod
    def _cap_length(chunk: LegalChunk) -> list[LegalChunk]:
        """The chunk, split between lines when it is over MAX_CHUNK_CHARS.
        Every piece repeats the chunk's heading lines, which is what
        AskService._merge_article_chunks expects when it puts an article
        back together."""
        if len(chunk.content) <= MAX_CHUNK_CHARS:
            return [chunk]
        lines = chunk.content.splitlines()
        level = chunk.metadata.get("chunk_level")
        header = lines[: {"point": 2, "unlabelled": 0}.get(level, 1)]
        header_size = sum(len(line) + 1 for line in header)
        pieces: list[list[str]] = [[]]
        size = header_size
        for line in lines[len(header) :]:
            if pieces[-1] and size + len(line) + 1 > MAX_CHUNK_CHARS:
                pieces.append([])
                size = header_size
            pieces[-1].append(line)
            size += len(line) + 1
        return [
            LegalChunk(content="\n".join([*header, *piece]), metadata=dict(chunk.metadata))
            for piece in pieces
        ]

    @staticmethod
    def _warn_if_text_was_lost(
        source_file: str, texts: list[str], chunks: list[LegalChunk]
    ) -> None:
        total = sum(len(text) for text in texts)
        kept_text = "\n".join(chunk.content for chunk in chunks)
        kept = sum(len(text) for text in texts if text in kept_text)
        if total and kept / total < MIN_KEPT_TEXT_RATIO:
            print(
                f"[chunker] {source_file}: only {kept / total:.0%} of the document's "
                f"text is in its {len(chunks)} chunks"
            )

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

        for text, page_number in body_lines:
            heading = self.detector.detect(text)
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

        for text, page_number in body_lines:
            heading = self.detector.detect(text)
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
