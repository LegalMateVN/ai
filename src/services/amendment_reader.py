"""Reads what an item of an amending law changes: "22. Sửa đổi, bổ sung
Điều 134 như sau: “Điều 134. …" -> the whole of Điều 134.

Only the instruction is read ("22. Sửa đổi, bổ sung Điều 134 như sau:" and
its "a) Sửa đổi, bổ sung khoản 1 …"), never the quoted text, which names
many articles it does not change. Works on text without diacritics, because
OCR gets letters right far more often than accents. Whatever can't be read
for sure is left out: a missing link only means one more clause isn't
brought along, a wrong one would replace the law in force.
"""

import re
import unicodedata
from dataclasses import dataclass, field

# "whole": the article's new text replaces all of it. "part": some clauses,
# points or its title. "add": a new article. "repeal": no longer in force.
# "phrase": words added, replaced or removed.
WHOLE, PART, ADD, REPEAL, PHRASE = "whole", "part", "add", "repeal", "phrase"

POINT_LETTERS = "abcdđeghiklmnopqrstuvxy"

_VERB = (
    r"(?:s\w{1,4}\s+\w{1,4}[,;]?\s+b\w{1,2}\.?\s+sung|sua\s+(?:doi|ten)|b\w{1,2}\.?\s+sung|thay\s+(?:t\s+)?th"
    r"|bai\s+bo|bo\s+(?:tu|cum|dau|dieu|khoan|diem|doan|mot))"
)
# What it orders comes right after: "Sửa đổi hợp đồng xây dựng bao gồm …" is
# a clause of an ordinary law.
_MORE_VERBS = r"(?:[,;]?\s+(?:b\w{1,2}\s+sung|thay\s+th\w{0,2}|bai\s+bo)\b)*"
_TARGET = re.compile(
    rf"^{_VERB}\w{{0,2}}{_MORE_VERBS}.{{0,24}}?\b(?:d\w{{1,3}}[un]|kho\w{{1,2}}|diem|tu|tir|ten|dau"
    r"|chuong|muc|phan|phu luc)\b"
)
_REMOVE_VERB = re.compile(r"^bo\s+(?:tu|cum|dau|dieu|khoan|diem|doan|mot)")
INSTRUCTION_VERB = re.compile(rf"^{_VERB}")
_SUB_LINE = re.compile(r"^[\W_]{0,3}(\w{1,2})[).]?\s+(.+)$")
# A sub-instruction of an item whose article is known: "a) Sửa đổi …".
_SUB_IN_ITEM = re.compile(rf"^[\W_]{{0,3}}[a-z]\)\s+{_VERB}")

_AS_FOLLOWS = re.compile(r"\bnhu\s+sau\w{0,2}\W{0,3}")
_ARTICLE_WORD = r"\b[db]i?e[un]['’]?"
_NUMBER = r"[§$]?\d{1,3}[a-z]?(?![\w%/])"
_LIST_GAP = r"\s*(?:,\s*(?:va\s+)?|va\s*)\s*"
_ARTICLES = re.compile(
    rf"{_ARTICLE_WORD}\s+(?:\d°\s+)?({_NUMBER}(?:{_LIST_GAP}{_NUMBER})*)"
)
_CLAUSE_NUMBER = r"(?:\d{1,2}[a-z]?|[|l])(?![\w%/])"
_CLAUSES = re.compile(
    rf"\bkho\w{{1,2}}\s+({_CLAUSE_NUMBER}(?:{_LIST_GAP}{_CLAUSE_NUMBER})*)"
)
_POINTS = re.compile(
    rf"\bdiem\s+([a-zđ](?![\w])(?:{_LIST_GAP}[a-zđ](?![\w]))*)"
)
_TITLE = re.compile(r"\bten\s+dieu\b")
_QUOTED = re.compile(r"[“\"‘'][^”\"’“]{0,400}[”\"’]")
_PLACE = re.compile(rf"\bvao\s+(?:sau|truoc)\s+{_ARTICLE_WORD}\s+{_NUMBER}")
_PLACE_CLAUSE = re.compile(
    rf"\bvao\s+(?:sau|truoc)\s+(?:kho\w{{1,2}}\s+{_CLAUSE_NUMBER}|diem\s+[a-zđ](?!\w))"
)
_LAW = re.compile(
    r"\b(?:cua|dieu|khoan|diem)\s+(?:bo\s+luat|luat|nghi\s+dinh|nghi\s+quyet|phap\s+lenh|thong\s+tu|quyet\s+dinh)\b(?!\s+nay)"
)
_LAW_NAME_END = re.compile(r"\s+so\b|\s+da\s+duoc|\s+nhu\s+sau|[:;.“\"]|\s+\d{1,3}/\d{4}|$")
_LAW_NUMBER = re.compile(r"\b(\d{1,3}/\d{4}/[^\s,;:.]+)")


def fold(text: str) -> str:
    """Lowercase without diacritics, one character for one (after NFC)."""
    text = unicodedata.normalize("NFC", text)
    return "".join(
        "d" if c in "đĐ" else (unicodedata.normalize("NFD", c)[0].lower() or c)
        for c in text
    )


@dataclass
class Amendment:
    article: str  # "Điều 217a"
    scope: str
    # "Khoản 2", "Điểm d Khoản 1", "Tên điều"; empty for a whole article.
    clauses: list[str] = field(default_factory=list)

    @property
    def number(self) -> int:
        return int(re.search(r"\d+", self.article).group())

    def as_metadata(self) -> dict:
        return {
            "article": self.article,
            "scope": self.scope,
            "clauses": list(self.clauses),
        }


@dataclass
class ItemReading:
    amendments: list[Amendment] = field(default_factory=list)
    # Named more than once (instruction and quoted heading, or instruction
    # and sub-instruction): a misread number would not repeat.
    confirmed: bool = False


@dataclass(frozen=True)
class AmendedLaw:
    number: str | None
    name: str | None


def is_instruction(text: str) -> bool:
    """`text` (without its number) orders a change: "Sửa đổi, bổ sung …"."""
    folded = fold(text)
    return bool(_TARGET.match(folded) or _REMOVE_VERB.match(folded))


def read_law(text: str) -> AmendedLaw:
    """The law an instruction or title says it changes ("… của Luật Đặc xá
    số 30/2018/QH14 như sau"), as far as it says."""
    text = unicodedata.normalize("NFC", text)
    folded = fold(text)
    match = _LAW.search(folded)
    if not match:
        return AmendedLaw(None, None)
    end = _LAW_NAME_END.search(folded, match.end())
    words = text[match.start() : end.start()].split(None, 1)
    name = " ".join(words[1].split()) if len(words) > 1 else None
    # The first number after the name: later ones are the laws that
    # amended it before ("đã được sửa đổi … theo Luật số …").
    number = _LAW_NUMBER.search(text, match.end(), match.end() + 120)
    if re.search(r"(?:,|\bva)\s+(?:bo\s+)?luat\b", folded[match.end() : end.start()]):
        return AmendedLaw(None, None)  # several laws: can't tell which
    return AmendedLaw(number.group(1) if number else None, name)


def split_instruction(lines: list[str], limit: int = 6) -> tuple[str, str]:
    """(instruction, what follows "như sau:" on its last line). Without
    "như sau" the instruction is the whole text."""
    for index in range(min(limit, len(lines))):
        folded = fold(lines[index])
        match = _AS_FOLLOWS.search(folded)
        if match is None and index:
            # "như" / "sau:" on two lines
            if re.search(r"\bnhu\s*$", fold(lines[index - 1])):
                match = re.match(r"\s*sau\w{0,2}\W{0,3}", folded)
        if match:
            line = unicodedata.normalize("NFC", lines[index])
            # the opening quote belongs to what follows
            head = line[: match.end()].rstrip("“\"'‘’«»*")
            instruction = " ".join([*lines[:index], head])
            return instruction, line[len(head) :].strip()
    return " ".join(lines), ""


def instruction_line_count(lines: list[str], limit: int = 6) -> int | None:
    """How many lines the instruction takes; None without "như sau"."""
    for count in range(1, min(limit, len(lines)) + 1):
        if _AS_FOLLOWS.search(fold(lines[count - 1])) or (
            count > 1
            and re.search(r"\bnhu\s*$", fold(lines[count - 2]))
            and re.match(r"\s*sau", fold(lines[count - 1]))
        ):
            return count
    return None


def article_heading(line: str, number: str) -> bool:
    """`line` starts the quoted article `number`: "“Điều 250. Tội …". The
    opening quote may be lost."""
    return bool(
        re.match(
            rf"^[\W_]{{0,6}}{_ARTICLE_WORD}\W{{0,2}}\s*{re.escape(number)}\s*[.,:]\s*\S",
            fold(line),
        )
    )


def article_number(label: str) -> str:
    return label.removeprefix("Điều ")


def _numbers(text: str) -> list[str]:
    found = re.findall(r"[§$]?\d{1,3}[a-z]?", text)
    return [n.replace("§", "8").replace("$", "5") for n in found]


def _references(instruction: str) -> list[tuple[str, list[str]]]:
    """(article number, clauses) in the order the instruction names them.
    Clauses before an article are its own ("khoản 3 và khoản 4 Điều 353")."""
    folded = fold(instruction)
    tokens: list[tuple[int, str, list[str]]] = []
    for match in _ARTICLES.finditer(folded):
        tokens.append((match.start(), "article", _numbers(match.group(1))))
    for match in _CLAUSES.finditer(folded):
        numbers = re.findall(r"\d{1,2}[a-z]?|[|l]", match.group(1))
        numbers = ["1" if n in "|l" else n for n in numbers]
        tokens.append((match.start(), "clause", numbers))
    for match in _POINTS.finditer(folded):
        # From the text itself, not the folded one: điểm d is not điểm đ.
        original = unicodedata.normalize("NFC", instruction)[
            match.start(1) : match.end(1)
        ].lower()
        letters = re.findall(r"(?<!\w)[a-zđ](?!\w)", original)
        tokens.append((match.start(), "point", letters))
    for match in _TITLE.finditer(folded):
        tokens.append((match.start(), "title", []))

    references: list[tuple[str, list[str]]] = []
    clauses: list[str] = []
    points: list[str] = []
    for _, kind, values in sorted(tokens):
        if kind == "title":
            clauses.append("Tên điều")
        elif kind == "point":
            points.extend(values)
        elif kind == "clause":
            if points:
                clauses.extend(f"Điểm {p} Khoản {c}" for c in values for p in points)
                points = []
            else:
                clauses.extend(f"Khoản {c}" for c in values)
        else:
            clauses.extend(f"Điểm {p}" for p in points)
            references.extend((number, list(clauses)) for number in values)
            clauses, points = [], []
    if clauses or points:
        # No article after them: "a) Sửa đổi, bổ sung khoản 1 như sau".
        references.append(("", [*clauses, *(f"Điểm {p}" for p in points)]))
    return references


def _is_phrase(instruction: str) -> bool:
    return bool(
        re.match(
            r"^(?:thay\s+(?:t\s+)?th\w*|b\w{1,2}\.?\s+sung|bo)\s+(?:mot\s+so\s+)?(?:cum|tu|tir|dau)\b",
            fold(instruction),
        )
    )


def _body_of(instruction: str) -> str:
    """The instruction without its own number ("22. ", "a) ")."""
    folded = fold(instruction)
    match = re.match(r"^[\W_]{0,3}[^\W_]{1,3}\s?[).,]?\s+", folded)
    if match and INSTRUCTION_VERB.match(folded[match.end() :]):
        return unicodedata.normalize("NFC", instruction)[match.end() :]
    return unicodedata.normalize("NFC", instruction)


def _merge(amendments: list[Amendment]) -> list[Amendment]:
    merged: dict[str, Amendment] = {}
    for amendment in amendments:
        known = merged.get(amendment.article)
        if known is None:
            merged[amendment.article] = amendment
            continue
        if known.scope != amendment.scope:
            known.scope = PART
        known.clauses.extend(c for c in amendment.clauses if c not in known.clauses)
    return list(merged.values())


def read_item(lines: list[str]) -> ItemReading:
    """What one instruction changes. `lines`: the item, its number included."""
    # A page number between two lines reads like an article of a list.
    lines = [line for line in lines if not re.fullmatch(r"\W*\d{1,3}\W*", line)]
    if not lines:
        return ItemReading()
    instruction, rest = split_instruction(lines)
    body = _body_of(instruction)
    folded = fold(body)
    if not INSTRUCTION_VERB.match(folded):
        return ItemReading()

    if _is_phrase(body):
        return ItemReading(
            _merge(
                [
                    Amendment(f"Điều {number}", PHRASE, clauses)
                    for number, clauses in _references(_QUOTED.sub(" ", body))
                    if number
                ]
            ),
            confirmed=True,
        )

    adding = bool(re.match(r"^b\w{1,2}\.?\s+sung\b", folded))
    repealing = bool(re.match(r"^(?:bai\s+)?bo\s", folded)) and not adding
    plain = _QUOTED.sub(" ", body) if "“" in body else body
    if adding:
        plain_folded = fold(plain)
        # "Bổ sung Điều 256a vào sau Điều 256": only 256a is new.
        # "Bổ sung khoản 3a vào sau khoản 3 Điều 33": still Điều 33.
        for pattern in (_PLACE, _PLACE_CLAUSE):
            for match in reversed(list(pattern.finditer(plain_folded))):
                if pattern is _PLACE and not _ARTICLES.search(
                    plain_folded[: match.start()]
                ):
                    continue
                plain = plain[: match.start()] + plain[match.end() :]
                plain_folded = fold(plain)
    references = [(n, c) for n, c in _references(plain) if n]
    if not references:
        return ItemReading()

    if repealing:
        whole_articles = re.match(r"^(?:bai\s+)?bo\s+(?:cac\s+)?d\w{1,3}u\b", folded) or (
            folded.startswith("bai")
        )
        return ItemReading(
            _merge(
                [
                    Amendment(
                        f"Điều {n}", PART if c or not whole_articles else REPEAL, c
                    )
                    for n, c in references
                ]
            ),
            confirmed=False,
        )
    if adding:
        return ItemReading(
            _merge(
                [Amendment(f"Điều {n}", PART if c else ADD, c) for n, c in references]
            ),
            confirmed=any(
                article_heading(line, n)
                for n, _ in references
                for line in ([rest] if rest else lines[1:8])
            ),
        )

    count = instruction_line_count(lines)
    following = [rest] if rest else lines[count : count + 1] if count else []
    sub_instructions = [
        (index, line)
        for index, line in enumerate(lines[1:], start=1)
        if _SUB_IN_ITEM.match(fold(line))
    ]

    if len(references) == 1:
        number, clauses = references[0]
        quoted = bool(following) and article_heading(following[0], number)
        if not clauses and quoted and not sub_instructions:
            return ItemReading([Amendment(f"Điều {number}", WHOLE)], confirmed=True)
        confirmed = quoted
        for index, _ in sub_instructions:
            sub_text, _ = split_instruction(lines[index:], limit=3)
            for sub_number, sub_clauses in _references(_QUOTED.sub(" ", _body_of(sub_text))):
                if sub_number == number:
                    confirmed = True
                if sub_number in ("", number):
                    clauses = [*clauses, *(c for c in sub_clauses if c not in clauses)]
        return ItemReading([Amendment(f"Điều {number}", PART, clauses)], confirmed)

    # Several articles; the caller splits them by their quoted headings.
    return ItemReading(
        _merge([Amendment(f"Điều {n}", PART, c) for n, c in references]),
        confirmed=True,
    )


def names_article(text: str) -> bool:
    return any(number for number, _ in _references(_QUOTED.sub(" ", text)))


def split_articles(
    lines: list[str], amendments: list[Amendment]
) -> list[tuple[int, int]] | None:
    """Where each article of an item on several ("các điều 248, 249 và 250
    như sau") starts: (line index, offset in it), or None when one of their
    headings can't be found — the item then stays one unit."""
    count = instruction_line_count(lines)
    if count is None or len(amendments) < 2 or any(a.clauses for a in amendments):
        return None
    _, rest = split_instruction(lines)
    starts: list[tuple[int, int]] = []
    index, offset = count, 0
    if rest:
        offset = len(unicodedata.normalize("NFC", lines[count - 1])) - len(rest)
        index = count - 1
    for position, amendment in enumerate(amendments):
        number = article_number(amendment.article)
        if position == 0 and rest:
            if not article_heading(rest, number):
                return None
            starts.append((index, offset))
            index += 1
            continue
        while index < len(lines) and not article_heading(lines[index], number):
            if position == 0:
                return None  # the first one follows the instruction
            index += 1
        if index >= len(lines):
            return None
        starts.append((index, 0))
        index += 1
    return starts


def sub_items(lines: list[str]) -> list[tuple[str, int]]:
    """The lettered instructions of an item that names no article itself
    ("2. Sửa đổi một số điều của Luật Đặc xá như sau: a) …; b) …"):
    (letter, line index). Letters must go up, which tells them from the
    points of the quoted text."""
    found: list[tuple[str, int]] = []
    expected = 0
    for index, line in enumerate(lines):
        if index == 0:
            continue
        match = _SUB_LINE.match(unicodedata.normalize("NFC", line))
        if not match or not is_instruction(match.group(2)):
            continue
        if expected >= len(POINT_LETTERS):
            break
        read = match.group(1).lower()
        position = POINT_LETTERS.find(read) if len(read) == 1 else -1
        if position == -1:
            position = expected  # "8 Thay thế…", ".ø) Bỏ…": misread letter
        elif fold(read) == fold(POINT_LETTERS[expected]):
            position = expected  # d / đ
        if not expected <= position <= expected + 2:
            if line.lstrip()[:1].isalpha() and ")" in line[:6]:
                continue
            position = expected
        found.append((POINT_LETTERS[position], index))
        expected = position + 1
    return found


def drop_uncertain(readings: list[ItemReading]) -> list[int]:
    """Of the items on one law, clears the readings whose article number doesn't fit the numbering
    of the items around (an amending article goes through the law in
    order) and was read only once: OCR most likely got it wrong. Returns
    their positions."""
    dropped: list[int] = []
    last = 0
    for position, reading in enumerate(readings):
        if not reading.amendments:
            continue
        first = reading.amendments[0]
        if len(reading.amendments) > 1 or first.scope in (REPEAL, PHRASE):
            continue
        if not reading.confirmed:
            following = next(
                (
                    later.amendments[0].number
                    for later in readings[position + 1 :]
                    if later.confirmed
                    and later.amendments
                    and later.amendments[0].scope not in (REPEAL, PHRASE)
                ),
                None,
            )
            if first.number < last or (
                following is not None and first.number > following
            ):
                reading.amendments = []
                dropped.append(position)
                continue
        last = first.number
    return dropped
