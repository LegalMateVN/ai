"""Builds the web query about a case out of what may leave, instead of taking
names out of the query the guard wrote: whatever is not recognised stays
home, so a name the guard did not list (an unusual surname, one typed
without diacritics, one given the wrong role) cannot get through.

A case query keeps only these, in the order they come in the guard's query:
- frame words ("vụ án", "kết quả xét xử"): what is looked for, not which case;
- legal terms ("bị phạt", "Điều 134", "Bộ luật Hình sự"): a question about the
  law that happens to tell an incident;
- offences and kinds of event (src/data/event_query/offences.txt);
- places (src/data/event_query/places.txt), with checks that they are no one's
  name ("Nguyễn Thị Hà Giang", "chị Hà Giang");
- a year, not a birth year;
- the names the caller allows (private_details.public_names: the rules of
  scrub_private_details, unchanged).

Offences, frame and legal words are matched with their case and diacritics:
the guard writes people's names capitalised, and a name typed without
diacritics matches nothing.

It is enough to search with a name, or with two of offence/event, place,
year. Outside a look-up of the case itself (event_request "search"), an
offence or event with a legal term is enough too: that is a question about
the law, and it brings no other case to tell as this one.

Limits: a person named like a listed place or offence ("Hòa Bình" written
alone, with nothing before it) still matches; details outside the lists (a
ward, "chung cư mini") are lost.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
import unicodedata

from src.services.private_details import _BARE_SURNAMES, _SURNAMES, bare_text

_DATA = Path(__file__).resolve().parent.parent / "data" / "event_query"

FRAME, PLAIN, LEGAL, ACT, PLACE, YEAR, NAME = (
    "frame", "plain", "legal", "act", "place", "year", "name"
)

_FRAME = """
vụ án|vụ việc|vụ|các vụ|kết quả xét xử|kết quả|xét xử|xét xử sơ thẩm|xét xử phúc thẩm|
sơ thẩm|phúc thẩm|giám đốc thẩm|diễn biến|diễn biến mới nhất|mới nhất|tin tức|thông tin|
khởi tố|khởi tố vụ án|bị khởi tố|truy tố|bị truy tố|tuyên án|bị tuyên án|tuyên phạt|
bản án|phiên tòa|hầu tòa|xử án|bị cáo|các bị cáo|bị can|điều tra|kết luận điều tra|
cáo trạng|bắt giữ|bị bắt|tạm giam|tội|tội danh|năm|hiện nay|đến nay|tình hình|
mức án|án phạt|kết luận|nguyên nhân|thiệt hại|số người|nạn nhân|người chết|vụ việc liên quan
"""
_LEGAL = """
Bộ luật Hình sự|Bộ luật hình sự|bộ luật hình sự|BLHS|Bộ luật Dân sự|Bộ luật dân sự|
bộ luật dân sự|BLDS|Bộ luật Lao động|Bộ luật Tố tụng hình sự|Bộ luật Tố tụng dân sự|
Luật Hôn nhân và gia đình|Luật Đất đai|Luật Trẻ em|Luật Xử lý vi phạm hành chính|
Luật Phòng, chống bạo lực gia đình|Luật Trật tự, an toàn giao thông đường bộ|
Luật Giao thông đường bộ|Luật Phòng cháy và chữa cháy|Luật Phòng cháy, chữa cháy|
theo Bộ luật Hình sự|
bị phạt|mức phạt|hình phạt|khung hình phạt|phạt tù|năm tù|tù|bao nhiêu năm tù|
tử hình|chung thân|tù chung thân|án treo|cải tạo không giam giữ|phạt tiền|xử phạt|
xử phạt hành chính|vi phạm hành chính|xử lý hình sự|
trách nhiệm hình sự|truy cứu trách nhiệm hình sự|chịu trách nhiệm hình sự|
tuổi chịu trách nhiệm hình sự|thời hiệu|thời hiệu truy cứu trách nhiệm hình sự|
bồi thường|bồi thường thiệt hại|trách nhiệm bồi thường|tỷ lệ thương tật|
tỷ lệ tổn thương cơ thể|tổn thương cơ thể|thương tật|giám định|phạm tội|
cấu thành tội phạm|tuyên bố chết|tuyên bố đã chết|tuyên bố mất tích|
tuyên bố một người đã chết|tuyên bố một người mất tích|tuyên bố là đã chết|
người chưa thành niên|chưa thành niên|phòng vệ chính đáng|
vượt quá giới hạn phòng vệ chính đáng|tố cáo|tố giác|tố giác tội phạm|trình báo|
khởi kiện|kháng cáo|hậu quả pháp lý|tình tiết tăng nặng|
tình tiết giảm nhẹ|đồng phạm|tái phạm|chuẩn bị phạm tội|phạm tội chưa đạt|
mức bồi thường|xử lý hình sự hay hành chính|có bị đi tù|đi tù|ngồi tù|
ai chịu trách nhiệm|bạo lực học đường|bạo lực gia đình
"""
# Words that say nothing of the case or the law by themselves: kept, never
# enough.
_PLAIN = """
theo luật|theo pháp luật|theo quy định|quy định|pháp luật|phạt|xử lý|bị xử lý|
xử lý thế nào|thế nào|như thế nào|ra sao|bao lâu|bao nhiêu|là gì|tội gì|có bị|
có phải|có được|bị gì|tội phạm|tuyên bố|đã chết|chết|người|người khác|thủ tục|
điều kiện|thời hạn|quyền|nghĩa vụ|trách nhiệm|yêu cầu|tòa án|cơ quan công an|
công an|hành vi|khi nào|trường hợp nào|bao nhiêu tuổi|tuổi|ở đâu|làm gì|cần làm gì|
học sinh|trẻ em|trường|trường học|nhà trường|giáo viên|người lao động|công ty|
doanh nghiệp|tài sản|tiền|đất|nhà|xe máy|ô tô|mạng|qua mạng|trên mạng|đánh người|
người đánh|người bị hại|bị hại|gây thương tích|thương tích|tỷ lệ thương tích|
phần trăm|chiếm đoạt tài sản|thiệt hại|bồi thường thế nào
"""
# Kept with the place ("quận Bình Thạnh"), lowercase but for "TP"; "thị",
# "thành" only in "thị xã", "thành phố" ("Nguyễn Thị Bình Dương" is someone).
_UNITS = frozenset({"tỉnh", "quận", "huyện", "phường", "xã", "thị xã", "thành phố", "TP", "Tp"})
# Right before a place, says it is someone ("chị Hà Giang").
_PERSON_WORDS = frozenset(
    "anh chị em ông bà cô chú bác cậu dì mợ thím dượng bé cháu con bạn cụ cố cu ả "
    "nàng chàng thằng mẹ bố cha vợ chồng tên là gọi".split()
)
_BIRTH = frozenset({"sinh", "sn", "born", "birth", "dob"})

_TONES = "̣̀́̃̉"


def _canon(word: str) -> str:
    """One spelling for the old and new tone placement ("hoà"/"hòa",
    "tuý"/"túy"), with case kept."""
    decomposed = unicodedata.normalize("NFD", word)
    moved = re.sub(rf"([oOuU])([aAeEyY])([{_TONES}])$", r"\1\3\2", decomposed)
    return unicodedata.normalize("NFC", moved)


def _words(text: str) -> list[str]:
    return [_canon(word) for word in re.findall(r"\w+", unicodedata.normalize("NFC", text))]


def _phrases(lines) -> dict[str, list[tuple[str, ...]]]:
    """Phrases by their first word, longest first."""
    index: dict[str, list[tuple[str, ...]]] = {}
    for line in lines:
        words = tuple(_words(line))
        if words:
            index.setdefault(words[0], []).append(words)
    for phrases in index.values():
        phrases.sort(key=len, reverse=True)
    return index


def _data_lines(name: str) -> list[str]:
    lines = (_DATA / name).read_text(encoding="utf-8").splitlines()
    return [line.split("#", 1)[0].strip() for line in lines if line.split("#", 1)[0].strip()]


@lru_cache(maxsize=1)
def _vocabulary() -> dict[str, dict[str, list[tuple[str, ...]]]]:
    places: dict[str, list[str]] = {"tinh": [], "moc": [], "quan": []}
    for line in _data_lines("places.txt"):
        kind, _, name = line.partition(":")
        places[kind.strip()].append(name.strip())
    return {
        FRAME: _phrases(_FRAME.replace("\n", "").split("|")),
        LEGAL: _phrases(_LEGAL.replace("\n", "").split("|")),
        PLAIN: _phrases(_PLAIN.replace("\n", "").split("|")),
        ACT: _phrases(_data_lines("offences.txt")),
        **{f"{PLACE}:{kind}": _phrases(names) for kind, names in places.items()},
    }


def _match(index: dict[str, list[tuple[str, ...]]], words: list[str], start: int) -> int:
    """Length of the longest phrase of `index` at `start`, or 0."""
    for phrase in index.get(words[start], ()):
        if tuple(words[start : start + len(phrase)]) == phrase:
            return len(phrase)
    return 0


def _capitalised(word: str) -> bool:
    return word[:1].isupper()


def _unit_before(words: list[str], start: int, joined: list[bool]) -> int:
    """How many words right before `start` name an administrative unit."""
    for length in (2, 1):
        first = start - length
        if first >= 0 and all(joined[first + 1 : start + 1]):
            if " ".join(words[first:start]) in _UNITS:
                return length
    return 0


def _marked(words: list[str], start: int, joined: list[bool]) -> bool:
    """Whether the word right before `start` says a place comes."""
    return bool(_unit_before(words, start, joined)) or (
        start > 0 and joined[start] and words[start - 1] in ("ở", "tại")
    )


def _person_before(words: list[str], start: int, joined: list[bool]) -> bool:
    """Whether the capitalised words right before `start` start with a
    surname: "Nguyễn Thị Hà Giang" is someone, "Khương Hạ Hà Nội" a ward and
    its city."""
    first = start
    while first and joined[first] and _capitalised(words[first - 1]):
        first -= 1
    if first == start or _unit_before(words, start, joined):
        return False
    return words[first].lower() in _SURNAMES or bare_text(words[first]) in _BARE_SURNAMES


def _place(
    words: list[str], start: int, vocabulary, joined: list[bool]
) -> tuple[int, int]:
    """(where the kept words start, length) of a place at `start`, or (0, 0).
    `joined[i]`: only spaces between word i - 1 and word i ("Khương Hạ, Hà
    Nội" holds two names, not one)."""
    before = words[start - 1] if start and joined[start] else ""
    marked = _marked(words, start, joined)
    if before == "quận" and re.fullmatch(r"\d{1,2}", words[start]):
        return start - 1, 2
    for kind in ("tinh", "moc", "quan"):
        length = _match(vocabulary[f"{PLACE}:{kind}"], words, start)
        if not length:
            continue
        end = start + length
        after = words[end] if end < len(words) and joined[end] else ""
        if kind != "tinh" and not marked:
            continue
        if not marked and (
            _person_before(words, start, joined) or before.lower() in _PERSON_WORDS
        ):
            continue
        if _capitalised(after):
            continue
        unit = start - _unit_before(words, start, joined)
        return unit, start + length - unit
    return 0, 0


def _year(words: list[str], start: int, raw_spans: list[tuple[int, int]], text: str) -> bool:
    if not re.fullmatch(r"(?:19|20)\d\d", words[start]):
        return False
    begin, end = raw_spans[start]
    if re.match(r"[/.-]\d", text[end : end + 2]) or re.search(r"\d[/.-]$", text[max(0, begin - 2) : begin]):
        return False
    previous = [word.lower() for word in words[max(0, start - 2) : start]]
    return not (_BIRTH & set(previous[-1:]) or (previous[-1:] in (["năm"], ["in"]) and _BIRTH & set(previous)))


def build_case_query(
    query: str, names: list[str] | tuple[str, ...] = (), *, search: bool = False
) -> str:
    """The case query made of what `query` holds of the lists above and of
    `names`, or "" when that is not enough to look a case up by."""
    text = unicodedata.normalize("NFC", query)
    found = list(re.finditer(r"\w+", text))
    words = [_canon(match.group()) for match in found]
    spans = [match.span() for match in found]
    joined = [False] + [
        not text[spans[i - 1][1] : spans[i][0]].strip() for i in range(1, len(spans))
    ]
    vocabulary = _vocabulary()
    allowed = sorted(
        {tuple(word.lower() for word in _words(name)) for name in names if _words(name)},
        key=len,
        reverse=True,
    )
    kept: list[tuple[int, int, str]] = []
    kinds: set[str] = set()
    start = 0
    while start < len(words):
        lowered = [word.lower() for word in words]
        options: list[tuple[int, int, str]] = []
        for name in allowed:
            if tuple(lowered[start : start + len(name)]) == name:
                options.append((start, len(name), NAME))
                break
        first = words if start else [words[0][:1].lower() + words[0][1:], *words[1:]]
        for kind in (ACT, LEGAL, FRAME, PLAIN):
            if length := _match(vocabulary[kind], first, start):
                options.append((start, length, kind))
        begin, length = _place(words, start, vocabulary, joined)
        if length:
            options.append((begin, length, PLACE))
        if re.fullmatch(r"(?:Điều|điều|khoản|Khoản)", words[start]) and start + 1 < len(words) and re.fullmatch(r"\d+[a-z]?", words[start + 1]):
            options.append((start, 2, LEGAL))
        if re.fullmatch(r"\d{1,3}", words[start]) and text[spans[start][1] : spans[start][1] + 1] == "%":
            options.append((start, 1, PLAIN))
        if _year(words, start, spans, text):
            options.append((start, 1, YEAR))
        if not options:
            start += 1
            continue
        begin, length, kind = max(options, key=lambda option: option[0] + option[1])
        piece_start = spans[begin][0]
        piece_end = spans[begin + length - 1][1]
        piece = text[piece_start:piece_end]
        if piece[-1:].isdigit() and text[piece_end : piece_end + 1] == "%":
            piece += "%"
        if kept and begin < kept[-1][1]:
            # A place's unit word ("quận") was kept already as a frame word.
            kept.pop()
        kept.append((begin, begin + length, piece))
        kinds.add(kind)
        start = begin + length
    content = len(kinds & {ACT, PLACE, YEAR})
    # Outside a look-up of the case: a question about the law. What is built
    # holds no name, so a legal term alone, or an offence with any word of
    # the law, is enough.
    enough = (
        NAME in kinds
        or content >= 2
        or (not search and (LEGAL in kinds or (ACT in kinds and PLAIN in kinds)))
    )
    if not enough:
        return ""
    pieces = list(dict.fromkeys(piece for _, _, piece in kept))
    return " ".join(pieces)


# Words that tell an incident, read on the user's question and the guard's
# queries: the query is then built as a case's, even when the guard did not
# see a case.
_INCIDENT = re.compile(
    r"(?<!\w)(?:mất\s+tích|bị\s+(?:đánh|giết|sát\s+hại|đâm|chém|bắt\s+cóc|xâm\s+hại|hiếp|"
    r"bạo\s+hành|hành\s+hung|cướp|lừa|ép|nhốt|bắt\s+nhốt|tạt\s+axit)|tử\s+vong|thiệt\s+mạng|"
    r"sát\s+hại|bắt\s+cóc|vụ\s+(?:án|việc))(?!\w)",
    re.IGNORECASE,
)
# "vụ" as the word for an incident ("vụ này", "vụ cháy"), not in "nghĩa vụ",
# "dịch vụ", "vụ lợi".
_VU = re.compile(r"(?<!\w)(\w+\s+)?vụ(?:\s+(\w+))?(?!\w)", re.IGNORECASE)
_NOT_VU_BEFORE = frozenset(
    "nghĩa dịch nhiệm chức công nghiệp thời mùa quân tài phục chuyên đặc thương nội "
    "ngoại y giáo thủ tạp học hải tác cục".split()
)
_NOT_VU_AFTER = frozenset("lợi mùa đông xuân hè thu trưởng phó viên".split())
_INCIDENT_BARE = re.compile(
    r"\b(?:mat\s+tich|bi\s+(?:danh|giet|sat\s+hai|dam|chem|bat\s+coc|xam\s+hai|hiep|bao\s+hanh|"
    r"hanh\s+hung)|tu\s+vong|thiet\s+mang|sat\s+hai|bat\s+coc|vu\s+(?:an|viec|nay|do))\b"
)


def _has_diacritics(text: str) -> bool:
    return any(
        unicodedata.combining(char) or char in "đĐ"
        for char in unicodedata.normalize("NFD", text)
    )


def tells_incident(*texts: str) -> bool:
    """Whether any of `texts` tells an incident: "vụ", "mất tích", "bị
    đánh"..."""
    for raw in texts:
        text = unicodedata.normalize("NFC", raw or "")
        if _INCIDENT.search(text):
            return True
        for match in _VU.finditer(text):
            before = (match.group(1) or "").strip().lower()
            after = (match.group(2) or "").lower()
            if before not in _NOT_VU_BEFORE and after not in _NOT_VU_AFTER:
                return True
        if text and not _has_diacritics(text):
            bare = " ".join(re.findall(r"\w+", text.lower()))
            if _INCIDENT_BARE.search(bare):
                return True
    return False
