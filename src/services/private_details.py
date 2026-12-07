"""Takes a user's private details out of a web query about an attachment.

The query is written by the model from the file, and the prompt
(intent_guard/guard.md, "web_query_vi") asks for its legal topic only. This is
the net under it: numbers of an identity paper, account, phone, date or amount,
e-mail addresses, house numbers, and the names the file itself spells out. Law
names and article numbers stay.

- A person's name (starting with a Vietnamese surname) is found however it is
  written, and taken out whatever its case: contracts write it in capitals,
  the model does not.
- Any other run of capitalised words (a street, a company) is only taken out
  as it is written in the file, so that a heading ("Căn Hộ Chung Cư") doesn't
  take the topic out of the query.

A question about a public case (news in the attachment, see
AskService._event_request) keeps the names the guard gave a PUBLIC_ROLES role;
every other name in the query is taken out, an image's included. A name with
any other role (a victim's, the user's own) is taken out of every query,
whoever typed it.

Limits: an image has no text to compare names with, so any person's name in its
query is taken out, but one with no common surname is only as the guard lists
it; a name the user types in the question is not a text
file's and is not looked for, unless the guard gave it a role.
"""

from datetime import date
import re
import unicodedata

from src.services.attachment_service import ResolvedAttachment

# Roles of intent_guard/guard.md's "event_names".
PUBLIC_ROLES = frozenset({"ten_vu", "bi_can_bi_cao", "quan_chuc", "nguoi_dung_neu"})
_PROTECTED_ROLES = frozenset(
    {"bi_hai", "nhan_chung", "duoi_18", "nguoi_than", "chinh_nguoi_hoi"}
)

_EMAIL = re.compile(r"\S+@\S+\.\S+")
_DATE = re.compile(r"\b\d{1,2}\s*[/.-]\s*\d{1,2}\s*[/.-]\s*\d{2,4}\b")
# Seven or more digits, however they are grouped: an amount, a phone, an
# account, an identity paper. A law's number ("12/2017/QH14") has fewer.
_LONG_NUMBER = re.compile(r"(?<![\w/])\d(?:[\d.,\s]*\d){6,}(?!\w*/)")
_MONEY = re.compile(
    r"\b\d[\d.,]*\s*(?:triệu|tỷ|tỉ|nghìn|ngàn|đồng|vnđ|vnd|usd)\b(?:\s*(?:đồng|vnđ|vnd))?",
    re.IGNORECASE,
)
# "số 12 ngõ 34", "căn hộ 1203"; not "Luật số 12/2017/QH14".
_ADDRESS = re.compile(
    r"\b(?:số(?:\s+nhà)?|nhà\s+số|ngõ|ngách|hẻm|kiệt|tổ|thôn|lô|phòng|căn\s+hộ)"
    r"\s+\d+[a-z]?(?:/\d+[a-z]?)*(?![\w/])",
    re.IGNORECASE,
)

# The commonest Vietnamese surnames (nearly all of the population).
_SURNAMES = frozenset(
    unicodedata.normalize("NFC", name)
    for name in (
        "nguyễn trần lê phạm huỳnh hoàng phan vũ võ đặng bùi đỗ hồ ngô dương lý đinh "
        "trịnh mai đoàn lưu tô hà cao tạ thái châu lâm vương quách kiều tăng la từ trương "
        "lương đào tống chu nghiêm phùng văn thạch quan triệu khổng đàm bạch doãn cù"
    ).split()
)
# Words after a surname that make a common word of it: "hồ sơ", "vũ khí".
_NOT_A_NAME = frozenset(
    {
        "sơ", "ý", "trữ", "khí", "trường", "do", "ốc", "tầng", "ngày", "xe", "tính",
        "dân", "bản", "hành", "lao", "đồng", "quốc", "trì", "hợp", "thuận", "việt",
        "điện", "nội", "cao", "thương", "khác", "sinh", "định", "phong", "sau", "cách",
    }
)
# Right before a name, says it is a victim's, a child's or a relative's
# ("bé Nguyễn Thị A"), whatever role the model gave it.
_RELATION = re.compile(
    r"(?:^|\W)(?:em\s+bé|bé|cháu|em|con|nạn\s+nhân|bị\s+hại|người\s+bị\s+hại|"
    r"(?:tôi|mình)\s+(?:là|tên)(?:\s+\w+){0,3}|tên\s+(?:của\s+)?(?:tôi|mình)|"
    r"nhân\s+chứng|vợ|chồng|mẹ|cha|bố|ba|anh\s+trai|chị\s+gái|em\s+trai|em\s+gái)"
    r"(?:\s+(?:gái|trai|là|tên))*\s*[:,]?\s*$",
    re.IGNORECASE,
)
# Right after a name, says the same ("Trương Thị Mây mất tích").
_SUFFERED = re.compile(
    r"^\s*[,(]?\s*(?:\d+\s+tuổi|mất\s+tích|tử\s+vong|thiệt\s+mạng|qua\s+đời|"
    r"(?:đã\s+)?bị\s+(?:lừa|giết|sát\s+hại|hại|xâm\s+hại|hiếp|đánh|bạo\s+hành|"
    r"bắt\s+cóc|cướp|hành\s+hung|đe\s+dọa|cưỡng|mua\s+bán))",
    re.IGNORECASE,
)
# Words that start a legal term, not a place's or company's name.
_LEGAL_START = frozenset(
    {
        "luật", "bộ", "nghị", "thông", "hiến", "pháp", "điều", "khoản", "điểm", "quyết",
        "tòa", "toà", "ủy", "uỷ", "ban", "viện", "công", "việt", "hợp", "quốc", "chính",
        "sở", "bên",
    }
)


# "CÔNG TY TNHH SAO MAI": what is left is the company's own name.
_COMPANY_WORDS = frozenset({"công", "ty", "tnhh", "cp", "cổ", "phần", "mtv", "doanh", "nghiệp"})


def _capitalised(word: str) -> bool:
    return word[:1].isupper() and (len(word) == 1 or word[1:].islower() or word.isupper())


def _runs(text: str) -> list[list[str]]:
    """Capitalised words in a row ("Nguyễn Văn A", "TRẦN THỊ B");
    punctuation and line ends end a run."""
    runs: list[list[str]] = []
    for segment in re.split(r"[^\w\s]|[\r\n]", unicodedata.normalize("NFC", text)):
        run: list[str] = []
        for word in [*segment.split(), ""]:
            if word and not word.isdigit() and _capitalised(word):
                run.append(word)
                continue
            if len(run) >= 2:
                runs.append(run)
            run = []
    return runs


def _names_in(text: str) -> tuple[set[str], set[str]]:
    """(names taken out whatever their case: people's and companies',
    other capitalised names) of `text`."""
    people: set[str] = set()
    others: set[str] = set()
    for run in _runs(text):
        for start, word in enumerate(run):
            if word.lower() not in _SURNAMES or start + 1 >= len(run):
                continue
            if run[start + 1].lower() in _NOT_A_NAME:
                continue
            # Every length a name can have: the run may go on into another
            # word ("Trần Thị Bình Bên A").
            for end in range(start + 2, min(start + 5, len(run) + 1)):
                people.add(" ".join(run[start:end]))
        rest = list(run)
        while rest and rest[0].lower() in _COMPANY_WORDS:
            rest.pop(0)
        if len(rest) < len(run) and len(rest) >= 2:
            people.add(" ".join(rest))
        if run[0].lower() not in _LEGAL_START and not all(w.isupper() for w in run):
            others.add(" ".join(run))
    return people, others


# What the asker says of themselves when only asking.
_REQUEST = re.compile(
    r"(?<!\w)(?:cho|giúp|giùm|hộ|kể|báo|nói)\s+(?:cho\s+)?(?:tôi|mình|tui|tớ)(?!\w)|"
    r"(?<!\w)(?:tôi|mình|tui|tớ)\s+(?:muốn|hỏi|cần|tìm|xin|nhờ|nghe|đọc|đang\s+(?:hỏi|tìm))(?!\w)",
    re.IGNORECASE,
)
_OWN = re.compile(r"(?<!\w)(?:tôi|mình|tui|tớ|tao)(?!\w)", re.IGNORECASE)
# Someone's relative, a victim, a witness or a child is being talked about.
_PRIVATE_PERSON = re.compile(
    r"(?<!\w)(?:con\s+(?:gái|trai|ruột|nuôi|riêng|dâu|rể|của)|cháu|bé|em\s+(?:gái|trai|bé)|"
    r"(?:anh|chị|em)\s+(?:ruột|họ|rể|dâu)|(?:ông|bà)\s+(?:nội|ngoại)|hàng\s+xóm|"
    r"người\s+(?:yêu|thân|quen|nhà|tình|làm\s+chứng)|bạn\s+(?:gái|trai|thân|học|cùng)|"
    r"họ\s+hàng|vợ|chồng|mẹ|cha|(?<!công\s)bố|nạn\s+nhân|bị\s+hại|nhân\s+chứng|"
    r"học\s+sinh|trẻ\s+em|thiếu\s+niên|lớp\s+\d|(?:\d|1[0-7])\s+tuổi)(?!\w)",
    re.IGNORECASE,
)


# The same, typed without diacritics ("con gai toi"): only read so when the
# turn has none at all, "toi" may then be "tội" too, which only costs a search.
_REQUEST_BARE = re.compile(
    r"\b(?:cho|giup|gium|ho|ke|bao|noi)\s+(?:cho\s+)?(?:toi|minh|tui|to)\b|"
    r"\b(?:toi|minh|tui|to)\s+(?:muon|hoi|can|tim|xin|nho|nghe|doc|dang\s+(?:hoi|tim))\b"
)
_OWN_BARE = re.compile(r"\b(?:toi|minh|tui|tao)\b")
_PRIVATE_PERSON_BARE = re.compile(
    r"\b(?:con\s+(?:gai|trai|ruot|nuoi|rieng|dau|re|cua)|chau|be|em\s+(?:gai|trai|be)|"
    r"(?:anh|chi|em)\s+(?:ruot|ho|re|dau)|(?:ong|ba)\s+(?:noi|ngoai)|hang\s+xom|"
    r"nguoi\s+(?:yeu|than|quen|nha|tinh|lam\s+chung)|ban\s+(?:gai|trai|than|hoc|cung)|"
    r"ho\s+hang|vo|chong|me|cha|bo|nan\s+nhan|bi\s+hai|nhan\s+chung|hoc\s+sinh|"
    r"tre\s+em|thieu\s+nien|lop\s+\d|(?:\d|1[0-7])\s+tuoi)\b"
)
# And in English.
_REQUEST_EN = re.compile(
    r"\b(?:tell|give|show|help|find|send)\s+me\b|"
    r"\bi(?:'m|\s+am)?\s+(?:want|need|would\s+like|looking|asking|ask)\b",
    re.IGNORECASE,
)
_PRIVATE_EN = re.compile(
    r"\b(?:my|our|mine|me|myself|i|i'm|i\s+am|daughter|son|child|kid|wife|husband|"
    r"mother|father|mom|mum|dad|brother|sister|cousin|neighbou?r|boyfriend|girlfriend|"
    r"partner|relative|victim|witness|student|pupil|grade\s+\d|minor|"
    r"(?:\d|1[0-7])[\s-]+years?[\s-]+old)\b",
    re.IGNORECASE,
)
# A birth year or a short age ("sinh năm 2015", "SN 2012", "born in 2010",
# "15t"), read on bare_text.
_BIRTH_YEAR = re.compile(
    r"\b(?:(?:nam|ngay|thang)\s+sinh|sinh|sn|born|birth|dob)"
    r"(?:\s+(?:nam|ngay|thang|in|on|year|of))*(?:\s+\d{1,2}){0,2}\s+((?:19|20)\d\d)\b"
)
_SHORT_AGE = re.compile(r"\b(\d{1,2})\s?t\b")
# Between the user's turns in `typed`.
TURN_BREAK = "\x1e"


def _is_minor(text: str) -> bool:
    """A birth year or an age in `text` says someone under 18 (counted wide:
    up to 18 years back)."""
    bare = bare_text(text)
    this_year = date.today().year
    return any(
        this_year - int(year) <= 18 for year in _BIRTH_YEAR.findall(bare)
    ) or any(int(age) < 18 for age in _SHORT_AGE.findall(bare))


def _is_private_person(name: str, typed: str) -> bool:
    """Whether the user's turns say the asker, one of their own, a victim, a
    witness or a child is concerned, so that a name the user typed may be
    one of theirs. Every turn counts, not only the one with the name: the
    first may say "my daughter" and the next give her name. Wide on purpose:
    wrongly so only costs a search."""
    for turn in typed.split(TURN_BREAK):
        rest = _without_name(turn, name)
        if _is_minor(rest):
            return True
        if _PRIVATE_EN.search(_REQUEST_EN.sub(" ", rest)):
            return True
        if _OWN.search(_REQUEST.sub(" ", rest)) or _PRIVATE_PERSON.search(rest):
            return True
        if not any(unicodedata.combining(char) or char in "đĐ" for char in unicodedata.normalize("NFD", turn)):
            bare = _REQUEST_BARE.sub(" ", bare_text(_REQUEST_EN.sub(" ", rest)))
            if _OWN_BARE.search(bare) or _PRIVATE_PERSON_BARE.search(bare):
                return True
    return False


def _is_relation(name: str, *texts: str) -> bool:
    return any(
        _RELATION.search(text[: match.start()]) or _SUFFERED.search(text[match.end() :])
        for text in texts
        for match in re.finditer(
            rf"(?<!\w){re.escape(name)}(?!\w)", text, flags=re.IGNORECASE
        )
    )


def _without_name(text: str, name: str) -> str:
    """Also when the model spelled it with other tones. One word alone is
    matched as it is ("Mai" is not "mại")."""
    text = _without(text, name)
    wanted = bare_text(name).split()
    if len(wanted) < 2:
        return text
    words = list(re.finditer(r"\w+", text))
    for start in range(len(words) - len(wanted), -1, -1):
        found = words[start : start + len(wanted)]
        if [bare_text(word.group()) for word in found] == wanted:
            text = text[: found[0].start()] + " " + text[found[-1].end() :]
            words = list(re.finditer(r"\w+", text))
    return text


def _is_typed(name: str, typed: str) -> bool:
    return f" {bare_text(name)} " in f" {bare_text(typed)} "


def bare_text(text: str) -> str:
    """Lowercase words without diacritics."""
    decomposed = unicodedata.normalize("NFD", text.lower()).replace("đ", "d")
    kept = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(re.findall(r"\w+", kept))


def as_typed(name: str, typed: str) -> str:
    """`name` as the user spelled it: the model sometimes gets a tone wrong
    ("Đoản" for "Đoàn"). Unchanged when the user wrote it without diacritics."""
    words = re.findall(r"\w+", unicodedata.normalize("NFC", typed))
    wanted = bare_text(name).split()
    for start in range(len(words) - len(wanted) + 1) if wanted else ():
        found = words[start : start + len(wanted)]
        spelled = " ".join(found)
        if [bare_text(word) for word in found] == wanted and bare_text(spelled) != spelled.lower():
            return spelled
    return name


_GENERIC = frozenset(
    "vu an viec su thong tin ve cua trong anh tep file hinh nay do ket qua dien bien xet xu "
    "toa tuyen khoi to bi cao can tin tuc nguoi ong ba chi em co chu be chau con la va voi "
    "gi the nao ra sao hien nay moi nhat tim tren web mang cho toi biet giup hoi dieu tra "
    "kiem phien so tham phuc noi dung chi tiet lien quan den mot nhung cac".split()
)


_NAME_ONLY = frozenset(
    "vu an viec ong ba anh chi ten la nguoi do nay trong anh bi cao can".split()
)


def is_name_only(text: str, name: str) -> bool:
    """`text` is the name and no more than a word like "vụ" or "ông"."""
    rest = f" {bare_text(text)} ".replace(f" {bare_text(name)} ", " ", 1)
    return _is_typed(name, text) and set(rest.split()) <= _NAME_ONLY


def is_generic(query: str) -> bool:
    """Nothing left to look a case up by ("thông tin về vụ án"): searching it
    would bring some other case."""
    return set(bare_text(query).split()) <= _GENERIC


def _without(text: str, name: str, *, any_case: bool = True) -> str:
    flags = re.IGNORECASE if any_case else 0
    return re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", text, flags=flags)


_BARE_SURNAMES = frozenset(
    "".join(c for c in unicodedata.normalize("NFD", name).replace("đ", "d") if not unicodedata.combining(c))
    for name in _SURNAMES
)


def reads_as_person(name: str) -> bool:
    """Two to four words, the first a common surname; compared without
    diacritics only when the name has none ("Vạn" is not "Văn")."""
    words = unicodedata.normalize("NFC", name).split()
    if not 2 <= len(words) <= 4:
        return False
    if bare_text(name) == " ".join(word.lower() for word in words):
        return words[0].lower() in _BARE_SURNAMES
    return words[0].lower() in _SURNAMES


def _checked_roles(
    text: str,
    event_names: tuple[tuple[str, str], ...],
    question: str,
    typed: str,
    bare_answer: str = "",
) -> list[tuple[str, str]]:
    """`event_names` with the roles the user's own words take back: the
    model's role is not taken on trust.

    A person's name the user typed may only be searched when it came the one
    narrow way: typed alone (`bare_answer`, is_name_only) in answer to our
    question for a name, which tells beforehand that the name will be sent
    to a search engine (responses/event_name.md). Typed anywhere else, it is
    "khac" and never leaves. Names read off the attachment are not typed."""
    names = [
        (" ".join(unicodedata.normalize("NFC", name).split()), role)
        for name, role in event_names
    ]
    turns = unicodedata.normalize("NFC", f"{typed}{TURN_BREAK}{question}")
    asked = " ".join(turns.replace(TURN_BREAK, " ").split())
    # "The user typed it" is checked, not taken from the model, and so is
    # that it is no one of theirs. A case's name the user typed that reads as
    # a person's is checked the same way: the model calls a person's name one
    # ("con gái tôi Lê Thị Hoa" as "ten_vu"). A company's ("tôi mua trái
    # phiếu của Vạn Thịnh Phát") and one read off the attachment are not.
    names = [
        (
            name,
            "khac"
            if (
                role == "nguoi_dung_neu"
                and (not _is_typed(name, asked) or _is_private_person(name, turns))
            )
            or (
                role == "ten_vu"
                and reads_as_person(name)
                and _is_typed(name, asked)
                and _is_private_person(name, turns)
            )
            else role,
        )
        for name, role in names
    ]
    names = [
        (
            name,
            "khac"
            if role in PUBLIC_ROLES
            and (role != "ten_vu" or reads_as_person(name))
            and _is_typed(name, asked)
            and not (bare_answer and is_name_only(bare_answer, name))
            else role,
        )
        for name, role in names
    ]
    return [
        (name, "bi_hai" if role != "ten_vu" and _is_relation(name, asked, text) else role)
        for name, role in names
    ]


def public_names(
    query: str,
    event_names: tuple[tuple[str, str], ...],
    question: str = "",
    typed: str = "",
    bare_answer: str = "",
) -> list[str]:
    """The names of `event_names` that may be searched with `query`, by the
    rules of scrub_private_details: a public role that the user's words do
    not take back. The caller still only keeps those left in the scrubbed
    query (event_query.build_case_query)."""
    text = " ".join(unicodedata.normalize("NFC", query).split())
    names = _checked_roles(text, event_names, question, typed, bare_answer)
    never = {name.lower() for name, role in names if role not in PUBLIC_ROLES}
    return [
        name
        for name, role in names
        if role in PUBLIC_ROLES and name.lower() not in never
    ]


def scrub_private_details(
    query: str,
    attachments: list[ResolvedAttachment],
    event_names: tuple[tuple[str, str], ...] = (),
    public_event: bool = False,
    question: str = "",
    typed: str = "",
    bare_answer: str = "",
) -> str:
    """`query` without the private details of `attachments`, and without the
    names `event_names` says must never be searched. `public_event`: the
    names with a public role stay, and no other person's. Otherwise none of
    an attachment's do, but a case named in the user's `question`."""
    text = " ".join(unicodedata.normalize("NFC", query).split())
    original = text
    names = _checked_roles(text, event_names, question, typed, bare_answer)
    # Anything that is not a known public role counts as never, so that a role
    # the model made up does not let a name through.
    # (A law or an authority the model listed anyway is no one's name.)
    never = {
        name
        for name, role in names
        if role not in PUBLIC_ROLES
        and (role in _PROTECTED_ROLES or name.split()[0].lower() not in _LEGAL_START)
    }
    for name in sorted(never, key=len, reverse=True):
        text = _without_name(text, name)
    if attachments and not public_event:
        # A private paper's names, whatever their role: a judgment or a post
        # about "a case" is someone's own. Only a case the user names stays.
        typed = unicodedata.normalize("NFC", question).lower()
        listed = {
            name
            for name, role in names
            if not (role == "ten_vu" and name.lower() in typed)
            and name.split()[0].lower() not in _LEGAL_START
        }
        if any(attachment.extracted_text is None for attachment in attachments):
            # An image has no text to find its names in: the query's go.
            listed |= _names_in(text)[0]
        for name in sorted(listed, key=len, reverse=True):
            text = _without(text, name)
    if attachments:
        for pattern in (_EMAIL, _DATE, _MONEY, _LONG_NUMBER, _ADDRESS):
            text = pattern.sub(" ", text)

    kept: list[str] = []
    if public_event:
        never_lower = {name.lower() for name in never}
        for name, role in sorted(names, key=lambda item: len(item[0]), reverse=True):
            if role not in PUBLIC_ROLES or name.lower() in never_lower:
                continue
            # Out of the way of the names below ("Tân Hoàng Minh" holds one).
            marked = re.sub(
                rf"(?<!\w){re.escape(name)}(?!\w)",
                f"\x00{len(kept)}\x00",
                text,
                flags=re.IGNORECASE,
            )
            if marked != text:
                text = marked
                kept.append(name)
        for name in sorted(_names_in(text)[0], key=len, reverse=True):
            text = _without(text, name)
    for attachment in attachments:
        people, others = _names_in(attachment.extracted_text or "")
        if not public_event:
            for name in sorted(others, key=len, reverse=True):
                text = _without(text, name, any_case=False)
        for name in sorted(people, key=len, reverse=True):
            text = _without(text, name)
    for index, name in enumerate(kept):
        text = text.replace(f"\x00{index}\x00", name)
    text = " ".join(text.split()).strip(" ,;:-")
    if text != original:
        # What was taken out is not logged.
        print("[web_search] private details taken out of the query")
    return text


def scrub_summary_details(query: str, summary: str, question: str) -> str:
    """`query` without the names and numbers that can only come from the
    conversation's `summary`, where an earlier file may be told. What the user
    typed in this `question` stays; so do amounts and dates in words ("15
    triệu"), which can decide the law that applies."""
    text = " ".join(unicodedata.normalize("NFC", query).split())
    original = text
    typed = unicodedata.normalize("NFC", question).lower()
    for pattern in (_EMAIL, _LONG_NUMBER, _ADDRESS):
        text = pattern.sub(
            lambda m: m.group() if m.group().lower() in typed else " ", text
        )
    for name in sorted(_names_in(summary)[0], key=len, reverse=True):
        if name.lower() not in typed:
            text = re.sub(
                rf"(?<!\w){re.escape(name)}(?!\w)", " ", text, flags=re.IGNORECASE
            )
    text = " ".join(text.split()).strip(" ,;:-")
    if text != original:
        print("[web_search] private details taken out of the query")
    return text
