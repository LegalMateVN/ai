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

Limits: an image has no text to compare names with (only the patterns apply),
and a name the user types in the question is not the file's and is not looked
for.
"""

import re
import unicodedata

from src.services.attachment_service import ResolvedAttachment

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


def scrub_private_details(query: str, attachments: list[ResolvedAttachment]) -> str:
    """`query` without the private details of `attachments`."""
    text = " ".join(unicodedata.normalize("NFC", query).split())
    original = text
    for pattern in (_EMAIL, _DATE, _MONEY, _LONG_NUMBER, _ADDRESS):
        text = pattern.sub(" ", text)
    for attachment in attachments:
        people, others = _names_in(attachment.extracted_text or "")
        for name in sorted(others, key=len, reverse=True):
            text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", text)
        for name in sorted(people, key=len, reverse=True):
            text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", text, flags=re.IGNORECASE)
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
