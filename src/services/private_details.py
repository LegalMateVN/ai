"""Takes a user's private details out of a web query about an attachment.

The query is written by the model from the file, and the prompt
(intent_guard/guard.md, "web_query_vi") asks for its legal topic only. This is
the net under it: numbers of an identity paper, account, phone, date or amount,
e-mail addresses, and the proper names the file itself spells out. Law names
and article numbers stay. For an image there is no text to compare names with:
only the numbers and addresses are taken out."""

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


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


# Words that start a legal term, not a person's or place's name.
_LEGAL_START = {
    "luật", "bộ", "nghị", "thông", "hiến", "pháp", "điều", "khoản", "điểm", "quyết",
    "tòa", "toà", "ủy", "ban", "viện", "công", "việt", "hợp", "quốc", "chính", "sở",
}


def _names_in(text: str) -> set[str]:
    """Runs of two or more capitalised words of `text`, those that can be a
    name; punctuation and line ends end a run."""
    names: set[str] = set()
    for segment in re.split(r"[^\w\s]|[\r\n]", unicodedata.normalize("NFC", text)):
        run: list[str] = []
        for word in [*segment.split(), ""]:
            if word and word[0].isupper() and word[1:].islower():
                run.append(word)
                continue
            if len(run) >= 2 and run[0].lower() not in _LEGAL_START:
                names.add(" ".join(run))
            run = []
    return names


def scrub_private_details(query: str, attachments: list[ResolvedAttachment]) -> str:
    """`query` without the private details of `attachments`."""
    text = _normalized(query)
    for pattern in (_EMAIL, _DATE, _MONEY, _LONG_NUMBER):
        text = pattern.sub(" ", text)
    for attachment in attachments:
        for name in sorted(
            _names_in(attachment.extracted_text or ""), key=len, reverse=True
        ):
            text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", text, flags=re.IGNORECASE)
    return " ".join(text.split()).strip(" ,;:-")
