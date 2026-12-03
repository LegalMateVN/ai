"""Brings the amendments in force next to the articles the search found.

A question finds the original article ("Điều 134" of the 2015 code), hardly
ever the item of the 2017 law that rewrote it, and the answer then gave the
old penalty. After the search, for every article found this looks up the
items that amend it (chunk metadata `amends_articles`, written by
LegalChunker) in the documents the admin linked to its own ("sửa đổi, bổ
sung": `amended_by_ids` / `amends_ids`, sent by fe-be), and the other way
round, and keeps the text that applies today:

- a rewritten article ("whole") replaces the original and older amendments;
- a changed clause ("part"), added text and changed words come with the
  original, newest first;
- a repeal comes with the original, with a note: a misread article number
  must not hide an article in force;
  (checking its place in the sequence wouldn't do: "141. Bãi bỏ Điều 292"
  really does come after Điều 410);
- a law not yet in force, or without an effective date, replaces nothing.

A question that names a time before the rewriting law took effect ("tháng 3
năm 2017") gets the original too: the old text may apply (Điều 7 BLHS). A
question that doesn't, about such an act, only gets the date in the note.

Not done: an item that
changes several laws at once names none (amendment_reader.read_law) and is
only used when its document amends a single law. A later amendment of an
article that an amending law added (Điều 217a) is not linked to it.
"""

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

from src.services.amendment_reader import ADD, PHRASE, REPEAL, WHOLE, fold
from src.services.document_validity import (
    STATUS_EXPIRED,
    effective_status,
    parse_date,
    today_in_vietnam,
)

Hit = tuple[dict, float]


class AmendmentStore(Protocol):
    def find_amendments(
        self, document_ids: list[int], articles: list[str]
    ) -> list[dict]: ...

    def find_articles(
        self, document_ids: list[int], articles: list[str]
    ) -> list[dict]: ...


@dataclass
class _Base:
    """An article and the amendments of it that apply."""

    source: dict
    units: list[dict] = field(default_factory=list)  # newest first
    replaced: bool = False  # by units[...] that is "whole"
    superseded: set[str] = field(default_factory=set)  # older items' parent_id

    @property
    def metadata(self) -> dict:
        return self.source.get("metadata") or {}


def _metadata(source: dict) -> dict:
    return source.get("metadata") or {}


def _ids(value: object) -> list[int]:
    return [item for item in value if isinstance(item, int)] if isinstance(value, list) else []


def _base_key(metadata: dict) -> tuple[int, str] | None:
    document_id, article = metadata.get("document_id"), metadata.get("article")
    if document_id is None or not article:
        return None
    return int(document_id), article


def _changes(source: dict) -> list[dict]:
    value = _metadata(source).get("amendments")
    return [c for c in value if isinstance(c, dict)] if isinstance(value, list) else []


def _scopes(source: dict, article: str) -> set[str]:
    return {c.get("scope") for c in _changes(source) if c.get("article") == article}


def _law_number(value: object) -> tuple[str, str] | None:
    """("100", "2015") of "100/2015/QH13": OCR misreads the rest."""
    match = re.search(r"(\d{1,3})/(\d{4})", str(value or ""))
    return (match.group(1).lstrip("0"), match.group(2)) if match else None


def _amends_one_law(metadata: dict) -> bool:
    if len(_ids(metadata.get("amends_ids"))) == 1:
        return True
    labels = metadata.get("amends")
    if not isinstance(labels, list) or not labels:
        return False
    numbers = {_law_number(label) for label in labels}
    return len(numbers) == 1 and None not in numbers


def same_law(unit: dict, base: dict) -> bool:
    """Whether the law an amending item says it changes is `base`'s. The
    documents are linked, but an amending law often changes several laws
    and only some of its items are about this one."""
    number = _law_number(unit.get("amends_law_number"))
    if number is not None:
        base_number = _law_number(base.get("document_number"))
        if base_number is not None:
            return number == base_number
    name = " ".join(fold(str(unit.get("amends_law_name") or "")).split())
    if name:
        title = " ".join(fold(str(base.get("document_title") or "")).split())
        # "Bộ luật Hình sự" is "Bộ luật Hình sự 2015 (phần 2)", not
        # "Bộ luật Hình sự quân đội".
        return bool(
            re.search(
                rf"(?<!\w){re.escape(name)}(?=\s*(?:$|[^\w\s]|\d|(?:nam|so|phan)\b))", title
            )
        )
    if number is not None:
        return False
    return _amends_one_law(unit)


def _effective_date(metadata: dict) -> date | None:
    return parse_date(metadata.get("effective_date"))


def _applies(metadata: dict, today: date) -> bool:
    if effective_status(metadata, today) == STATUS_EXPIRED:
        return False
    effective = _effective_date(metadata)
    return effective is None or effective <= today


def _document_name(metadata: dict) -> str:
    title = str(metadata.get("document_title") or "văn bản")
    number = str(metadata.get("document_number") or "").strip()
    return f"{title} ({number})" if number and number not in title else title


def _since(metadata: dict) -> str:
    effective = _effective_date(metadata)
    return f" (có hiệu lực từ ngày {effective.strftime('%d/%m/%Y')})" if effective else ""


def _with_notes(source: dict, notes: list[str]) -> dict:
    if not notes:
        return source
    metadata = dict(_metadata(source))
    known = list(metadata.get("amendment_notes") or [])
    metadata["amendment_notes"] = known + [n for n in notes if n not in known]
    return {**source, "metadata": metadata}


def _unit_note(unit: dict, base: _Base) -> str:
    article = base.metadata["article"]
    law = _document_name(base.metadata)
    since = _since(_metadata(unit))
    scopes = _scopes(unit, article)
    if WHOLE in scopes:
        return f"{article} của {law} đã được thay toàn bộ bằng nội dung dưới đây{since}"
    if REPEAL in scopes:
        return f"{article} của {law} đã bị bãi bỏ theo nội dung dưới đây{since}"
    if ADD in scopes:
        return f"Nội dung dưới đây bổ sung {article} vào {law}{since}"
    clauses = [
        str(clause)
        for change in _changes(unit)
        if change.get("article") == article
        for clause in change.get("clauses") or []
    ]
    where = ", ".join([*dict.fromkeys(clauses), article]) if clauses else article
    verb = "sửa từ ngữ tại" if PHRASE in scopes else "sửa đổi, bổ sung"
    return f"Nội dung dưới đây {verb} {where} của {law}{since}"


def _base_note(base: _Base) -> str:
    names = dict.fromkeys(
        f"{_document_name(_metadata(unit))}{_since(_metadata(unit))}" for unit in base.units
    )
    return (
        f"{base.metadata['article']} có nội dung đã bị sửa đổi, bổ sung hoặc bãi bỏ bởi "
        f"{'; '.join(names)} — xem nội dung sửa đổi ở tài liệu của văn bản đó"
    )


# The year in a law's name or number is not when something happened: "Điều
# 134 Bộ luật Hình sự (năm) 2015", "Luật số 12/2017/QH14".
_LAW_YEAR = re.compile(
    r"\d{1,3}/\d{4}/\S+"
    r"|\b(?:luat|blhs|bltths|blds|bltds|blld|hien phap|nghi dinh|nghi quyet|thong tu|phap lenh"
    r"|quyet dinh|vbhn)\b(?:(?!\b(?:thang|ngay|vao|hoi|luc|khi|tu|truoc|sau|cuoi|dau|trong)\b)"
    r"[^,.;?!\d]){0,70}?(?:nam\s+)?(?:19|20)\d{2}\b(?:\s*,?\s*(?:sua doi|bo sung)[^\d?.;]{0,30}(?:19|20)\d{2})*"
)
_DAY = re.compile(
    r"\b(?:ngay\s+)?\d{1,2}\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*((?:19|20)\d{2})\b"
    r"|\b(?:thang\s+)?(\d{1,2})\s*(?:/|-|\s+nam\s+|,\s*nam\s+)\s*((?:19|20)\d{2})\b"
    r"|\b()((?:19|20)\d{2})\b"
)


# Nor is a date of birth: "em tôi sinh tháng 3 năm 2010, hôm qua …".
_BIRTH = re.compile(r"\b(?:sinh|sn)\b[^.;?!\d]{0,15}(?:\d{1,2}\W+(?:nam\s+|thang\s+)?){0,2}(?:19|20)\d{2}\b")


def asked_about(question: str, today: date) -> date:
    """The earliest time the question names (its first day), or today."""
    text = " ".join(fold(question).split())
    text = _BIRTH.sub(" ", _LAW_YEAR.sub(" ", text))
    found = [today]
    for match in _DAY.finditer(text):
        groups = match.groups()
        month = next((g for g in (groups[0], groups[2]) if g), "1")
        year = next(g for g in (groups[1], groups[3], groups[5]) if g)
        if 1 <= int(month) <= 12:
            found.append(date(int(year), int(month), 1))
    return min(found)


def _choose(base: _Base, candidates: list[dict], today: date, as_of: date) -> None:
    """Fills `base` with the amendments that apply, newest first. Text a
    law of after `as_of` rewrote is kept beside it."""
    article = base.metadata["article"]
    applying = [u for u in candidates if _applies(_metadata(u), today)]
    dates = sorted(
        {_effective_date(_metadata(u)) or date.min for u in applying}, reverse=True
    )
    for effective in dates:
        same_day = [
            u for u in applying if (_effective_date(_metadata(u)) or date.min) == effective
        ]
        if base.replaced:
            base.superseded.update(
                parent for u in same_day if (parent := _metadata(u).get("parent_id"))
            )
            continue
        # The rewritten text first: the same law may also change words of it.
        same_day.sort(key=lambda u: WHOLE not in _scopes(u, article))
        base.units.extend(same_day)
        rewritten = any(WHOLE in _scopes(u, article) for u in same_day)
        # Without a date it can't be told to be the one in force.
        base.replaced = rewritten and date.min < effective <= as_of
        if rewritten and effective == date.min:
            names = {_document_name(_metadata(u)) for u in same_day}
            print(
                f"[retrieve] {article} is rewritten by {', '.join(sorted(names))}, which "
                "has no effective date: the original is kept"
            )


def resolve_amendments(
    hits: list[Hit],
    store: AmendmentStore,
    max_units: int,
    max_reverse_articles: int,
    today: date | None = None,
    question: str = "",
) -> list[Hit]:
    """`hits` with the amendments that apply, and without the text they
    replaced. Unchanged when no document is linked. `max_units`: amending
    items added at most; `max_reverse_articles`: original articles looked
    up from the amending items found."""
    today = today or today_in_vietnam()
    as_of = asked_about(question, today)
    bases: dict[tuple[int, str], _Base] = {}

    for source, _ in hits:
        metadata = _metadata(source)
        key = _base_key(metadata)
        # An amending law can be amended too, so any article counts.
        if key and key not in bases and _ids(metadata.get("amended_by_ids")):
            bases[key] = _Base(source)

    # From the amending items found to the articles they change.
    reverse: dict[str, list[tuple[int, str]]] = {}  # parent_id -> base keys
    wanted: list[tuple[dict, str]] = []
    for source, _ in hits:
        metadata = _metadata(source)
        if not _ids(metadata.get("amends_ids")):
            continue
        for article in dict.fromkeys(c.get("article") for c in _changes(source)):
            if article:
                wanted.append((source, article))
    looked_up: list[str] = []
    for source, article in wanted:
        ids = _ids(_metadata(source)["amends_ids"])
        if any(a == article and i in ids for i, a in bases) or article in looked_up:
            continue
        # Words changed in a dozen articles: no telling which one matters.
        if len(_changes(source)) > max_reverse_articles:
            continue
        if len(looked_up) < max_reverse_articles:
            looked_up.append(article)
    if looked_up:
        ids = sorted({i for s, _ in wanted for i in _ids(_metadata(s)["amends_ids"])})
        for found in store.find_articles(ids, looked_up):
            key = _base_key(_metadata(found))
            if key and key not in bases and any(
                article == key[1]
                and key[0] in _ids(_metadata(source)["amends_ids"])
                and same_law(_metadata(source), _metadata(found))
                for source, article in wanted
            ):
                bases[key] = _Base(found)
    for source, article in wanted:
        metadata = _metadata(source)
        for key, base in bases.items():
            if (
                key[1] == article
                and key[0] in _ids(metadata["amends_ids"])
                and same_law(metadata, base.metadata)
            ):
                reverse.setdefault(str(metadata.get("parent_id")), []).append(key)

    if not bases:
        return hits

    amending_ids = {
        i for base in bases.values() for i in _ids(base.metadata.get("amended_by_ids"))
    }
    candidates = (
        store.find_amendments(sorted(amending_ids), sorted({a for _, a in bases}))
        if amending_ids
        else []
    )
    for (_, article), base in bases.items():
        allowed = _ids(base.metadata.get("amended_by_ids"))
        _choose(
            base,
            [
                unit
                for unit in candidates
                if _metadata(unit).get("document_id") in allowed
                and any(c.get("article") == article for c in _changes(unit))
                and same_law(_metadata(unit), base.metadata)
            ],
            today,
            as_of,
        )

    hit_parents = {_metadata(source).get("parent_id") for source, _ in hits}
    _limit(bases.values(), hit_parents, max_units)

    result: list[Hit] = []
    done: set[tuple[int, str]] = set()
    emitted: dict[str, int] = {}  # parent_id -> position in result

    def emit(source: dict, score: float, notes: list[str]) -> None:
        parent = _metadata(source).get("parent_id")
        if parent and parent in emitted:
            known, known_score = result[emitted[parent]]
            result[emitted[parent]] = (_with_notes(known, notes), known_score)
            return
        if parent:
            emitted[parent] = len(result)
        result.append((_with_notes(source, notes), score))

    def emit_base(key: tuple[int, str], source: dict | None, score: float) -> None:
        base = bases[key]
        if key in done:
            return
        done.add(key)
        if not base.replaced:
            emit(source or base.source, score, [_base_note(base)] if base.units else [])
        for unit in base.units:
            emit(unit, score, [_unit_note(unit, base)])

    for source, score in hits:
        metadata = _metadata(source)
        key = _base_key(metadata)
        is_base = key in bases and bool(bases[key].units)
        changed = reverse.get(str(metadata.get("parent_id")), [])
        parent = metadata.get("parent_id")
        # An older amendment of articles all rewritten since.
        superseded = (
            bool(changed)
            and len(changed) >= len(_changes(source))
            and all(parent in bases[k].superseded for k in changed)
        )
        if is_base and not changed:
            emit_base(key, source, score)
            continue
        if not superseded:
            if is_base:
                emit_base(key, source, score)
            else:
                emit(source, score, [])
        for changed_key in changed:
            emit_base(changed_key, None, score)
    return result


def _limit(bases, hit_parents: set, max_units: int) -> None:
    """Keeps at most `max_units` items that the search didn't find itself.
    An article whose rewritten text doesn't fit stays as it was."""
    left = max_units
    counted: set[str] = set()
    for base in bases:
        article = base.metadata["article"]
        kept: list[dict] = []
        for unit in base.units:
            parent = str(_metadata(unit).get("parent_id"))
            if parent in hit_parents or parent in counted:
                kept.append(unit)
            elif left > 0:
                left -= 1
                counted.add(parent)
                kept.append(unit)
        if base.replaced and not any(WHOLE in _scopes(u, article) for u in kept):
            base.replaced = False
            base.superseded.clear()
        base.units = kept
