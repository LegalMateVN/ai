"""Validity of a legal document (ai-upgrade-plan.md Phần 4, mục E).

fe-be's admin enters, per document: số hiệu, ngày ban hành, ngày hiệu lực,
ngày hết hiệu lực, tình trạng (còn hiệu lực / hết hiệu lực / hết hiệu lực
một phần) and the document that replaced it. They are copied into every
chunk's metadata (Postgres + Elasticsearch) at ingest time and can be
changed later without re-ingesting (PATCH /ingestions/documents/{id}/metadata).

Retrieval uses them to rank in-force documents first — an expired document
is down-weighted, never dropped, since a user can ask about the old law on
purpose — and the reference block given to the model says plainly when a
document is no longer in force, so the answer can say "đã hết hiệu lực
từ…, được thay bằng…".

The admin can also link a document to an older one in the store ("thay
thế" or "sửa đổi, bổ sung"): the newer document's chunks carry `replaces`
/ `amends`, the older one's `amended_by` (and `replaced_by`, set by fe-be),
each a list of document labels, rendered as their own lines.

Chunks ingested before this existed have none of these keys: they count as
in force and their reference block is unchanged.
"""

from datetime import date, datetime
from zoneinfo import ZoneInfo

STATUS_IN_FORCE = "in_force"
STATUS_EXPIRED = "expired"
STATUS_PARTIALLY_EXPIRED = "partially_expired"
VALIDITY_STATUSES = (STATUS_IN_FORCE, STATUS_EXPIRED, STATUS_PARTIALLY_EXPIRED)

# Chunk metadata keys. Same names as the API fields of IngestDocumentRequest
# / UpdateDocumentMetadataRequest (snake_case side).
VALIDITY_METADATA_KEYS = (
    "document_number",
    "issued_date",
    "effective_date",
    "expired_date",
    "validity_status",
    "replaced_by",
    "replaces",
    "amends",
    "amended_by",
)

_VIETNAM_TZ = ZoneInfo("Asia/Ho_Chi_Minh")


def today_in_vietnam() -> date:
    return datetime.now(_VIETNAM_TZ).date()


def parse_date(value: object) -> date | None:
    if not value:
        return None
    if isinstance(value, date):
        return value
    try:
        # "2024-08-01" or a full ISO timestamp — only the date part matters.
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _format_date(value: date) -> str:
    return value.strftime("%d/%m/%Y")


def effective_status(metadata: dict, today: date | None = None) -> str:
    """The document's status as of `today`. An expiry date that has passed
    counts as expired even if the admin left the status at "in force"
    (a law with a known end date expires on its own). "Partially expired"
    is kept as set: only some articles stopped applying, so the document
    as a whole stays usable."""
    status = metadata.get("validity_status") or STATUS_IN_FORCE
    if status == STATUS_PARTIALLY_EXPIRED:
        return status
    if status == STATUS_EXPIRED:
        return STATUS_EXPIRED
    expired_date = parse_date(metadata.get("expired_date"))
    if expired_date and expired_date <= (today or today_in_vietnam()):
        return STATUS_EXPIRED
    return STATUS_IN_FORCE


def is_expired(metadata: dict, today: date | None = None) -> bool:
    return effective_status(metadata, today) == STATUS_EXPIRED


def validity_lines(metadata: dict, today: date | None = None) -> list[str]:
    """Lines added to a "TÀI LIỆU n" block in the prompt. Empty for a chunk
    that has no validity data (ingested before this feature), so its block
    stays exactly as before."""
    # Which article this block amends, or that it was amended — see
    # amendment_resolver.py. With or without validity data.
    notes = [f"Sửa đổi: {item}" for item in _labels(metadata.get("amendment_notes"))]
    if not any(metadata.get(key) for key in VALIDITY_METADATA_KEYS):
        return notes

    today = today or today_in_vietnam()
    lines: list[str] = []

    facts: list[str] = []
    if metadata.get("document_number"):
        facts.append(f"số hiệu {metadata['document_number']}")
    issued = parse_date(metadata.get("issued_date"))
    if issued:
        facts.append(f"ban hành ngày {_format_date(issued)}")
    effective = parse_date(metadata.get("effective_date"))
    if effective:
        facts.append(f"có hiệu lực từ ngày {_format_date(effective)}")
    if facts:
        lines.append("Văn bản: " + ", ".join(facts))

    status = effective_status(metadata, today)
    expired = parse_date(metadata.get("expired_date"))
    replaced_by = (metadata.get("replaced_by") or "").strip()

    if status == STATUS_EXPIRED:
        note = "ĐÃ HẾT HIỆU LỰC"
        if expired:
            note += f" từ ngày {_format_date(expired)}"
        if replaced_by:
            note += f", được thay bằng {replaced_by}"
    elif status == STATUS_PARTIALLY_EXPIRED:
        note = "HẾT HIỆU LỰC MỘT PHẦN"
        if expired:
            note += f" từ ngày {_format_date(expired)}"
        if replaced_by:
            note += f", phần hết hiệu lực được thay bằng {replaced_by}"
    elif effective and effective > today:
        note = f"CHƯA CÓ HIỆU LỰC (có hiệu lực từ ngày {_format_date(effective)})"
    else:
        note = "Còn hiệu lực"
    lines.append(f"Tình trạng hiệu lực: {note}")
    lines.extend(relation_lines(metadata))
    return lines + notes


def _labels(value: object) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if item and str(item).strip()]


def relation_lines(metadata: dict) -> list[str]:
    """The links the admin made between documents of the store (fe-be
    "Liên kết văn bản cũ"), so the model can tell which document changed
    which — see system.md rule 3b."""
    lines: list[str] = []
    for key, prefix in (
        ("replaces", "Văn bản này thay thế"),
        ("amends", "Văn bản này sửa đổi, bổ sung"),
        ("amended_by", "Đã bị sửa đổi, bổ sung bởi"),
    ):
        labels = _labels(metadata.get(key))
        if labels:
            lines.append(f"{prefix}: {'; '.join(labels)}")
    return lines


def apply_validity_weights(
    hits: list[tuple[dict, float]],
    expired_factor: float,
    today: date | None = None,
) -> list[tuple[dict, float]]:
    """Multiplies the score of every expired document's chunk by
    `expired_factor` and re-sorts (stable: equal scores keep their order).
    A hit list with no expired document comes back in the same order with
    the same scores."""
    if expired_factor >= 1.0:
        return hits
    today = today or today_in_vietnam()
    weighted = [
        (
            source,
            score * expired_factor
            if is_expired(source.get("metadata") or {}, today)
            else score,
        )
        for source, score in hits
    ]
    return sorted(weighted, key=lambda hit: hit[1], reverse=True)
