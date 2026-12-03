import re

from src.prompts import load_prompt

# Who is asking, as the backend read it from the signed-in account
# (AskRequest.asker_name / persona) — appended to the system prompt of the
# replies that talk to the person directly (greetings, refusals, the
# platform guide), so "tôi tên gì" gets their name and "tôi là luật sư…"
# typed from a client account doesn't unlock the lawyer guide.
ASKER_PROMPT = load_prompt("responses/asker.md")

ROLE_LABELS: dict[str, str] = {
    "client": "khách hàng",
    "lawyer": "luật sư",
    "admin": "quản trị viên",
}

# A display name is free text the user typed: kept on one line and short so
# it can't pass for a prompt section of its own.
MAX_NAME_LENGTH = 80


def clean_asker_name(name: str | None) -> str:
    collapsed = re.sub(r"\s+", " ", name or "").strip()
    return collapsed.replace('"', "'")[:MAX_NAME_LENGTH].strip()


def asker_block(name: str | None, persona: str) -> str:
    """The [NGƯỜI HỎI] block (with its leading blank line) for this asker,
    or "" when the name is unknown — an older backend, or an asker without
    an account."""
    cleaned = clean_asker_name(name)
    if not cleaned:
        return ""
    role = ROLE_LABELS.get(persona, ROLE_LABELS["client"])
    return "\n\n" + ASKER_PROMPT.format(name=cleaned, role=role)
