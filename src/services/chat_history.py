"""How past turns of a chat session are shown to the model.

The backend keeps a rolling summary of the older turns of each session
(see AskRequest.history_summary and /summarize-history) and sends it with
the most recent turns verbatim. Every node that reads the conversation
builds its view through these helpers, so they all agree on what "the
recent turns" are:

    [TÓM TẮT CÁC LƯỢT TRƯỚC]   <- history_summary, when there is one
    [CÁC LƯỢT GẦN NHẤT]        <- the last few question/answer pairs
    (the current question comes after, in each prompt)
"""

import re

from src.schemas.ask import ChatRole, ChatTurn

# The "[[n]]" marker an answer carries after each sentence that uses
# document n. It points at that turn's own citation list, so in a later
# prompt it only adds noise (and tokens).
CITATION_MARKER_RE = re.compile(r"\[\[(\d+)\]\]")
# A marker removed between two words leaves a double space or a space
# before punctuation.
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.,;:!?)])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

SUMMARY_HEADER = "[TÓM TẮT CÁC LƯỢT TRƯỚC]"
# Put before an assistant turn that was a clarifying question (status
# "clarify"), so the guard and the answer model read the next user turn as
# the reply to it.
CLARIFY_LABEL = "(hỏi lại để làm rõ)"
RECENT_HEADER = "[CÁC LƯỢT GẦN NHẤT]"


def strip_citation_markers(text: str) -> str:
    text = CITATION_MARKER_RE.sub("", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def recent_pairs(history: list[ChatTurn], pairs: int) -> list[ChatTurn]:
    """The last `pairs` question/answer pairs of history, always starting
    at a user turn — a window cut by message count can start with an
    answer whose question was dropped, which reads as an answer to
    nothing. Turns before the first user turn are dropped for the same
    reason.
    """
    if pairs <= 0:
        return []
    user_indexes = [i for i, turn in enumerate(history) if turn.role == ChatRole.USER]
    if not user_indexes:
        return []
    start = user_indexes[-pairs] if len(user_indexes) >= pairs else user_indexes[0]
    return history[start:]


def format_turns(turns: list[ChatTurn], answer_char_limit: int | None = None) -> str:
    """One "role: content" line per turn, citation markers removed.
    answer_char_limit cuts each assistant answer (not the user's own
    words) for prompts that only need the gist.
    """
    lines = []
    for turn in turns:
        content = strip_citation_markers(turn.content)
        if (
            answer_char_limit is not None
            and turn.role == ChatRole.ASSISTANT
            and len(content) > answer_char_limit
        ):
            content = content[:answer_char_limit].rstrip() + "…"
        if turn.role == ChatRole.ASSISTANT and turn.status == "clarify":
            content = f"{CLARIFY_LABEL} {content}"
        lines.append(f"{turn.role.value}: {content}")
    return "\n".join(lines)


def build_history_text(summary: str | None, recent_text: str) -> str:
    """The summary (if any) first, then the recent turns. Returns just
    recent_text when there is no summary, so a session without one reads
    exactly as before. Empty when there is neither.
    """
    summary = (summary or "").strip()
    if not summary:
        return recent_text
    if not recent_text.strip():
        return f"{SUMMARY_HEADER}\n{summary}"
    return f"{SUMMARY_HEADER}\n{summary}\n\n{RECENT_HEADER}\n{recent_text}"
