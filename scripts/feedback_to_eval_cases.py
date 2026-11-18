"""Turns 👎 ratings from the chat into DRAFT eval cases for
evals/dataset.py — printed to stdout, to be edited by hand and pasted in.

The 👎 list comes from the backend's admin API (fe-be, ChatFeedbackService):
GET /admin/chat-feedback?rating=down&limit=100 with an admin token, saved
to a file. The script calls nothing itself (no backend, no Gemini, no
LangSmith).

IMPORTANT: evals/dataset.py is uploaded to LangSmith and must only hold
hand-written questions (see its docstring). A 👎 is a REAL user's
question: rewrite each draft in your own words and drop anything personal
(names, addresses, amounts, dates that identify someone) before adding it.
The drafts below are marked "TODO" for that reason, and expected_status /
expected_article / expected_answer_summary have to be filled in from what
the right answer should have been.

Each draft carries the user's reason and the AI request_id as comments; to
see how that turn ran (nodes, timings, thinking tokens):
    poetry run python scripts/print_request_trace.py <request_id>

Run:
    curl -s -H "Authorization: Bearer $ADMIN_TOKEN" \\
      "http://localhost:23000/admin/chat-feedback?rating=down&limit=100" \\
      > /tmp/feedback.json
    poetry run python scripts/feedback_to_eval_cases.py /tmp/feedback.json
"""

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

# The backend's preset reasons (FeedbackReasonCode in fe-be).
REASON_LABELS = {
    "wrong": "Sai thông tin / sai điều luật",
    "outdated": "Luật đã cũ, hết hiệu lực",
    "incomplete": "Thiếu ý, chưa trả lời hết",
    "off_topic": "Không đúng câu hỏi",
    "hard_to_read": "Khó hiểu, khó đọc",
    "other": "Khác",
}


def load_items(path: str) -> list[dict]:
    """Accepts the API envelope ({"data": {"items": [...]}}), its data part
    ({"items": [...]}) or a bare list."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "data" in payload:
        payload = payload["data"]
    if isinstance(payload, dict):
        payload = payload.get("items", [])
    return [item for item in payload if item.get("rating") == "down"]


def _comment(label: str, text: str | None, width: int = 200) -> list[str]:
    if not text:
        return []
    flat = " ".join(text.split())
    if len(flat) > width:
        flat = flat[:width] + "…"
    return [f"        # {label}: {flat}"]


def draft_case(item: dict) -> str:
    reason_parts = [
        REASON_LABELS.get(item.get("reasonCode") or "", item.get("reasonCode") or ""),
        item.get("reason") or "",
    ]
    reason = " — ".join(part for part in reason_parts if part)
    lines = [
        "        # TODO: rewrite the question in your own words, no personal data.",
        (
            f"        # 👎 feedback #{item.get('id')}, "
            f"request_id={item.get('requestId') or '-'}, "
            f"answer status={item.get('answerStatus') or '-'}"
        ),
        *_comment("Reason", reason),
        *_comment("Answer given", item.get("answer")),
        "        _example(",
        f"            {json.dumps(item.get('question') or '', ensure_ascii=False)},",
        '            expected_status="answered",  # TODO',
        '            expected_article=None,  # TODO e.g. "Điều 2"',
        "            expected_answer_summary=None,  # TODO what a good answer says",
        "        ),",
    ]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    items = load_items(argv[1])
    if not items:
        print("# No 👎 feedback in the file.")
        return 0
    print(f"# {len(items)} draft case(s) — paste into build_examples() after editing.")
    for item in items:
        print()
        print(draft_case(item))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
