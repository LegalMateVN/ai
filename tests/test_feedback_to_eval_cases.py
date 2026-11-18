"""scripts/feedback_to_eval_cases.py: 👎 rows from the backend's admin API
become draft _example(...) cases."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import feedback_to_eval_cases as script


def _items():
    return [
        {
            "id": 5,
            "rating": "down",
            "reasonCode": "outdated",
            "reason": "Luật này đã sửa",
            "requestId": "abc123",
            "question": 'Tuổi chịu "trách nhiệm" hình sự?',
            "answer": "Theo Điều 12…",
            "answerStatus": "answered",
        },
        {"id": 6, "rating": "up", "question": "x"},
    ]


def test_loads_the_api_envelope_and_keeps_only_thumbs_down(tmp_path):
    path = tmp_path / "feedback.json"
    path.write_text(json.dumps({"data": {"items": _items()}}), encoding="utf-8")
    assert [item["id"] for item in script.load_items(str(path))] == [5]


def test_draft_is_valid_python_with_reason_and_request_id():
    draft = script.draft_case(_items()[0])
    assert "request_id=abc123" in draft
    assert "Luật đã cũ, hết hiệu lực — Luật này đã sửa" in draft
    assert "TODO: rewrite the question" in draft
    # The question is quoted safely and the snippet compiles inside a list.
    compile("def _example(*a, **k): pass\n[\n" + draft + "\n]", "<draft>", "exec")
