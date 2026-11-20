"""Gemini's implicit cache only reuses a prompt PREFIX that is byte-for-byte
the same across requests. These tests keep the per-request parts (history,
question, current time) out of the long static instructions, so a later
prompt edit doesn't quietly put a changing value back at the top.
"""

from datetime import datetime, timezone

from src.services.intent_guard_service import GUARD_PROMPT_TEMPLATE
from tests.test_lawyer_assistant_service import AREAS, _response, _service


def test_guard_prompt_puts_history_and_question_after_the_static_rules():
    history_at = GUARD_PROMPT_TEMPLATE.index("{history_text}")
    question_at = GUARD_PROMPT_TEMPLATE.index("{question}")
    # Every static rule, the practice-area list, the per-persona labels and
    # the JSON spec come first.
    assert GUARD_PROMPT_TEMPLATE.index("{practice_areas_text}") < history_at
    assert GUARD_PROMPT_TEMPLATE.index("{staff_labels}") < history_at
    assert GUARD_PROMPT_TEMPLATE.index("Chỉ trả về JSON hợp lệ") < history_at
    assert history_at < question_at


def test_guard_prompts_of_two_sessions_share_the_static_prefix():
    def build(history: str, question: str) -> str:
        return GUARD_PROMPT_TEMPLATE.format(
            history_text=history,
            question=question,
            practice_areas_text="- a: A",
            # Same persona on both calls — these only change with the kind of
            # user asking, not from one turn to the next.
            staff_labels="",
            staff_label_option="",
        )

    first = build("(không có)", "Thử việc tối đa bao lâu?")
    second = build("Người dùng: tôi làm công ty tư nhân", "Nợ lương thì làm gì?")
    shared = 0
    while first[shared] == second[shared]:
        shared += 1
    assert shared > 0.9 * len(GUARD_PROMPT_TEMPLATE)


def test_lawyer_assistant_system_prompt_does_not_change_with_the_time(
    dummy_settings_env,
):
    service, _ = _service([_response("Chào bạn"), _response("Chào bạn")])
    for hour in (2, 9):
        service.answer(
            "có luật sư nào không",
            "",
            "Vietnamese",
            AREAS,
            4096,
            now=datetime(2026, 11, 18, hour, 5, tzinfo=timezone.utc),
        )

    first, second = service.client.models.requests
    assert first["config"].system_instruction == second["config"].system_instruction
    user_text = second["contents"][0].parts[0].text
    assert user_text.startswith("[BÂY GIỜ LÀ]\n")
    assert "16:05" in user_text  # 09:05 UTC in Vietnam time
