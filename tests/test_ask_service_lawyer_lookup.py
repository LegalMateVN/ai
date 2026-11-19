"""Tests that a question intent_guard labels LAWYER goes to the lawyer
assistant (not the legal corpus) and that the lawyers it named reach the
caller — on the "done" event of ask_stream and on AskResponse.

Uses dummy_settings_env (see conftest.py); the guard and the lawyer
assistant are stubbed, so neither Gemini nor the backend is called.
"""

from src.schemas.ask import AskIntent, AskStatus, BookingDraft, PracticeAreaOption
from src.schemas.token_usage import TokenUsage
from src.services.ask_service import AskService
from src.services.intent_guard_service import IntentClassification
from src.services.lawyer_assistant_service import LawyerAnswer

AREAS = [PracticeAreaOption(slug="dat-dai", name="Đất đai")]
DRAFT = BookingDraft(
    lawyer_slug="tuan",
    lawyer_name="Nguyễn Minh Tuấn",
    service_id=6,
    service_name="Hỏi nhanh",
    allows_call=False,
    duration_minutes=30,
    price=280000,
    mode="scheduled",
    start_at="2026-11-05T02:00:00.000Z",
    problem_description="Hàng xóm lấn đất nhà tôi.",
)


def _service(monkeypatch) -> AskService:
    service = AskService()
    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(
        service.guard,
        "classify",
        lambda question, history_text="", attachments=None, practice_areas=None, persona=None: (
            IntentClassification(
                intent=AskIntent.LAWYER,
                is_reformat_only=False,
                is_full_history_summary=False,
                is_greeting=False,
                language="Vietnamese",
                question_vi=question,
                retrieval_query_vi=question,
                practice_area="dat-dai",
            )
        ),
    )

    def _no_retrieval(state):
        raise AssertionError("a lawyer question must not search the legal corpus")

    monkeypatch.setattr(service, "_retrieve_node", _no_retrieval)
    monkeypatch.setattr(
        service.lawyer_assistant,
        "answer",
        lambda *args, **kwargs: LawyerAnswer(
            answer="Bạn có thể liên hệ LS. Nguyễn Minh Tuấn.",
            lawyers=["tuan"],
            status=AskStatus.LAWYER_INFO.value,
            token_usage=TokenUsage(total_tokens=7),
            booking=DRAFT,
        ),
    )
    return service


def test_stream_shows_a_placeholder_then_answers_with_the_named_lawyers(
    dummy_settings_env, monkeypatch
):
    service = _service(monkeypatch)

    events = list(
        service.ask_stream("luật sư đất đai nào giỏi", [], practice_areas=AREAS)
    )

    assert events[0] == {"type": "status", "text": "Đang tìm luật sư..."}
    assert {"type": "chunk", "text": "Bạn có thể liên hệ LS. Nguyễn Minh Tuấn."} in events
    done = events[-1]
    assert done["status"] == AskStatus.LAWYER_INFO.value
    assert done["lawyers"] == ["tuan"]
    assert done["practice_area"] == "dat-dai"
    assert done["token_usage"]["total_tokens"] == 7
    assert done["booking"] == DRAFT.model_dump()


def test_ask_response_carries_the_named_lawyers(dummy_settings_env, monkeypatch):
    service = _service(monkeypatch)
    service.app = service._build_graph()

    response = service.ask("luật sư đất đai nào giỏi", [], practice_areas=AREAS)

    assert response.status == AskStatus.LAWYER_INFO
    assert response.lawyers == ["tuan"]
    assert response.booking == DRAFT
