"""Tests that a question intent_guard labels GUIDE (how to use LegalMateVN)
is answered by PlatformGuideService from the hand-written guide — not the
legal corpus, not the lawyer assistant.

Uses dummy_settings_env (see conftest.py); the guard and the guide service
are stubbed, so Gemini is never called.
"""

from src.schemas.ask import AskIntent, AskStatus
from src.schemas.token_usage import TokenUsage
from src.services.ask_service import AskService
from src.services.intent_guard_service import IntentClassification
from src.services.platform_guide_service import GuideAnswer

ANSWER = "1. Mở [Ví của tôi](/wallet), bấm **Nạp tiền**."


def _service(monkeypatch) -> AskService:
    service = AskService()
    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(
        service.guard,
        "classify",
        lambda question, history_text="", attachments=None, practice_areas=None, persona=None: (
            IntentClassification(
                intent=AskIntent.GUIDE,
                is_reformat_only=False,
                is_full_history_summary=False,
                is_greeting=False,
                language="Vietnamese",
                question_vi=question,
                retrieval_query_vi=question,
            )
        ),
    )

    def _never(state):
        raise AssertionError("a how-to question must not reach this node")

    monkeypatch.setattr(service, "_retrieve_node", _never)
    monkeypatch.setattr(service, "_lawyer_lookup_node", _never)
    monkeypatch.setattr(
        service.platform_guide,
        "answer",
        lambda *args, **kwargs: GuideAnswer(
            answer=ANSWER,
            status=AskStatus.GUIDE.value,
            token_usage=TokenUsage(total_tokens=5),
        ),
    )
    return service


def test_stream_answers_from_the_guide(dummy_settings_env, monkeypatch):
    service = _service(monkeypatch)

    events = list(service.ask_stream("làm sao nạp tiền vào ví", []))

    assert {"type": "chunk", "text": ANSWER} in events
    done = events[-1]
    assert done["status"] == AskStatus.GUIDE.value
    assert done["lawyers"] == []
    assert done["booking"] is None
    assert done["token_usage"]["total_tokens"] == 5


def test_ask_response_is_the_guide_answer(dummy_settings_env, monkeypatch):
    service = _service(monkeypatch)
    service.app = service._build_graph()

    response = service.ask("làm sao nạp tiền vào ví", [])

    assert response.status == AskStatus.GUIDE
    assert response.answer == ANSWER
    assert response.citations == []
