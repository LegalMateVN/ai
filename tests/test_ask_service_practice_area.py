"""Tests that the practice area intent_guard tagged reaches the caller — on
the "done" event of ask_stream and on AskResponse — so the backend can
suggest lawyers in that area when the answer is no_context (fe-be
phase2-data-model.md step 9).

Uses dummy_settings_env (see conftest.py) so it needs NO real Gemini key;
every node that would call Gemini/Elasticsearch is stubbed.
"""

from src.schemas.ask import AskIntent, AskStatus, PracticeAreaOption
from src.services.ask_service import AskService
from src.services.intent_guard_service import IntentClassification

PRACTICE_AREAS = [PracticeAreaOption(slug="dat-dai", name="Đất đai")]


def _service_with_no_retrieval_hits(monkeypatch, intent: AskIntent) -> AskService:
    service = AskService()
    seen = {}

    def _fake_classify(
        question, history_text="", attachments=None, practice_areas=None, persona=None
    ):
        seen["practice_areas"] = practice_areas
        return IntentClassification(
            intent=intent,
            is_reformat_only=False,
            is_full_history_summary=False,
            is_greeting=False,
            language="Vietnamese",
            question_vi=question,
            retrieval_query_vi=question,
            practice_area="dat-dai" if intent == AskIntent.LEGAL else None,
        )

    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(service.guard, "classify", _fake_classify)
    monkeypatch.setattr(service, "_retrieve_node", lambda state: {"citations": []})
    monkeypatch.setattr(service, "_route_retrieval", lambda state: "khong_co_du_lieu")
    monkeypatch.setattr(
        service.generator,
        "compose_response_stream",
        lambda kind, question, history_text, language, repeat_count, fallback_text, practice_area_name=None, persona="client", asker_name=None: iter(
            [fallback_text]
        ),
    )
    service.seen = seen
    return service


def test_stream_done_event_carries_practice_area_on_no_context(
    dummy_settings_env, monkeypatch
):
    service = _service_with_no_retrieval_hits(monkeypatch, AskIntent.LEGAL)

    events = list(
        service.ask_stream(
            "hàng xóm lấn đất nhà tôi", [], practice_areas=PRACTICE_AREAS
        )
    )

    done = events[-1]
    assert done["type"] == "done"
    assert done["status"] == AskStatus.NO_CONTEXT.value
    assert done["practice_area"] == "dat-dai"
    assert service.seen["practice_areas"] == PRACTICE_AREAS


def test_stream_done_event_has_no_practice_area_for_out_of_scope(
    dummy_settings_env, monkeypatch
):
    service = _service_with_no_retrieval_hits(monkeypatch, AskIntent.OUT_OF_SCOPE)

    events = list(
        service.ask_stream("hôm nay trời thế nào", [], practice_areas=PRACTICE_AREAS)
    )

    assert events[-1]["status"] == AskStatus.OUT_OF_SCOPE.value
    assert events[-1]["practice_area"] is None


def test_ask_response_carries_practice_area(dummy_settings_env, monkeypatch):
    service = _service_with_no_retrieval_hits(monkeypatch, AskIntent.LEGAL)
    # ask() goes through the compiled graph, which captured the real node
    # methods at construction — rebuild it so the stubs above are used.
    service.app = service._build_graph()

    response = service.ask(
        "hàng xóm lấn đất nhà tôi", [], practice_areas=PRACTICE_AREAS
    )

    assert response.status == AskStatus.NO_CONTEXT
    assert response.practice_area == "dat-dai"
