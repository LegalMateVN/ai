"""Clarifying questions (ai-upgrade-plan.md Phần 4, F and G): the intent
guard proposes ONE short question (IntentClassification.clarify_question)
when a missing fact would change the legal conclusion; AskService asks it
instead of answering — without calling the answer model — when clarifying
is allowed this turn and sources were found. The turn gets status
"clarify", and the turn right after a clarification must answer (never two
in a row). The answer prompt itself says nothing about clarifying.

Uses dummy_settings_env (no real Gemini key); the guard, retrieval and
the answer model are stubbed.
"""

import json

from src.schemas.ask import AskIntent, AskStatus, ChatRole, ChatTurn, Citation
from src.services.ask_service import AskService
from src.services.chat_history import CLARIFY_LABEL, format_turns
from src.services.generation_service import ClarifyMode, GenerationService
from src.services.intent_guard_service import IntentClassification, IntentGuardService

_CITATION = Citation(index=1, text="Điều 1", content="Nội dung", score=1.0)
_QUESTION = "Bạn ký hợp đồng lao động xác định thời hạn hay không?"


def _service(
    monkeypatch,
    pieces: list[str],
    *,
    clarify_question: str = "",
    retrieval_query="câu hỏi",
    citations=(_CITATION,),
):
    service = AskService()
    calls: list[dict] = []

    def _fake_classify(
        question, history_text="", attachments=None, practice_areas=None, persona=None
    ):
        return IntentClassification(
            intent=AskIntent.LEGAL,
            is_reformat_only=False,
            is_full_history_summary=False,
            is_greeting=False,
            language="Vietnamese",
            question_vi=question,
            retrieval_query_vi=retrieval_query,
            clarify_question=clarify_question,
        )

    def _fake_stream(question, history_text, reference_text, *args, **kwargs):
        calls.append({"question": question, **kwargs})
        return iter(pieces)

    def _fake_generate(question, history_text, reference_text, *args, **kwargs):
        calls.append({"question": question, **kwargs})
        return "".join(pieces)

    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(service.guard, "classify", _fake_classify)
    monkeypatch.setattr(
        service,
        "_retrieve_node",
        lambda state: {
            "citations": list(citations),
            "reference_text": "TÀI LIỆU 1" if citations else "",
        },
    )
    monkeypatch.setattr(service.generator, "generate_answer_stream", _fake_stream)
    monkeypatch.setattr(service.generator, "generate_answer", _fake_generate)
    service.app = service._build_graph()
    return service, calls


def _after_clarify() -> list[ChatTurn]:
    return [
        ChatTurn(role=ChatRole.USER, content="Công ty cho tôi nghỉ việc có đúng không?"),
        ChatTurn(
            role=ChatRole.ASSISTANT,
            content=_QUESTION,
            status=AskStatus.CLARIFY.value,
        ),
    ]


def _text(events: list[dict]) -> str:
    return "".join(e["text"] for e in events if e["type"] == "chunk")


def test_stream_asks_the_guards_question_without_the_answer_model(
    dummy_settings_env, monkeypatch
):
    service, calls = _service(
        monkeypatch, ["không được gọi"], clarify_question=_QUESTION
    )

    events = list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))

    assert calls == []
    assert _text(events) == _QUESTION
    assert events[-1]["type"] == "done"
    assert events[-1]["status"] == AskStatus.CLARIFY.value
    citations = next(e for e in events if e["type"] == "citations")
    assert citations["citations"] == []


def test_non_stream_ask_returns_clarify(dummy_settings_env, monkeypatch):
    service, calls = _service(
        monkeypatch, ["không được gọi"], clarify_question="Bạn đã đăng ký kết hôn chưa?"
    )

    response = service.ask("Chia tài sản khi chia tay thế nào?", [])

    assert calls == []
    assert response.status == AskStatus.CLARIFY
    assert response.answer == "Bạn đã đăng ký kết hôn chưa?"
    assert response.citations == []


def test_no_proposed_question_answers_normally(dummy_settings_env, monkeypatch):
    service, calls = _service(
        monkeypatch, ["Theo Điều 1, người lao động được ", "nghỉ phép năm.[[1]]"]
    )

    events = list(service.ask_stream("Người lao động được nghỉ phép bao nhiêu ngày?", []))

    assert calls[0]["clarify_mode"] == ClarifyMode.ALLOW
    assert events[-1]["status"] == AskStatus.ANSWERED.value
    assert _text(events).startswith("Theo Điều 1")


def test_no_sources_means_no_clarifying_question(dummy_settings_env, monkeypatch):
    # Nothing to answer from: asking for a detail first would only delay
    # the web / "no data" reply.
    service, _ = _service(monkeypatch, ["x"], clarify_question=_QUESTION, citations=())
    assert (
        service._clarify_question_to_ask(
            {"clarify_question": _QUESTION, "citations": [], "history": []}
        )
        is None
    )
    assert (
        service._clarify_question_to_ask(
            {"clarify_question": _QUESTION, "citations": [_CITATION], "history": []}
        )
        == _QUESTION
    )


def test_turn_after_clarify_must_answer(dummy_settings_env, monkeypatch):
    # Even if the guard proposes another question, the user never gets a
    # second clarification in a row.
    service, calls = _service(
        monkeypatch,
        ["Giả sử hợp đồng không xác định thời hạn, thì…"],
        clarify_question="Bạn làm việc được bao lâu rồi?",
        retrieval_query="Công ty chấm dứt hợp đồng lao động không xác định thời hạn",
    )

    events = list(
        service.ask_stream("Hợp đồng không xác định thời hạn", _after_clarify())
    )

    assert calls[0]["clarify_mode"] == ClarifyMode.ANSWER_NOW
    # The answer model is told the user is replying to the clarification,
    # and which legal question that completes.
    assert "câu hỏi làm rõ" in calls[0]["question"]
    assert "chấm dứt hợp đồng lao động" in calls[0]["question"]
    assert events[-1]["status"] == AskStatus.ANSWERED.value
    assert "bao lâu" not in _text(events)


def test_clarify_is_allowed_again_after_an_answer(dummy_settings_env, monkeypatch):
    service, _ = _service(monkeypatch, ["x"])
    history = _after_clarify() + [
        ChatTurn(role=ChatRole.USER, content="Không xác định thời hạn"),
        ChatTurn(role=ChatRole.ASSISTANT, content="Giả sử…", status="answered"),
    ]
    assert service._clarify_mode({"history": history}) == ClarifyMode.ALLOW
    assert service._clarify_mode({"history": _after_clarify()}) == ClarifyMode.ANSWER_NOW
    assert service._clarify_mode({"history": []}) == ClarifyMode.ALLOW


def test_clarify_can_be_switched_off(dummy_settings_env, monkeypatch):
    monkeypatch.setenv("CLARIFY_ENABLED", "false")
    from src.core.config import get_settings

    get_settings.cache_clear()
    service, calls = _service(
        monkeypatch, ["Theo Điều 1…[[1]]"], clarify_question="Loại hợp đồng nào?"
    )

    events = list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))

    assert calls[0]["clarify_mode"] == ClarifyMode.OFF
    assert events[-1]["status"] == AskStatus.ANSWERED.value
    assert _text(events) == "Theo Điều 1…[[1]]"


def test_answer_prompt_never_carries_clarify_rules(dummy_settings_env):
    # The decision lives in the guard; the answer prompt only gets the
    # "answer now, state your assumptions" note right after a clarification.
    generator = GenerationService()
    for web in (False, True):
        allow = generator._build_generation_system_prompt(
            "Vietnamese", 300, None, web, ClarifyMode.ALLOW
        )
        answer_now = generator._build_generation_system_prompt(
            "Vietnamese", 300, None, web, ClarifyMode.ANSWER_NOW
        )
        off = generator._build_generation_system_prompt(
            "Vietnamese", 300, None, web, ClarifyMode.OFF
        )
        assert allow == off
        for prompt in (allow, answer_now):
            assert "HỎI LẠI ĐỂ LÀM RÕ" not in prompt
            assert "<<CLARIFY>>" not in prompt
        assert "BẮT BUỘC" in answer_now and "Giả sử" in answer_now


class _FakeModels:
    def __init__(self, payload: dict):
        self.payload = payload

    def generate_content(self, **kwargs):
        class _Response:
            text = json.dumps(self.payload)
            usage_metadata = None
            model_version = "fake"

        return _Response()


def _guard_with(payload: dict) -> IntentGuardService:
    guard = IntentGuardService()
    guard.client = type("_Client", (), {"models": _FakeModels(payload)})()
    return guard


_BASE = {
    "label": "LEGAL",
    "is_reformat_only": False,
    "language": "Vietnamese",
    "question_vi": "q",
    "retrieval_query_vi": "q",
}


def test_guard_keeps_the_question_only_for_a_new_legal_question(dummy_settings_env):
    asked = {**_BASE, "clarify_question": f"  {_QUESTION} "}
    assert _guard_with(asked).classify("q").clarify_question == _QUESTION

    for extra in (
        {"label": "OUT_OF_SCOPE"},
        {"is_reformat_only": True},
        {"wants_web_search": True},
    ):
        result = _guard_with({**asked, **extra}).classify("q")
        assert result.clarify_question == ""

    assert _guard_with(_BASE).classify("q").clarify_question == ""


def test_guard_prompt_carries_the_clarify_rules_in_its_static_part():
    from src.services.intent_guard_service import GUARD_PROMPT_TEMPLATE

    rules = GUARD_PROMPT_TEMPLATE.index('Xác định thêm "clarify_question"')
    assert rules < GUARD_PROMPT_TEMPLATE.index("{history_text}")
    assert '"clarify_question":' in GUARD_PROMPT_TEMPLATE


def test_history_labels_the_clarifying_turn():
    text = format_turns(_after_clarify())
    assert f"assistant: {CLARIFY_LABEL} Bạn ký hợp đồng" in text
