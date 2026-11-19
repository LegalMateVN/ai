"""Clarifying questions (ai-upgrade-plan.md Phần 4, F): the answer model
may reply with CLARIFY_MARKER + one short question when a missing fact
would change the legal conclusion; the turn gets status "clarify", the
marker never reaches the user, and the turn right after a clarification
must answer (never two in a row).

Uses dummy_settings_env (no real Gemini key); the guard, retrieval and
the answer stream are stubbed.
"""

from src.schemas.ask import AskIntent, AskStatus, ChatRole, ChatTurn, Citation
from src.services.ask_service import AskService
from src.services.chat_history import CLARIFY_LABEL, format_turns
from src.services.generation_service import (
    CLARIFY_MARKER,
    ClarifyMode,
    GenerationService,
)
from src.services.intent_guard_service import IntentClassification

_CITATION = Citation(index=1, text="Điều 1", content="Nội dung", score=1.0)


def _service(monkeypatch, pieces: list[str], *, retrieval_query="câu hỏi"):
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
        lambda state: {"citations": [_CITATION], "reference_text": "TÀI LIỆU 1"},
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
            content="Bạn ký hợp đồng lao động loại nào?",
            status=AskStatus.CLARIFY.value,
        ),
    ]


def _text(events: list[dict]) -> str:
    return "".join(e["text"] for e in events if e["type"] == "chunk")


def test_stream_clarify_strips_marker_and_sets_status(dummy_settings_env, monkeypatch):
    # The marker arrives split across chunks, as Gemini may send it.
    service, calls = _service(
        monkeypatch,
        ["<<CLAR", "IFY>> Bạn ký hợp đồng lao động ", "xác định thời hạn hay không?"],
    )

    events = list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))

    assert calls[0]["clarify_mode"] == ClarifyMode.ALLOW
    assert _text(events) == "Bạn ký hợp đồng lao động xác định thời hạn hay không?"
    assert CLARIFY_MARKER not in _text(events)
    assert events[-1]["status"] == AskStatus.CLARIFY.value
    citations = next(e for e in events if e["type"] == "citations")
    assert citations["citations"] == []


def test_stream_normal_answer_stays_answered(dummy_settings_env, monkeypatch):
    service, _ = _service(
        monkeypatch, ["Theo Điều 1, người lao động được ", "nghỉ phép năm.[[1]]"]
    )

    events = list(service.ask_stream("Người lao động được nghỉ phép bao nhiêu ngày?", []))

    assert events[-1]["status"] == AskStatus.ANSWERED.value
    assert _text(events).startswith("Theo Điều 1")


def test_turn_after_clarify_must_answer(dummy_settings_env, monkeypatch):
    # Even if the model asks again, the user never gets a second
    # clarification: the marker is dropped and the turn counts as answered.
    service, calls = _service(
        monkeypatch,
        [f"{CLARIFY_MARKER} Bạn làm việc được bao lâu rồi?"],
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
    assert CLARIFY_MARKER not in _text(events)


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
    service, calls = _service(monkeypatch, [f"{CLARIFY_MARKER} Loại hợp đồng nào?"])

    events = list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))

    assert calls[0]["clarify_mode"] == ClarifyMode.OFF
    assert events[-1]["status"] == AskStatus.ANSWERED.value
    assert _text(events) == "Loại hợp đồng nào?"


def test_non_stream_ask_returns_clarify(dummy_settings_env, monkeypatch):
    service, calls = _service(
        monkeypatch, [f"{CLARIFY_MARKER} Bạn đã đăng ký kết hôn chưa?"]
    )

    response = service.ask("Chia tài sản khi chia tay thế nào?", [])

    assert calls[0]["clarify_mode"] == ClarifyMode.ALLOW
    assert response.status == AskStatus.CLARIFY
    assert response.answer == "Bạn đã đăng ký kết hôn chưa?"
    assert response.citations == []


def test_system_prompt_carries_the_clarify_rules_only_when_asked(dummy_settings_env):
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
        assert "HỎI LẠI ĐỂ LÀM RÕ" in allow and CLARIFY_MARKER in allow
        assert "BẮT BUỘC" in answer_now and "Giả sử" in answer_now
        assert "HỎI LẠI ĐỂ LÀM RÕ" not in answer_now
        assert CLARIFY_MARKER not in off


def test_history_labels_the_clarifying_turn():
    text = format_turns(_after_clarify())
    assert f"assistant: {CLARIFY_LABEL} Bạn ký hợp đồng" in text
