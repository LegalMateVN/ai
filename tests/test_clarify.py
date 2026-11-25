"""Clarifying questions (ai-upgrade-plan.md Phần 4, F, F2 and F3).

A separate call, GenerationService.decide_clarify, judges whether a missing
fact would flip the legal conclusion (by default the lite model with no
thinking, reading the sources, replying in JSON — F4). With
clarify_decision_mode "parallel" AskService runs it alongside the answer
call and holds the answer's opening until it knows: "ask" sends the
decision's one short question with status "clarify" and drops the answer
before any of it is shown; otherwise the answer streams as usual. With
"before" the answer call only starts once the decision says answer. The turn right after
a clarification must answer (never two in a row). The answer prompt itself
says nothing about clarifying — the old (a)(b)(c) rules there made the
model once weigh them out loud in the answer.

Uses dummy_settings_env (no real Gemini key); the guard, retrieval, the
answer model and the decision are stubbed.
"""

import json
import threading
import time

import pytest

from src.schemas.ask import AskIntent, AskStatus, ChatRole, ChatTurn, Citation
from src.schemas.token_usage import TokenUsage
from src.services.ask_service import AskService
from src.services.chat_history import CLARIFY_LABEL, format_turns
from src.services.generation_service import (
    ANSWER_WITH_CASES_PROMPT,
    CLARIFY_DECISION_PROMPT,
    ClarifyDecision,
    ClarifyMode,
    GenerationService,
)
from src.services.intent_guard_service import IntentClassification

_CITATION = Citation(index=1, text="Điều 1", content="Nội dung", score=1.0)
_QUESTION = "Bạn ký hợp đồng lao động xác định thời hạn hay không?"
_ASK = ClarifyDecision(question=_QUESTION, reason="loại hợp đồng đổi kết luận")
# decide_clarify's JSON: one boolean per condition, all must hold to ask.
_ALL_HOLD = {
    "sources_relevant": True,
    "own_case_missing_fact": True,
    "flips_yes_no": True,
    "cases_too_many": True,
}
_NONE_HOLD = {**_ALL_HOLD, "flips_yes_no": False}


def _service(
    monkeypatch,
    pieces: list[str],
    *,
    decision=ClarifyDecision(),
    retrieval_query="câu hỏi",
    citations=(_CITATION,),
    wants_web_search=False,
):
    """decision: the ClarifyDecision to return, or a callable run instead
    of decide_clarify. pieces: the answer's chunks (an item may be a
    callable, called when the stream reaches it, to block or record)."""
    service = AskService()
    calls: list[dict] = []
    decisions: list[tuple] = []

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
            wants_web_search=wants_web_search,
        )

    def _fake_stream(question, history_text, reference_text, *args, **kwargs):
        calls.append({"question": question, **kwargs})
        for piece in pieces:
            if callable(piece):
                piece()
            else:
                yield piece

    def _fake_generate(question, history_text, reference_text, *args, **kwargs):
        calls.append({"question": question, **kwargs})
        return "".join(p for p in pieces if not callable(p))

    def _fake_decide(*args, **kwargs):
        decisions.append(args)
        return decision(*args) if callable(decision) else decision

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
    monkeypatch.setattr(service.generator, "decide_clarify", _fake_decide)
    service.app = service._build_graph()
    return service, calls, decisions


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


# --- Asking -----------------------------------------------------------------


def test_stream_asks_the_decisions_question_and_drops_the_answer(
    dummy_settings_env, monkeypatch
):
    service, calls, decisions = _service(
        monkeypatch, ["Theo Điều 1, ", "công ty được..."], decision=_ASK
    )

    events = list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))

    assert len(decisions) == 1
    # The decision sees the user's question and the sources.
    assert decisions[0][0] == "Công ty cho tôi nghỉ việc có đúng không?"
    assert decisions[0][2] == "TÀI LIỆU 1"
    assert _text(events) == _QUESTION
    assert events[-1]["type"] == "done"
    assert events[-1]["status"] == AskStatus.CLARIFY.value
    citations = next(e for e in events if e["type"] == "citations")
    assert citations["citations"] == []


def test_a_quick_ask_does_not_wait_for_the_answer_model(dummy_settings_env, monkeypatch):
    # The answer model is still "thinking" (no first chunk yet): the
    # question goes out anyway, and the answer call is dropped later.
    release = threading.Event()
    service, _, _ = _service(
        monkeypatch, [lambda: release.wait(5), "Theo Điều 1..."], decision=_ASK
    )

    started = time.perf_counter()
    events = list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))
    elapsed = time.perf_counter() - started
    release.set()

    assert elapsed < 2
    assert _text(events) == _QUESTION
    assert events[-1]["status"] == AskStatus.CLARIFY.value


def test_non_stream_ask_returns_clarify(dummy_settings_env, monkeypatch):
    asked = ClarifyDecision(question="Bạn đã đăng ký kết hôn chưa?")
    service, _, _ = _service(monkeypatch, ["Theo Điều 1..."], decision=asked)

    response = service.ask("Chia tài sản khi chia tay thế nào?", [])

    assert response.status == AskStatus.CLARIFY
    assert response.answer == "Bạn đã đăng ký kết hôn chưa?"
    assert response.citations == []


def test_the_decisions_tokens_are_counted(dummy_settings_env, monkeypatch):
    asked = _ASK._replace(usage=TokenUsage(prompt_tokens=700, answer_tokens=30))
    service, _, _ = _service(monkeypatch, ["x"], decision=asked)

    events = list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))

    usage = events[-1]["token_usage"]
    assert usage["prompt_tokens"] >= 700
    assert usage["answer_tokens"] >= 30


# --- Answering --------------------------------------------------------------


def test_answer_now_streams_the_answer(dummy_settings_env, monkeypatch):
    service, calls, decisions = _service(
        monkeypatch, ["Theo Điều 1, người lao động được ", "nghỉ phép năm.[[1]]"]
    )

    events = list(service.ask_stream("Người lao động được nghỉ phép bao nhiêu ngày?", []))

    assert len(decisions) == 1
    assert calls[0]["clarify_mode"] == ClarifyMode.ALLOW
    assert events[-1]["status"] == AskStatus.ANSWERED.value
    assert _text(events) == "Theo Điều 1, người lao động được nghỉ phép năm.[[1]]"


def test_the_answer_waits_for_a_slower_decision(dummy_settings_env, monkeypatch):
    # The answer's first words arrive before the decision: nothing is shown
    # until the decision says "answer", then everything, in order.
    decided = threading.Event()

    def _slow_decision(*args):
        time.sleep(0.3)
        decided.set()
        return ClarifyDecision()

    seen_before_decision: list[bool] = []
    service, _, _ = _service(
        monkeypatch, ["Theo Điều 1, ", "người lao động...", "[[1]]"], decision=_slow_decision
    )

    events = []
    for event in service.ask_stream("Người lao động được nghỉ phép bao nhiêu ngày?", []):
        if event["type"] == "chunk":
            seen_before_decision.append(not decided.is_set())
        events.append(event)

    assert not any(seen_before_decision)
    assert _text(events) == "Theo Điều 1, người lao động...[[1]]"
    assert events[-1]["status"] == AskStatus.ANSWERED.value


def test_a_decision_that_takes_too_long_is_ignored(dummy_settings_env, monkeypatch):
    monkeypatch.setenv("CLARIFY_DECISION_TIMEOUT_SECONDS", "0.2")
    from src.core.config import get_settings

    get_settings.cache_clear()
    release = threading.Event()

    def _stuck_decision(*args):
        release.wait(5)
        return _ASK

    service, _, _ = _service(monkeypatch, ["Theo Điều 1...[[1]]"], decision=_stuck_decision)

    events = list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))
    release.set()

    assert _text(events) == "Theo Điều 1...[[1]]"
    assert events[-1]["status"] == AskStatus.ANSWERED.value


def test_a_failed_decision_means_answer(dummy_settings_env, monkeypatch):
    def _broken(*args):
        raise RuntimeError("boom")

    service, _, _ = _service(monkeypatch, ["Theo Điều 1...[[1]]"], decision=_broken)

    events = list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))
    assert events[-1]["status"] == AskStatus.ANSWERED.value

    response = service.ask("Công ty cho tôi nghỉ việc có đúng không?", [])
    assert response.status == AskStatus.ANSWERED


def test_no_context_still_goes_to_the_web_after_an_answer_now(
    dummy_settings_env, monkeypatch
):
    # The documents don't answer it: the held answer is "no context", so the
    # stream is closed and the turn moves on as before.
    service, _, decisions = _service(monkeypatch, ["<<NO_CONTEXT>> Tôi không tìm thấy..."])
    events = list(service.ask_stream("Câu hỏi ngoài kho luật?", []))

    assert len(decisions) == 1
    assert events[-1]["status"] == AskStatus.NO_CONTEXT.value
    assert "<<NO_CONTEXT>>" not in _text(events)


# --- When the decision runs at all ----------------------------------------


def test_no_sources_means_no_decision(dummy_settings_env, monkeypatch):
    # Nothing to answer from: asking for a detail first would only delay
    # the web / "no data" reply.
    service, _, decisions = _service(monkeypatch, ["x"], decision=_ASK, citations=())
    list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))
    assert decisions == []


def test_web_search_request_and_attachments_mean_no_decision(
    dummy_settings_env, monkeypatch
):
    service, _, _ = _service(monkeypatch, ["x"])
    base = {"citations": [_CITATION], "reference_text": "TÀI LIỆU 1", "history": [],
            "question": "q"}
    assert service._start_clarify_decision(base) is not None
    assert service._start_clarify_decision({**base, "wants_web_search": True}) is None
    assert service._start_clarify_decision({**base, "attachments": ["file"]}) is None
    assert service._start_clarify_decision({**base, "reference_text": ""}) is None


def test_turn_after_clarify_must_answer(dummy_settings_env, monkeypatch):
    # The decision isn't even asked: never a second clarification in a row.
    service, calls, decisions = _service(
        monkeypatch,
        ["Giả sử hợp đồng không xác định thời hạn, thì…"],
        decision=ClarifyDecision(question="Bạn làm việc được bao lâu rồi?"),
        retrieval_query="Công ty chấm dứt hợp đồng lao động không xác định thời hạn",
    )

    events = list(
        service.ask_stream("Hợp đồng không xác định thời hạn", _after_clarify())
    )

    assert decisions == []
    assert calls[0]["clarify_mode"] == ClarifyMode.ANSWER_NOW
    # The answer model is told the user is replying to the clarification,
    # and which legal question that completes.
    assert "câu hỏi làm rõ" in calls[0]["question"]
    assert "chấm dứt hợp đồng lao động" in calls[0]["question"]
    assert events[-1]["status"] == AskStatus.ANSWERED.value
    assert "bao lâu" not in _text(events)


def test_clarify_is_allowed_again_after_an_answer(dummy_settings_env, monkeypatch):
    service, _, _ = _service(monkeypatch, ["x"])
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
    service, calls, decisions = _service(monkeypatch, ["Theo Điều 1…[[1]]"], decision=_ASK)

    events = list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))

    assert decisions == []
    assert calls[0]["clarify_mode"] == ClarifyMode.OFF
    assert events[-1]["status"] == AskStatus.ANSWERED.value
    assert _text(events) == "Theo Điều 1…[[1]]"


# --- clarify_decision_mode "before" -------------------------------------------


@pytest.fixture
def decide_before(monkeypatch):
    from src.core.config import get_settings

    monkeypatch.setenv("CLARIFY_DECISION_MODE", "before")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_before_mode_never_starts_the_answer_when_it_asks(
    dummy_settings_env, monkeypatch, decide_before
):
    started: list[bool] = []
    service, _, _ = _service(
        monkeypatch, [lambda: started.append(True), "Theo Điều 1..."], decision=_ASK
    )

    events = list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))

    assert started == []  # the answer stream was never read
    assert _text(events) == _QUESTION
    assert events[-1]["status"] == AskStatus.CLARIFY.value


def test_before_mode_starts_the_answer_after_the_decision(
    dummy_settings_env, monkeypatch, decide_before
):
    order: list[str] = []

    def _decision(*args):
        time.sleep(0.1)
        order.append("decided")
        return ClarifyDecision()

    service, _, _ = _service(
        monkeypatch,
        [lambda: order.append("answer started"), "Theo Điều 1...[[1]]"],
        decision=_decision,
    )

    events = list(service.ask_stream("Người lao động được nghỉ phép bao nhiêu ngày?", []))

    assert order == ["decided", "answer started"]
    assert _text(events) == "Theo Điều 1...[[1]]"
    assert events[-1]["status"] == AskStatus.ANSWERED.value


def test_before_mode_non_stream(dummy_settings_env, monkeypatch, decide_before):
    asked = _ASK._replace(usage=TokenUsage(prompt_tokens=700))
    service, calls, _ = _service(monkeypatch, ["Theo Điều 1..."], decision=asked)

    response = service.ask("Công ty cho tôi nghỉ việc có đúng không?", [])

    assert calls == []  # generate_answer never called
    assert response.status == AskStatus.CLARIFY
    assert response.answer == _QUESTION
    assert response.token_usage.prompt_tokens >= 700

    service, calls, _ = _service(monkeypatch, ["Theo Điều 1...[[1]]"])
    response = service.ask("Người lao động được nghỉ phép bao nhiêu ngày?", [])
    assert len(calls) == 1
    assert response.status == AskStatus.ANSWERED


# --- decide_clarify itself --------------------------------------------------


class _FakeModels:
    def __init__(self, reply):
        self.reply = reply
        self.requests: list[dict] = []

    def generate_content(self, **kwargs):
        self.requests.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        reply = self.reply

        class _Response:
            text = reply if isinstance(reply, str) else json.dumps(reply)
            usage_metadata = None
            model_version = "fake"

        return _Response()


def _generator(reply) -> GenerationService:
    generator = GenerationService()
    generator.client = type("_Client", (), {"models": _FakeModels(reply)})()
    return generator


def _decide(reply, **kwargs) -> ClarifyDecision:
    return _generator(reply).decide_clarify("Tôi có được chia đất không?", "", "TÀI LIỆU 1")


@pytest.mark.real_clarify_decision
def test_decide_clarify_returns_the_question(dummy_settings_env):
    decision = _decide(
        {"reason": "tài sản riêng hay chung", **_ALL_HOLD, "question": f"  {_QUESTION} "}
    )
    assert decision.question == _QUESTION
    assert decision.reason == "tài sản riêng hay chung"


@pytest.mark.real_clarify_decision
@pytest.mark.parametrize(
    "reply",
    [
        {"reason": "đủ dữ kiện", **_NONE_HOLD, "question": ""},
        # "Ask" without a usable question.
        {"reason": "r", **_ALL_HOLD, "question": ""},
        {"reason": "r", **_ALL_HOLD, "question": "Theo Điều 1 thì bạn được chia."},
        {"reason": "r", **_ALL_HOLD, "question": "Bạn có giấy tờ không? [[1]]"},
        # One condition doesn't hold (or is missing), whatever the question.
        {"reason": "r", **_ALL_HOLD, "sources_relevant": False, "question": _QUESTION},
        {"reason": "r", **_ALL_HOLD, "own_case_missing_fact": False, "question": _QUESTION},
        # One missing fact with a few cases: the answer covers them.
        {"reason": "r", **_ALL_HOLD, "cases_too_many": False, "question": _QUESTION},
        {"reason": "r", **_ALL_HOLD, "cases_too_many": None, "question": _QUESTION},
        {"reason": "r", "sources_relevant": True, "own_case_missing_fact": True, "question": _QUESTION},
        # A truncated or malformed reply.
        '{"reason": "tài sản riêng hay chung", "clarify": tr',
        "[]",
        RuntimeError("network down"),
    ],
)
def test_decide_clarify_answers_now_unless_it_has_a_question(
    dummy_settings_env, reply
):
    assert _decide(reply).question == ""


@pytest.mark.real_clarify_decision
def test_a_long_question_with_several_facts_is_kept(dummy_settings_env):
    # No length cap: the model asks as many things as the YES/NO answer
    # needs (clarify_decision.md).
    long_question = (
        "Để biết em bạn có bị truy cứu trách nhiệm hình sự hay không, mình cần "
        "biết thêm vài điều. "
        + "Chiếc điện thoại đó còn mới hay đã cũ, và nếu bán lại thì được khoảng "
        "bao nhiêu tiền? " * 4
        + "Trước đây em bạn đã từng bị xử phạt hành chính về hành vi chiếm đoạt "
        "tài sản hay bị kết án về tội này mà chưa được xoá án tích không?"
    )
    assert len(long_question) > 400
    decision = _decide({"reason": "giá trị và tiền án", **_ALL_HOLD, "question": long_question})
    assert decision.question == " ".join(long_question.split())
    assert decision.error == ""


@pytest.mark.real_clarify_decision
def test_decision_reports_its_sources_and_errors(dummy_settings_env):
    generator = _generator({"reason": "r", **_NONE_HOLD, "question": ""})
    decision = generator.decide_clarify(
        "Câu hỏi?", "", "TÀI LIỆU 1", sources=("Bộ luật Hình sự - Điều 173",)
    )
    assert decision.sources == ("Bộ luật Hình sự - Điều 173",)
    assert decision.error == ""

    assert _decide('{"reason": "r", "clar').error == "json"
    assert _decide(RuntimeError("network down")).error == "call"


def test_the_decision_gets_the_source_labels(dummy_settings_env, monkeypatch):
    from src.services import ask_service

    seen = {}

    def fake_submit(fn, *args):
        seen["args"] = args
        return None

    monkeypatch.setattr(ask_service._CLARIFY_DECISIONS, "submit", fake_submit)
    service = AskService()
    monkeypatch.setattr(service, "_clarify_mode", lambda state: ClarifyMode.ALLOW)
    service._start_clarify_decision(
        {
            "question": "Câu hỏi?",
            "citations": [
                _CITATION,
                Citation(index=2, text="Trang web (site.vn)", content="…", score=0.5),
            ],
            "reference_text": "TÀI LIỆU 1",
        }
    )
    assert seen["args"][-1] == ("Điều 1", "Trang web (site.vn)")


@pytest.mark.real_clarify_decision
def test_decision_prompt_is_static_and_the_turn_goes_last(dummy_settings_env):
    generator = _generator({"reason": "r", **_NONE_HOLD, "question": ""})
    generator.decide_clarify("Câu một?", "lịch sử A", "TÀI LIỆU 1", "Vietnamese")
    generator.decide_clarify("Câu hai?", "lịch sử B", "TÀI LIỆU 2", "English")

    first, second = generator.client.models.requests
    # Same system instruction on every call: Gemini can cache it.
    assert first["config"].system_instruction == CLARIFY_DECISION_PROMPT
    assert second["config"].system_instruction == CLARIFY_DECISION_PROMPT
    assert first["config"].response_mime_type == "application/json"
    turn = second["contents"]
    assert turn.index("lịch sử B") < turn.index("TÀI LIỆU 2") < turn.index("Câu hai?")
    assert "English" in turn
    # Today's date, in the user turn (the system instruction stays static).
    assert "[NGÀY HIỆN TẠI]" in turn
    assert "[NGÀY HIỆN TẠI]" not in CLARIFY_DECISION_PROMPT
    assert turn.index("[NGÀY HIỆN TẠI]") < turn.index("Câu hai?")


@pytest.mark.real_clarify_decision
def test_decision_uses_the_lite_model_thinking_automatically_by_default(dummy_settings_env):
    generator = _generator({"reason": "r", **_NONE_HOLD, "question": ""})
    generator.decide_clarify("Câu hỏi?", "", "TÀI LIỆU 1")

    (request,) = generator.client.models.requests
    assert request["model"] == generator.settings.intent_guard_model
    assert request["model"] != generator.model
    assert request["config"].thinking_config.thinking_budget == -1
    assert request["config"].max_output_tokens == 16384
    assert request["config"].model_selection_config is None
    # The call ends when the turn stops waiting for it (30 s).
    assert request["config"].http_options.timeout == 30_000


@pytest.mark.real_clarify_decision
def test_a_rate_limited_decision_means_answer(dummy_settings_env):
    from google.genai import errors

    # Vertex 429: no retry (the client has no retry options), the turn
    # answers at once instead of waiting out the timeout.
    decision = _decide(
        errors.APIError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}})
    )
    assert decision.question == ""
    assert decision.error == "call"


@pytest.mark.real_clarify_decision
@pytest.mark.parametrize(
    ("configured", "answer_model", "expected", "optimizer"),
    [
        ("answer", "gemini-answer", "gemini-answer", False),
        ("answer", "model-optimizer-exp-04-09", "model-optimizer-exp-04-09", True),
        ("gemini-other", "gemini-answer", "gemini-other", False),
    ],
)
def test_decision_model_can_be_configured(
    dummy_settings_env, monkeypatch, configured, answer_model, expected, optimizer
):
    from src.core.config import get_settings

    monkeypatch.setenv("CLARIFY_DECISION_MODEL", configured)
    monkeypatch.setenv("CLARIFY_DECISION_THINKING_BUDGET", "-1")
    get_settings.cache_clear()
    try:
        generator = GenerationService(model=answer_model)
        generator.client = type(
            "_Client", (), {"models": _FakeModels({"reason": "", **_NONE_HOLD, "question": ""})}
        )()
        generator.decide_clarify("Câu hỏi?", "", "TÀI LIỆU 1")
    finally:
        get_settings.cache_clear()

    (request,) = generator.client.models.requests
    assert request["model"] == expected
    assert request["config"].thinking_config.thinking_budget == -1
    assert (request["config"].model_selection_config is not None) is optimizer


# --- The answer prompt ------------------------------------------------------


class _FakeStreamModels:
    def __init__(self):
        self.requests: list[dict] = []

    def generate_content_stream(self, **kwargs):
        self.requests.append(kwargs)
        return iter(())


def _answer_request(mode: str, web: bool) -> dict:
    generator = GenerationService()
    models = _FakeStreamModels()
    generator.client = type("_Client", (), {"models": models})()
    list(
        generator.generate_answer_stream(
            "Câu hỏi", "lịch sử", "TÀI LIỆU 1", web=web, clarify_mode=mode
        )
    )
    return models.requests[0]


def test_answer_prompt_never_carries_clarify_rules(dummy_settings_env):
    for web in (False, True):
        requests = {mode: _answer_request(mode, web) for mode in ClarifyMode}
        systems = {mode: r["config"].system_instruction for mode, r in requests.items()}
        # The system prompt is the same whatever the mode (cacheable prefix)
        # and never mentions clarifying.
        assert len(set(systems.values())) == 1
        system = systems[ClarifyMode.ALLOW]
        assert "HỎI LẠI ĐỂ LÀM RÕ" not in system
        assert "<<CLARIFY>>" not in system
        assert "hỏi lại" not in system.casefold()

        def user_turn(mode):
            return requests[mode]["contents"]  # the prompt text, no attachments

        # Only right after a clarification does the USER turn say "answer
        # now, state your assumptions".
        assert "Giả sử" in user_turn(ClarifyMode.ANSWER_NOW)
        assert "Giả sử" not in user_turn(ClarifyMode.ALLOW)
        assert user_turn(ClarifyMode.ALLOW) == user_turn(ClarifyMode.OFF)
        # Every other turn answers by cases when a fact is missing, after
        # the question (the turn's own text stays first).
        assert user_turn(ClarifyMode.ALLOW).endswith(ANSWER_WITH_CASES_PROMPT)
        assert ANSWER_WITH_CASES_PROMPT not in user_turn(ClarifyMode.ANSWER_NOW)
        assert "Nếu ... thì" not in system


def test_history_labels_the_clarifying_turn():
    text = format_turns(_after_clarify())
    assert f"assistant: {CLARIFY_LABEL} Bạn ký hợp đồng" in text


def test_metrics_show_the_decision_and_the_answers_first_words(
    dummy_settings_env, monkeypatch
):
    decided = ClarifyDecision(elapsed_ms=1234.4)
    service, _, _ = _service(monkeypatch, ["Theo Điều 1...[[1]]"], decision=decided)
    rows: list[tuple] = []
    monkeypatch.setattr(
        service.metrics, "record", lambda rid, name, ms, **extra: rows.append((name, extra))
    )

    list(service.ask_stream("Người lao động được nghỉ phép bao nhiêu ngày?", []))

    generate = next(extra for name, extra in rows if name == "generate")
    assert generate["clarify_decision_ms"] == 1234
    assert "answer_first_chunk_ms" in generate
    assert "prompt_overlap" in generate
    assert "clarified" not in generate


@pytest.mark.real_clarify_decision
def test_decision_input_has_todays_date_in_vietnam(dummy_settings_env, monkeypatch):
    import datetime

    from src.services import generation_service

    monkeypatch.setattr(
        generation_service, "today_in_vietnam", lambda: datetime.date(2026, 11, 24)
    )
    generator = _generator({"reason": "r", **_NONE_HOLD, "question": ""})
    generator.decide_clarify("Em tôi sinh tháng 3 năm 2010…", "", "TÀI LIỆU 1")
    (request,) = generator.client.models.requests
    assert "[NGÀY HIỆN TẠI]\n24/11/2026" in request["contents"]


@pytest.mark.real_clarify_decision
def test_the_log_keeps_the_reason_and_sources_short(dummy_settings_env, capsys):
    # The reason retells the user's situation; the full text stays on the
    # decision, the log line only gets its start.
    reason = "Em trai bạn sinh năm 2010, lấy xe máy của hàng xóm. " * 20
    generator = _generator({"reason": reason, **_NONE_HOLD, "question": ""})
    decision = generator.decide_clarify(
        "Câu hỏi?", "", "TÀI LIỆU 1", sources=("Trang web " + "rất dài " * 40,)
    )
    assert decision.reason == reason
    line = next(
        line for line in capsys.readouterr().out.splitlines() if "[clarify_decision]" in line
    )
    assert len(line) < 500
    assert reason[:100] in line


class _ReplySequence:
    """generate_content answering each call with the next reply (a dict
    goes out as JSON, an exception is raised)."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[dict] = []

    def generate_content(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply

        class _Response:
            text = reply if isinstance(reply, str) else json.dumps(reply)
            usage_metadata = None
            model_version = "fake"

        return _Response()


_UNACCENTED = "Ban da dong bao hiem xa hoi duoc bao nhieu nam?"
_ACCENTED = "Bạn đã đóng bảo hiểm xã hội được bao nhiêu năm?"


def _decide_in(language, *replies):
    generator = GenerationService()
    models = _ReplySequence(*replies)
    generator.client = type("_Client", (), {"models": models})()
    decision = generator.decide_clarify("Tôi 62 tuổi?", "", "TÀI LIỆU 1", language)
    return decision, models.requests


@pytest.mark.real_clarify_decision
def test_a_question_without_diacritics_gets_them_back(dummy_settings_env):
    decision, requests = _decide_in(
        "Vietnamese", {"reason": "r", **_ALL_HOLD, "question": _UNACCENTED}, _ACCENTED
    )
    assert decision.question == _ACCENTED
    assert len(requests) == 2
    restore = requests[1]
    assert restore["contents"] == _UNACCENTED
    assert restore["config"].thinking_config.thinking_budget == 0
    # Within what is left of the decision's 30 s.
    assert 0 < restore["config"].http_options.timeout <= 30_000


@pytest.mark.real_clarify_decision
@pytest.mark.parametrize(
    "restored",
    [
        # Words changed, not just diacritics.
        "Bạn đã tham gia bảo hiểm xã hội trong bao nhiêu năm?",
        # Still no diacritics.
        _UNACCENTED,
        # No longer a question.
        "Bạn đã đóng bảo hiểm xã hội được bao nhiêu năm.",
        RuntimeError("network down"),
    ],
)
def test_a_question_whose_diacritics_cant_be_restored_means_answer(
    dummy_settings_env, restored
):
    decision, _ = _decide_in(
        "Vietnamese", {"reason": "r", **_ALL_HOLD, "question": _UNACCENTED}, restored
    )
    assert decision.question == ""
    assert decision.reason == "r"


@pytest.mark.real_clarify_decision
@pytest.mark.parametrize(
    ("language", "question"),
    [
        ("English", "How long have you worked for the company?"),
        ("vietnamese", _ACCENTED),
        # Too short to tell.
        ("Vietnamese", "Nam hay nu?"),
    ],
)
def test_only_a_vietnamese_question_without_diacritics_is_restored(
    dummy_settings_env, language, question
):
    decision, requests = _decide_in(
        language, {"reason": "r", **_ALL_HOLD, "question": question}
    )
    assert decision.question == question
    assert len(requests) == 1


@pytest.mark.real_clarify_decision
def test_no_time_left_to_restore_means_answer(dummy_settings_env, monkeypatch):
    generator = GenerationService()
    monkeypatch.setattr(generator.settings, "clarify_decision_timeout_seconds", 1.0)
    models = _ReplySequence({"reason": "r", **_ALL_HOLD, "question": _UNACCENTED})
    generator.client = type("_Client", (), {"models": models})()
    decision = generator.decide_clarify("Tôi 62 tuổi?", "", "TÀI LIỆU 1", "Vietnamese")
    assert decision.question == ""
    assert len(models.requests) == 1


# --- A decision call that fails or times out: the turn answers at once ----


def _api_error(code: int, status: str):
    from google.genai import errors

    return errors.APIError(code, {"error": {"code": code, "status": status}})


_DECISION_FAILURES = [
    pytest.param(lambda: _api_error(429, "RESOURCE_EXHAUSTED"), id="429"),
    pytest.param(lambda: _api_error(500, "INTERNAL"), id="500"),
    pytest.param(lambda: _api_error(504, "DEADLINE_EXCEEDED"), id="504"),
    pytest.param(lambda: TimeoutError("The read operation timed out"), id="http-timeout"),
    pytest.param(lambda: ConnectionError("network down"), id="network"),
]


def _failing_decision(failure):
    """A decide_clarify that runs for real against a Gemini client whose
    call raises `failure()`, recording each attempt."""
    attempts: list[ClarifyDecision] = []

    def decide(*args):
        decision = _generator(failure()).decide_clarify(*args)
        attempts.append(decision)
        return decision

    return decide, attempts


@pytest.mark.real_clarify_decision
@pytest.mark.parametrize("failure", _DECISION_FAILURES)
def test_a_failing_decision_call_streams_the_answer_at_once(
    dummy_settings_env, monkeypatch, failure
):
    decide, attempts = _failing_decision(failure)
    service, calls, _ = _service(
        monkeypatch, ["Theo Điều 1, ", "người lao động...[[1]]"], decision=decide
    )

    started = time.perf_counter()
    events = list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))
    elapsed = time.perf_counter() - started

    # One attempt, no retry, no "ask": the answer, well before the 30 s
    # the turn would wait for a decision.
    assert len(attempts) == 1
    assert attempts[0].error == "call"
    assert attempts[0].question == ""
    assert elapsed < 2
    assert len(calls) == 1
    assert _text(events) == "Theo Điều 1, người lao động...[[1]]"
    assert events[-1]["status"] == AskStatus.ANSWERED.value


@pytest.mark.real_clarify_decision
@pytest.mark.parametrize("failure", _DECISION_FAILURES)
def test_a_failing_decision_call_answers_without_streaming(
    dummy_settings_env, monkeypatch, failure
):
    decide, attempts = _failing_decision(failure)
    service, _, _ = _service(monkeypatch, ["Theo Điều 1...[[1]]"], decision=decide)

    started = time.perf_counter()
    response = service.ask("Công ty cho tôi nghỉ việc có đúng không?", [])

    assert time.perf_counter() - started < 2
    assert len(attempts) == 1
    assert response.status == AskStatus.ANSWERED
    assert response.answer.startswith("Theo Điều 1")


@pytest.mark.parametrize("mode", ["parallel", "before"])
def test_a_timed_out_decision_answers_after_the_timeout(
    dummy_settings_env, monkeypatch, mode
):
    # The decision would say "ask", but only after the turn stopped
    # waiting: the turn answers once the timeout is up, not later, and the
    # late "ask" is never sent.
    monkeypatch.setenv("CLARIFY_DECISION_TIMEOUT_SECONDS", "0.3")
    monkeypatch.setenv("CLARIFY_DECISION_MODE", mode)
    from src.core.config import get_settings

    get_settings.cache_clear()
    release = threading.Event()

    def _stuck_decision(*args):
        release.wait(5)
        return _ASK

    for run in ("stream", "ask"):
        service, _, _ = _service(
            monkeypatch, ["Theo Điều 1...[[1]]"], decision=_stuck_decision
        )
        started = time.perf_counter()
        if run == "stream":
            events = list(service.ask_stream("Công ty cho tôi nghỉ việc có đúng không?", []))
            text, status = _text(events), events[-1]["status"]
        else:
            response = service.ask("Công ty cho tôi nghỉ việc có đúng không?", [])
            text, status = response.answer, response.status.value
        elapsed = time.perf_counter() - started

        assert 0.25 < elapsed < 2, run
        assert text == "Theo Điều 1...[[1]]", run
        assert _QUESTION not in text, run
        assert status == AskStatus.ANSWERED.value, run
    release.set()


def test_the_decision_also_judges_whether_cases_would_do():
    from src.services.generation_service import CLARIFY_DECISION_SCHEMA

    # (d) is asked like the others, before the question is written.
    assert "cases_too_many" in CLARIFY_DECISION_SCHEMA.required
    order = CLARIFY_DECISION_SCHEMA.property_ordering
    assert order.index("flips_yes_no") < order.index("cases_too_many") < order.index("question")
    assert '"cases_too_many"' in CLARIFY_DECISION_PROMPT


@pytest.mark.parametrize("web", [False, True])
def test_the_answer_gets_todays_date_in_vietnam(dummy_settings_env, monkeypatch, web):
    # "sinh tháng 3 năm 2010" is 16 on 25/11/2026: the answer model can only
    # tell with today's date. In the user turn, between the sources and the
    # question; the system prompt doesn't change from one day to the next.
    import datetime

    from src.services import generation_service

    systems = set()
    for day in (datetime.date(2026, 11, 25), datetime.date(2026, 11, 26)):
        monkeypatch.setattr(generation_service, "today_in_vietnam", lambda day=day: day)
        request = _answer_request(ClarifyMode.ALLOW, web)
        turn = request["contents"]
        assert f"[NGÀY HIỆN TẠI]\n{day:%d/%m/%Y}" in turn
        assert turn.index("TÀI LIỆU 1") < turn.index("[NGÀY HIỆN TẠI]") < turn.index("Câu hỏi")
        systems.add(request["config"].system_instruction)
    assert len(systems) == 1
    assert "[NGÀY HIỆN TẠI]" not in systems.pop()


def test_the_non_streamed_answer_gets_todays_date_too(dummy_settings_env, monkeypatch):
    import datetime

    from src.services import generation_service

    monkeypatch.setattr(
        generation_service, "today_in_vietnam", lambda: datetime.date(2026, 11, 25)
    )
    generator = _generator("Theo Điều 12…")
    generator.generate_answer("Câu hỏi", "lịch sử", "TÀI LIỆU 1")
    (request,) = generator.client.models.requests
    assert "[NGÀY HIỆN TẠI]\n25/11/2026" in request["contents"]
