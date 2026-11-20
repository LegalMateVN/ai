"""A reformat request can point at any earlier answer, not only the latest
legal one ("dịch câu trả lời đầu tiên" after a greeting), and the generated
greeting / refusal / "no data" replies know when a lawyer is asking — a
lawyer must never be told to go and find a lawyer.

Uses dummy_settings_env (see conftest.py): no real Gemini or Tavily key, so
web search is off.
"""

from src.schemas.ask import AskIntent, AskStatus, ChatRole, ChatTurn, Citation, Persona
from src.services.ask_service import AskService
from src.services.generation_service import (
    NO_CONTEXT_MARKER,
    RESPONSE_AUDIENCE,
    GenerationService,
)
from src.services.intent_guard_service import IntentClassification, _reformat_answer

HISTORY = [
    ChatTurn(role=ChatRole.USER, content="how are u"),
    ChatTurn(role=ChatRole.ASSISTANT, content="Hello! I'm doing well.", status="out_of_scope"),
    ChatTurn(role=ChatRole.USER, content="mức phạt vượt đèn đỏ"),
    ChatTurn(
        role=ChatRole.ASSISTANT,
        content="Phạt từ 4 đến 6 triệu đồng [[1]].",
        status="answered",
        citations=[Citation(index=1, text="Điều 7", content="x", score=1.0)],
    ),
    ChatTurn(role=ChatRole.USER, content="lỗi gì đó"),
    ChatTurn(role=ChatRole.ASSISTANT, content="Lỗi bất kỳ", status="error"),
]


def _classification(intent: AskIntent, **fields) -> IntentClassification:
    base = dict(
        intent=intent,
        is_reformat_only=False,
        is_full_history_summary=False,
        is_greeting=False,
        language="Vietnamese",
        question_vi="q",
        retrieval_query_vi="q",
    )
    return IntentClassification(**{**base, **fields})


# --- Which answer a reformat re-presents ---------------------------------------


def test_reformat_answer_from_the_guard_json():
    assert _reformat_answer(None) == 1
    assert _reformat_answer(0) == 0
    assert _reformat_answer(3) == 3
    assert _reformat_answer(-2) == 1
    assert _reformat_answer(1.5) == 1
    assert _reformat_answer("2") == 1
    assert _reformat_answer(True) == 1


def test_source_turn_counts_back_and_skips_system_errors(dummy_settings_env):
    service = AskService()

    assert service._reformat_source_turn(HISTORY, 1).content.startswith("Phạt")
    assert service._reformat_source_turn(HISTORY, 2).content.startswith("Hello")
    # "The first answer", and a count past the window, stop at the oldest.
    assert service._reformat_source_turn(HISTORY, 0).content.startswith("Hello")
    assert service._reformat_source_turn(HISTORY, 9).content.startswith("Hello")
    assert service._reformat_source_turn([], 0) is None


def test_translating_the_first_answer_reformats_that_answer(dummy_settings_env, monkeypatch):
    service = AskService()
    seen: list[str] = []
    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(
        service.guard,
        "classify",
        lambda question, *a, **k: _classification(
            AskIntent.LEGAL,
            is_reformat_only=True,
            reformat_answer=0,
            question_vi=question,
            retrieval_query_vi="Dịch câu trả lời đầu tiên sang tiếng Việt",
        ),
    )
    requests: list[str] = []

    def _fake_reformat(question, previous_answer):
        requests.append(question)
        seen.append(previous_answer)
        return iter(["Xin chào! Tôi khoẻ."])

    monkeypatch.setattr(service.generator, "reformat_answer_stream", _fake_reformat)
    history = HISTORY[:4] + [
        ChatTurn(role=ChatRole.USER, content="dịch qua tiếng việt"),
        ChatTurn(role=ChatRole.ASSISTANT, content="Câu trên đã là tiếng Việt.", status="answered"),
    ]

    events = list(service.ask_stream("câu trả lời đầu tiên", history))

    assert seen == ["Hello! I'm doing well."]
    # "câu trả lời đầu tiên" alone doesn't say what to do with it — the
    # guard's standalone request (asked for on the turn before) goes along.
    assert requests == [
        "câu trả lời đầu tiên\n"
        "(Ý đầy đủ của yêu cầu: Dịch câu trả lời đầu tiên sang tiếng Việt)\n"
        '(Tin nhắn trước đó của người dùng, cũ → mới: "mức phạt vượt đèn đỏ" | '
        '"dịch qua tiếng việt")'
    ]
    # The greeting had no citations, so none come back.
    assert next(e for e in events if e["type"] == "citations")["citations"] == []
    assert events[-1]["status"] == AskStatus.ANSWERED.value


def test_reformatting_a_legal_answer_keeps_its_citations(dummy_settings_env, monkeypatch):
    service = AskService()
    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(
        service.guard,
        "classify",
        lambda *a, **k: _classification(AskIntent.LEGAL, is_reformat_only=True),
    )
    monkeypatch.setattr(
        service.generator,
        "reformat_answer",
        lambda question, previous_answer: "Fine of 4-6 million dong [[1]].",
    )
    service.app = service._build_graph()

    response = service.ask("dịch sang tiếng Anh", HISTORY[:4])

    assert [c.index for c in response.citations] == [1]


# --- Replies that know a lawyer is asking --------------------------------------


def _composer_spy(service, monkeypatch) -> list[dict]:
    calls: list[dict] = []

    def _fake_compose(*args, persona="client", **kwargs):
        calls.append({"kind": args[0], "persona": persona})
        return iter(["Trả lời."])

    monkeypatch.setattr(service.generator, "compose_response_stream", _fake_compose)
    return calls


def test_a_lawyers_greeting_is_composed_for_a_lawyer(dummy_settings_env, monkeypatch):
    service = AskService()
    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(
        service.guard,
        "classify",
        lambda *a, **k: _classification(AskIntent.OUT_OF_SCOPE, is_greeting=True),
    )
    calls = _composer_spy(service, monkeypatch)

    list(service.ask_stream("chào", [], persona=Persona.LAWYER, data_token="t"))
    list(service.ask_stream("chào", []))

    assert calls == [
        {"kind": "greeting", "persona": "lawyer"},
        {"kind": "greeting", "persona": "client"},
    ]


def test_documents_that_dont_answer_give_the_composed_no_data_reply(
    dummy_settings_env, monkeypatch
):
    """Web search is off here: the model's fixed NO_CONTEXT sentence ("…tìm
    kiếm sự hỗ trợ trực tiếp từ các luật sư") is replaced by the composed
    reply, in the stream and in the graph alike."""
    service = AskService()
    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(
        service.guard, "classify", lambda *a, **k: _classification(AskIntent.LEGAL)
    )
    doc = Citation(index=1, text="Điều 1", content="x", score=1.0)
    monkeypatch.setattr(
        service,
        "_retrieve_node",
        lambda state: {"citations": [doc], "reference_text": "TÀI LIỆU 1"},
    )
    monkeypatch.setattr(
        service.generator,
        "generate_answer_stream",
        lambda *a, **k: iter([NO_CONTEXT_MARKER, " Hãy tìm luật sư."]),
    )
    monkeypatch.setattr(
        service.generator, "generate_answer", lambda *a, **k: f"{NO_CONTEXT_MARKER} Hãy tìm luật sư."
    )
    calls = _composer_spy(service, monkeypatch)
    service.app = service._build_graph()

    events = list(
        service.ask_stream("câu hỏi", [], persona=Persona.LAWYER, data_token="t")
    )
    response = service.ask("câu hỏi", [], persona=Persona.LAWYER, data_token="t")

    chunks = "".join(e["text"] for e in events if e["type"] == "chunk")
    assert chunks == "Trả lời."
    assert events[-1]["status"] == AskStatus.NO_CONTEXT.value
    assert response.answer == "Trả lời."
    assert response.status == AskStatus.NO_CONTEXT
    assert calls == [{"kind": "no_context", "persona": "lawyer"}] * 2


class _CapturingModels:
    def __init__(self) -> None:
        self.config = None

    def generate_content_stream(self, **kwargs):
        self.config = kwargs["config"]
        raise RuntimeError("offline")


def test_the_lawyer_audience_goes_into_the_composer_prompt(dummy_settings_env):
    generator = GenerationService()
    models = _CapturingModels()
    generator.client = type("Client", (), {"models": models})()

    reply = list(
        generator.compose_response_stream(
            "no_context", "q", "", "Vietnamese", 0, "Dự phòng", persona="lawyer"
        )
    )
    lawyer_prompt = models.config.system_instruction
    list(generator.compose_response_stream("no_context", "q", "", "Vietnamese", 0, "x"))
    client_prompt = models.config.system_instruction

    assert reply == ["Dự phòng"]
    assert RESPONSE_AUDIENCE["lawyer"].strip() in lawyer_prompt
    assert "LUẬT SƯ" in lawyer_prompt and "LUẬT SƯ đang hành nghề" not in client_prompt
