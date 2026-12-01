"""Conversation memory: the recent window of question/answer pairs, the
rolling summary the backend sends (AskRequest.history_summary), the
smaller view intent_guard gets, and /summarize-history.

Uses dummy_settings_env (see conftest.py), so no real Gemini key: the
guard, retrieval and generation are stubbed, and /summarize-history runs
against a fake Gemini client.
"""

from fastapi.testclient import TestClient

from src.schemas.ask import AskIntent, AskStatus, ChatRole, ChatTurn, Citation
from src.services.ask_service import AskService
from src.services.chat_history import (
    RECENT_HEADER,
    SUMMARY_HEADER,
    build_history_text,
    format_turns,
    recent_pairs,
    strip_citation_markers,
)
from src.services.intent_guard_service import IntentClassification


def _user(text: str) -> ChatTurn:
    return ChatTurn(role=ChatRole.USER, content=text)


def _assistant(text: str) -> ChatTurn:
    return ChatTurn(role=ChatRole.ASSISTANT, content=text, status="answered")


def _pairs(count: int) -> list[ChatTurn]:
    history: list[ChatTurn] = []
    for n in range(1, count + 1):
        history.append(_user(f"Câu hỏi {n}"))
        history.append(_assistant(f"Trả lời {n} [[1]]."))
    return history


# --- chat_history helpers ---------------------------------------------------


def test_recent_pairs_keeps_the_last_pairs():
    window = recent_pairs(_pairs(5), 3)
    assert [t.content for t in window] == [
        "Câu hỏi 3", "Trả lời 3 [[1]].",
        "Câu hỏi 4", "Trả lời 4 [[1]].",
        "Câu hỏi 5", "Trả lời 5 [[1]].",
    ]


def test_recent_pairs_never_starts_with_an_orphan_answer():
    # Cut by message count (the old behavior), this would start with
    # "Trả lời 1", whose question was dropped.
    history = _pairs(3)[1:]
    window = recent_pairs(history, 3)
    assert window[0].role == ChatRole.USER
    assert window[0].content == "Câu hỏi 2"


def test_recent_pairs_with_fewer_pairs_than_the_window():
    assert recent_pairs(_pairs(2), 3) == _pairs(2)
    assert recent_pairs([], 3) == []
    assert recent_pairs([_assistant("chỉ có câu trả lời")], 3) == []


def test_strip_citation_markers_cleans_spacing():
    text = "Phạt 5 triệu đồng [[1]]. Theo Điều 5 [[2]] [[3]], còn lại [[4]]"
    assert strip_citation_markers(text) == "Phạt 5 triệu đồng. Theo Điều 5, còn lại"


def test_format_turns_strips_markers_and_cuts_only_answers():
    turns = [_user("u" * 50), _assistant("Câu trả lời dài [[1]] " + "a" * 50)]
    text = format_turns(turns, answer_char_limit=20)
    user_line, assistant_line = text.split("\n")
    assert user_line == "user: " + "u" * 50
    assert "[[" not in assistant_line
    assert assistant_line.endswith("…")
    assert len(assistant_line) <= len("assistant: ") + 21


def test_build_history_text_puts_the_summary_first():
    text = build_history_text("- Lương 12 triệu", "user: hỏi")
    assert text == f"{SUMMARY_HEADER}\n- Lương 12 triệu\n\n{RECENT_HEADER}\nuser: hỏi"
    # No summary: exactly the recent turns, as before.
    assert build_history_text(None, "user: hỏi") == "user: hỏi"
    assert build_history_text("  ", "") == ""


# --- AskService -------------------------------------------------------------


def _service(monkeypatch, intent=AskIntent.LEGAL):
    service = AskService()
    seen: dict = {}

    def _fake_classify(
        question, history_text="", attachments=None, practice_areas=None, persona=None
    ):
        seen["guard_history"] = history_text
        return IntentClassification(
            intent=intent,
            is_reformat_only=False,
            is_full_history_summary=False,
            is_greeting=False,
            language="Vietnamese",
            question_vi=question,
            retrieval_query_vi=question,
        )

    def _fake_retrieve(state):
        seen["retrieve_history"] = state["history_text"]
        return {
            "reference_text": "--- TÀI LIỆU 1 ---",
            "citations": [Citation(index=1, text="BLLĐ", content="...", score=1.0)],
        }

    def _fake_generate(question, history_text, *args, **kwargs):
        seen["generate_history"] = history_text
        return "Trả lời mới."

    def _fake_generate_stream(question, history_text, *args, **kwargs):
        seen["generate_history"] = history_text
        yield "Trả lời mới, đủ dài để qua phần kiểm tra marker."

    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(service.guard, "classify", _fake_classify)
    monkeypatch.setattr(service, "_retrieve_node", _fake_retrieve)
    monkeypatch.setattr(service.generator, "generate_answer", _fake_generate)
    monkeypatch.setattr(service.generator, "generate_answer_stream", _fake_generate_stream)
    service.app = service._build_graph()
    return service, seen


def test_generate_sees_summary_then_window(dummy_settings_env, monkeypatch):
    service, seen = _service(monkeypatch)

    response = service.ask(
        "Vậy tôi được bồi thường bao nhiêu?",
        _pairs(6),
        history_summary="- Người dùng bị nợ lương 12 triệu từ 01/03/2026",
    )

    assert response.status == AskStatus.ANSWERED
    text = seen["generate_history"]
    assert text.startswith(f"{SUMMARY_HEADER}\n- Người dùng bị nợ lương 12 triệu")
    assert text.index(SUMMARY_HEADER) < text.index(RECENT_HEADER)
    # With a summary: the window (3 pairs) plus one pending pair.
    assert "Câu hỏi 2" not in text
    for n in (3, 4, 5, 6):
        assert f"Câu hỏi {n}" in text
    assert "[[" not in text


def test_without_summary_only_the_window(dummy_settings_env, monkeypatch):
    service, seen = _service(monkeypatch)

    list(service.ask_stream("Còn mức phạt thì sao?", _pairs(6)))

    text = seen["generate_history"]
    assert SUMMARY_HEADER not in text
    assert "Câu hỏi 3" not in text
    assert text.startswith("user: Câu hỏi 4")
    assert "[[" not in text


def test_guard_gets_summary_and_two_short_pairs(dummy_settings_env, monkeypatch):
    service, seen = _service(monkeypatch)
    history = _pairs(4)
    history[-1] = _assistant("Câu trả lời rất dài [[1]] " + "x" * 2000)

    service.ask("hỏi tiếp", history, history_summary="- Hợp đồng ký ngày 05/01/2026")

    guard = seen["guard_history"]
    assert guard.startswith(f"{SUMMARY_HEADER}\n- Hợp đồng ký ngày 05/01/2026")
    assert "Câu hỏi 2" not in guard
    assert "Câu hỏi 3" in guard and "Câu hỏi 4" in guard
    assert "[[" not in guard
    last_line = guard.splitlines()[-1]
    assert last_line.endswith("…")
    assert len(last_line) <= len("assistant: ") + 601


def test_full_conversation_recap_reads_the_summary(dummy_settings_env, monkeypatch):
    service = AskService()
    seen: dict = {}

    def _fake_classify(
        question, history_text="", attachments=None, practice_areas=None, persona=None
    ):
        return IntentClassification(
            intent=AskIntent.LEGAL,
            is_reformat_only=True,
            is_full_history_summary=True,
            is_greeting=False,
            language="Vietnamese",
            question_vi=question,
            retrieval_query_vi=question,
        )

    def _fake_summarize(question, transcript, reference_text):
        seen["transcript"] = transcript
        return "Tóm tắt."

    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(service.guard, "classify", _fake_classify)
    monkeypatch.setattr(service.generator, "summarize_conversation", _fake_summarize)
    service.app = service._build_graph()

    service.ask("tóm tắt cả cuộc trò chuyện", _pairs(3), history_summary="- Dữ kiện cũ")

    assert seen["transcript"].startswith(f"{SUMMARY_HEADER}\n- Dữ kiện cũ\n\nuser: Câu hỏi 1")


# --- /summarize-history -------------------------------------------------------


class _FakeUsage:
    prompt_token_count = 300
    candidates_token_count = 80
    thoughts_token_count = 0
    total_token_count = 380


class _FakeCandidate:
    finish_reason = "STOP"


class _FakeResponse:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = _FakeUsage()
        self.candidates = [_FakeCandidate()]


class _FakeModels:
    def __init__(self, text="- Tóm tắt mới", error=None):
        self.text = text
        self.error = error
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return _FakeResponse(self.text)


class _FakeClient:
    def __init__(self, models):
        self.models = models


def _client_with(monkeypatch, models):
    import src.services.generation_service as generation_module

    monkeypatch.setattr(
        generation_module, "build_genai_client", lambda provider: _FakeClient(models)
    )
    from src.main import app

    return TestClient(app)


def test_summarize_history_endpoint_merges_turns(dummy_settings_env, monkeypatch):
    models = _FakeModels("- Nợ lương 12 triệu từ 01/03/2026\n- Đã dẫn Điều 94 BLLĐ")
    client = _client_with(monkeypatch, models)

    response = client.post(
        "/summarize-history",
        json={
            "old_summary": "- Người dùng làm ở công ty X",
            "turns": [
                {"role": "user", "content": "Công ty nợ tôi 12 triệu từ 01/03/2026"},
                {"role": "assistant", "content": "Theo Điều 94 [[1]], công ty phải trả."},
            ],
            "language": "Vietnamese",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["summary"].startswith("- Nợ lương 12 triệu")
    assert body["token_usage"]["prompt_tokens"] == 300

    call = models.calls[0]
    from src.core.config import get_settings

    settings = get_settings()
    assert call["model"] == settings.intent_guard_model
    assert call["config"].max_output_tokens == settings.history_summary_max_output_tokens
    prompt = call["contents"]
    assert "- Người dùng làm ở công ty X" in prompt
    assert "user: Công ty nợ tôi 12 triệu từ 01/03/2026" in prompt
    assert "Theo Điều 94, công ty phải trả." in prompt
    assert str(settings.history_summary_max_words) in prompt


def test_summarize_history_endpoint_fails_without_a_summary(dummy_settings_env, monkeypatch):
    client = _client_with(monkeypatch, _FakeModels(error=RuntimeError("quota")))

    response = client.post(
        "/summarize-history",
        json={"old_summary": "- cũ", "turns": [{"role": "user", "content": "hỏi"}]},
    )

    assert response.status_code == 502


def test_summarize_history_endpoint_rejects_an_empty_reply(dummy_settings_env, monkeypatch):
    client = _client_with(monkeypatch, _FakeModels(text="   "))

    response = client.post(
        "/summarize-history",
        json={"turns": [{"role": "user", "content": "hỏi"}]},
    )

    assert response.status_code == 502


def test_summarize_history_endpoint_without_turns_keeps_the_old_summary(
    dummy_settings_env, monkeypatch
):
    models = _FakeModels()
    client = _client_with(monkeypatch, models)

    response = client.post("/summarize-history", json={"old_summary": "- cũ", "turns": []})

    assert response.json()["summary"] == "- cũ"
    assert models.calls == []


def test_a_full_length_summary_reaches_the_answer_prompt_uncut(dummy_settings_env, monkeypatch):
    from src.core.config import get_settings

    settings = get_settings()
    assert settings.history_summary_max_words == 500
    # ~1.6 tokens per Vietnamese word, +20% overshoot, + thinking budget.
    assert settings.history_summary_max_output_tokens >= int(
        settings.history_summary_max_words * 1.6 * 1.2
    ) + settings.intent_guard_thinking_budget

    service, seen = _service(monkeypatch)
    summary = " ".join(f"dữ-kiện-{n}" for n in range(600))
    service.ask("hỏi tiếp", _pairs(4), history_summary=summary)

    assert summary in seen["generate_history"]
    assert summary in seen["guard_history"]

