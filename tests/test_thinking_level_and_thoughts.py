"""Gemini thinking_level per request, and thought summaries streamed as
"status" lines while the answer model thinks."""

import time
from types import SimpleNamespace

import pytest

from src.api import ask as ask_api
from src.core.config import get_settings
from src.schemas.ask import UNSET_THINKING_LEVEL, AskIntent, AskRequest
from src.services.ask_service import AskService, thought_heading
from src.services.generation_service import (
    GenerationService,
    ThoughtSummary,
    _split_thought_parts,
    answer_thinking_config,
)
from src.services.intent_guard_service import IntentClassification


def test_thinking_level_maps_to_gemini_level():
    config = answer_thinking_config("gemini-3.8-flash", "low")
    assert str(config.thinking_level).endswith("LOW")
    assert config.thinking_budget is None


def test_no_level_or_old_model_keeps_automatic_budget():
    assert answer_thinking_config("gemini-3.8-flash", None).thinking_budget == -1
    # thinking_level only exists from Gemini 3 on.
    old = answer_thinking_config("gemini-2.5-flash", "low")
    assert old.thinking_budget == -1 and old.thinking_level is None


def test_include_thoughts_is_passed_through():
    assert answer_thinking_config("gemini-3.8-flash", "medium", True).include_thoughts
    assert answer_thinking_config("gemini-3.8-flash", None, True).include_thoughts


def _chunk(*parts):
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=list(parts)))],
        text=None,
    )


def test_split_thought_parts_separates_thoughts_from_answer():
    chunk = _chunk(
        SimpleNamespace(text="**Xem Điều 173**\n\nĐang đọc.", thought=True),
        SimpleNamespace(text="Theo Điều 173", thought=None),
    )
    assert _split_thought_parts(chunk) == (
        ["**Xem Điều 173**\n\nĐang đọc."],
        "Theo Điều 173",
    )


def test_split_thought_parts_falls_back_to_chunk_text():
    assert _split_thought_parts(SimpleNamespace(candidates=None, text="abc")) == (
        [],
        "abc",
    )


def test_thought_heading_takes_bold_heading_or_first_line():
    assert thought_heading("**Identifying Theft Penalties**\n\nI'm now…") == (
        "Identifying Theft Penalties"
    )
    assert thought_heading("Looking at Article 12\nmore") == "Looking at Article 12"
    assert len(thought_heading("x" * 200)) == 90


def _legal_guard(
    question, history_text="", attachments=None, practice_areas=None, persona=None
):
    return IntentClassification(
        intent=AskIntent.LEGAL,
        is_reformat_only=False,
        is_full_history_summary=False,
        is_greeting=False,
        language="Vietnamese",
        question_vi=question,
        retrieval_query_vi=question,
    )


def _service(monkeypatch, fake_stream):
    service = AskService()
    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(service, "_maybe_start_conditions_search", lambda *a: None)
    monkeypatch.setattr(service.guard, "classify", _legal_guard)
    monkeypatch.setattr(
        service,
        "_retrieve_node",
        lambda state: {"citations": [], "reference_text": "TÀI LIỆU 1", "hits": [1]},
    )
    monkeypatch.setattr(service, "_route_retrieval", lambda state: "co_du_lieu")
    monkeypatch.setattr(service, "_start_clarify_decision", lambda state: None)
    monkeypatch.setattr(service.generator, "generate_answer_stream", fake_stream)
    monkeypatch.setattr(
        service.generator, "translate_status", lambda text, language: f"VI:{text}"
    )
    return service


def test_stream_shows_translated_thoughts_as_status_and_passes_level(
    dummy_settings_env, monkeypatch
):
    get_settings.cache_clear()
    seen = {}

    def fake_stream(*args, thinking_level=None, **kwargs):
        seen["level"] = thinking_level
        yield ThoughtSummary("**Finding the article**\n\nbody")
        time.sleep(0.05)  # the translation runs off the answer's path
        yield ThoughtSummary("**Weighing the penalties**")
        yield "Theo Điều 173 Bộ luật Hình sự, người phạm tội bị phạt tù."

    service = _service(monkeypatch, fake_stream)
    events = list(service.ask_stream("Tội trộm cắp?", [], thinking_level="low"))

    assert seen["level"] == "low"
    statuses = [e["text"] for e in events if e["type"] == "status"]
    assert "VI:Finding the article" in statuses
    answer = "".join(e["text"] for e in events if e["type"] == "chunk")
    assert "Finding" not in answer and answer.startswith("Theo Điều 173")


def test_untranslatable_thought_shows_nothing(dummy_settings_env, monkeypatch):
    get_settings.cache_clear()

    def fake_stream(*args, **kwargs):
        yield ThoughtSummary("**Finding the article**")
        yield "Theo Điều 173 Bộ luật Hình sự, người phạm tội bị phạt tù."

    service = _service(monkeypatch, fake_stream)
    monkeypatch.setattr(
        service.generator, "translate_status", lambda text, language: None
    )
    events = list(service.ask_stream("Tội trộm cắp?", []))

    assert not any("Finding" in e.get("text", "") for e in events)


def test_generator_translate_status_returns_none_on_failure(dummy_settings_env):
    generator = GenerationService()

    def boom(**kwargs):
        raise RuntimeError("down")

    generator.client = SimpleNamespace(models=SimpleNamespace(generate_content=boom))
    assert generator.translate_status("Finding", "Vietnamese") is None


def test_status_text_follows_the_question_language():
    from src.services.ask_service import status_text

    assert status_text("web", "Vietnamese") == "Đang tìm kiếm trên web..."
    assert status_text("web", "English") == "Searching the web..."
    assert status_text("retrieve", "Japanese") == "Searching legal documents..."
    assert status_text("retrieve", None) == "Đang tra cứu văn bản pháp luật..."


def test_slow_translation_never_holds_the_answer(dummy_settings_env, monkeypatch):
    get_settings.cache_clear()

    def fake_stream(*args, **kwargs):
        for n in range(20):
            yield ThoughtSummary(f"**Step {n}**")
        yield "Theo Điều 173 Bộ luật Hình sự, người phạm tội bị phạt tù."

    service = _service(monkeypatch, fake_stream)
    monkeypatch.setattr(
        service.generator,
        "translate_status",
        lambda text, language: time.sleep(1) or f"VI:{text}",
    )
    started = time.perf_counter()
    events = list(service.ask_stream("Tội trộm cắp?", []))

    assert time.perf_counter() - started < 1
    assert "".join(e["text"] for e in events if e["type"] == "chunk").startswith("Theo")


# --- the level of a request that names none ---------------------------------


@pytest.mark.parametrize(
    ("body", "level"),
    [
        ({}, UNSET_THINKING_LEVEL),  # an older client
        ({"thinking_level": None}, None),  # the admin's "automatic"
        ({"thinking_level": "high"}, "high"),
    ],
)
def test_a_missing_level_is_not_the_admins_automatic(body, level):
    request = AskRequest.model_validate({"question": "q", **body})
    assert request.requested_thinking_level == level


@pytest.mark.parametrize(
    ("asked", "tokens", "expected"),
    [
        (UNSET_THINKING_LEVEL, 2048, ("medium", 16384)),
        (UNSET_THINKING_LEVEL, 30000, ("medium", 30000)),
        (None, 8192, (None, 8192)),  # automatic stays as it was
        ("low", 8192, ("low", 8192)),
    ],
)
def test_answer_limits(dummy_settings_env, asked, tokens, expected):
    get_settings.cache_clear()
    assert AskService()._answer_limits(asked, tokens) == expected


def test_default_level_can_be_turned_off(dummy_settings_env, monkeypatch):
    monkeypatch.setenv("ANSWER_DEFAULT_THINKING_LEVEL", "")
    get_settings.cache_clear()
    service = AskService()
    get_settings.cache_clear()
    assert service._answer_limits(UNSET_THINKING_LEVEL, 8192) == (None, 8192)


@pytest.mark.parametrize(
    ("options", "level"),
    [({}, "medium"), ({"thinking_level": None}, None), ({"thinking_level": "low"}, "low")],
)
def test_stream_gets_the_level(dummy_settings_env, monkeypatch, options, level):
    get_settings.cache_clear()
    seen = {}

    def fake_stream(*args, thinking_level="not passed", **kwargs):
        seen["level"] = thinking_level
        yield "Theo Điều 173 Bộ luật Hình sự, người phạm tội bị phạt tù."

    list(_service(monkeypatch, fake_stream).ask_stream("Tội trộm cắp?", [], **options))

    assert seen["level"] == level


def test_api_passes_the_admins_automatic(dummy_settings_env, monkeypatch):
    seen = []
    monkeypatch.setattr(
        AskService, "ask", lambda self, **kwargs: seen.append(kwargs["thinking_level"])
    )
    for body in ({}, {"thinking_level": None}, {"thinking_level": "medium"}):
        ask_api.ask(AskRequest.model_validate({"question": "q", **body}))

    assert seen == [UNSET_THINKING_LEVEL, None, "medium"]


@pytest.mark.parametrize(
    ("thoughts", "finish", "cut"),
    [
        (7863, "STOP", True),  # used up, though the answer fitted
        (300, "MAX_TOKENS", True),
        (4000, "STOP", False),
        (None, None, False),
    ],
)
def test_cut_off_thinking_is_noted(dummy_settings_env, capsys, thoughts, finish, cut):
    get_settings.cache_clear()
    generator = AskService().generator
    generator.last_finish_reason = finish
    generator._note_thinking_cut(SimpleNamespace(thoughts_token_count=thoughts), 8192)

    assert generator.last_thinking_cut is cut
    assert ("thinking cut" in capsys.readouterr().out) is cut
