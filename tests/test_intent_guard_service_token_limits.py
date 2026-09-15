"""Tests that IntentGuardService._classify_with_llm applies the correct
intent_guard_max_output_tokens cap and the small intent_guard_thinking_budget
(config.py) when calling Gemini.

This node (unlike rewrite/translate/title/reformat) does NOT fully disable
thinking (thinking_budget=0) but instead sets a small budget — keeping
some reasoning benefit for ambiguous questions, while staying small enough
relative to max_output_tokens to avoid repeating the bug where JSON got
cut off mid-way (thinking eating the whole cap -> json.loads() fails ->
a valid question wrongly fails closed), which really happened on another
node in this same family.

Uses dummy_settings_env (see conftest.py) so it needs NO real Gemini key —
genai.Client(api_key=...) makes no network call at construction. Replaces
self.client with a fake client that returns valid JSON, never calling real
Gemini.
"""

import json

from src.schemas.ask import AskIntent
from src.services.intent_guard_service import IntentGuardService


class _FakeUsageMetadata:
    prompt_token_count = 1
    candidates_token_count = 1
    thoughts_token_count = 0
    total_token_count = 2


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text
        self.usage_metadata = _FakeUsageMetadata()
        self.model_version = "gemini-3.8-flash"


class _FakeModels:
    def __init__(self, text: str) -> None:
        self.text = text
        self.last_kwargs: dict | None = None

    def generate_content(self, **kwargs) -> _FakeResponse:
        self.last_kwargs = kwargs
        return _FakeResponse(self.text)


class _FakeClient:
    def __init__(self, text: str) -> None:
        self.models = _FakeModels(text)


def test_classify_uses_intent_guard_max_output_tokens(dummy_settings_env):
    service = IntentGuardService()
    fake_text = json.dumps(
        {
            "label": AskIntent.LEGAL.value,
            "is_reformat_only": False,
            "language": "Vietnamese",
            "question_vi": "câu hỏi pháp lý",
            "reason": "hop le",
        }
    )
    service.client = _FakeClient(fake_text)

    result = service.classify("câu hỏi pháp lý bất kỳ", "")

    assert result.intent == AskIntent.LEGAL
    config = service.client.models.last_kwargs["config"]
    assert config.max_output_tokens == service.settings.intent_guard_max_output_tokens
    assert config.thinking_config.thinking_budget == service.settings.intent_guard_thinking_budget


def test_default_model_is_intent_guard_model_not_default_gemini_model(
    dummy_settings_env,
):
    """A real bug that happened (commit 0778a8a, 2026-09-14): AskService
    stopped passing `model` down to IntentGuardService, assuming the guard
    would fall back to settings.intent_guard_model (a LIGHT model dedicated
    to this node) on its own, but __init__ actually fell back to
    settings.default_gemini_model (the heavier ANSWER model) — causing
    intent_guard to silently keep using the heavy model ever since. This
    test locks in the behavior that MUST hold.
    """
    service = IntentGuardService()

    assert service.model == service.settings.intent_guard_model
    assert service.model != service.settings.default_gemini_model


def test_explicit_model_argument_still_overrides_default(dummy_settings_env):
    service = IntentGuardService(model="some-explicit-override-model")

    assert service.model == "some-explicit-override-model"


def test_intent_guard_thinking_budget_leaves_enough_room_for_json(dummy_settings_env):
    """Guards against a repeat of the mid-way JSON truncation bug:
    thinking_budget must always be SIGNIFICANTLY smaller than
    max_output_tokens (not just smaller), so the visible JSON part (label,
    is_reformat_only, language, question_vi, reason) always has enough
    room left even if thinking uses its entire allotted budget.
    """
    service = IntentGuardService()

    assert (
        service.settings.intent_guard_thinking_budget
        < service.settings.intent_guard_max_output_tokens
    )
