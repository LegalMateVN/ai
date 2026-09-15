"""Tests _build_length_guidance (generation_service.py) — length guidance
based directly on `target_words` (the target word count, set from the
admin-chosen length preset — see ThinkingLevel.targetWords on the
backend), PLUS a fixed style fragment from the `style_key` enum (never
replacing it).

The old (max_output_tokens - thinking_budget) derivation is completely
gone — thinking now uses AUTOMATIC (thinking_budget=-1, see
generate_answer), so there's no specific thinking_budget left to subtract.
Really benchmarked: forcing a hard cap on thinking makes the model more
likely to get its thinking cut off mid-way than letting it be automatic
with a generous enough max_output_tokens cap.

Uses dummy_settings_env (see conftest.py) for the part testing through
GenerationService — needs NO real Gemini key, uses a fake client like the
other token-limit tests.
"""

from src.services.generation_service import (
    STYLE_PROMPT_FRAGMENTS,
    GenerationService,
    _build_length_guidance,
    _depth_guidance_for_words,
)


def test_depth_guidance_picks_concise_for_low_target_words():
    guidance = _depth_guidance_for_words(150)

    assert "đi thẳng vào trọng tâm" in guidance


def test_depth_guidance_picks_balanced_for_medium_target_words():
    guidance = _depth_guidance_for_words(300)

    assert "Cân bằng giữa ngắn gọn" in guidance


def test_depth_guidance_picks_deep_for_high_target_words():
    guidance = _depth_guidance_for_words(1200)

    assert "Phân tích sâu" in guidance


def test_length_guidance_includes_depth_guidance():
    guidance_low = _build_length_guidance(target_words=150, style_key=None)
    guidance_high = _build_length_guidance(target_words=1200, style_key=None)

    assert "đi thẳng vào trọng tâm" in guidance_low
    assert "Phân tích sâu" in guidance_high
    # 2 different targetWords levels -> the guidance sentence must differ
    # (not just the word count, the depth part too).
    assert guidance_low != guidance_high


def test_length_guidance_scales_with_target_words():
    guidance_small = _build_length_guidance(target_words=150, style_key=None)
    guidance_big = _build_length_guidance(target_words=1200, style_key=None)

    assert guidance_small != guidance_big


def test_length_guidance_range_brackets_target_words():
    # words_low = round(300*0.8) = 240, words_high = round(300*1.3) = 390 —
    # matches real benchmarking (the model usually slightly exceeds the
    # target, never falls short).
    guidance = _build_length_guidance(target_words=300, style_key=None)

    assert "240-390 từ" in guidance


def test_length_guidance_neutral_style_has_no_extra_text():
    guidance_none = _build_length_guidance(target_words=300, style_key=None)
    guidance_neutral = _build_length_guidance(
        target_words=300, style_key="neutral"
    )

    assert guidance_none == guidance_neutral
    for fragment in STYLE_PROMPT_FRAGMENTS.values():
        if fragment:
            assert fragment not in guidance_none


def test_length_guidance_appends_formal_style_fragment():
    guidance = _build_length_guidance(target_words=300, style_key="formal")

    assert STYLE_PROMPT_FRAGMENTS["formal"] in guidance
    # The quantitative part (word count) must still be there — style ADDS
    # ON TOP, it doesn't replace it.
    assert "từ" in guidance


def test_length_guidance_appends_friendly_style_fragment():
    guidance = _build_length_guidance(target_words=300, style_key="friendly")

    assert STYLE_PROMPT_FRAGMENTS["friendly"] in guidance


def test_length_guidance_unknown_style_key_falls_back_to_neutral():
    # An unknown/broken style_key (old data, an FE bug...) must not crash
    # the whole answer — treated as neutral, only losing the style part,
    # not the quantitative part.
    guidance = _build_length_guidance(target_words=300, style_key="nonsense")

    assert "từ" in guidance
    for fragment in STYLE_PROMPT_FRAGMENTS.values():
        if fragment:
            assert fragment not in guidance


class _FakeUsageMetadata:
    prompt_token_count = 1
    candidates_token_count = 1
    thoughts_token_count = 0
    total_token_count = 2


class _FakeCandidate:
    finish_reason = "STOP"


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text
        self.usage_metadata = _FakeUsageMetadata()
        self.candidates = [_FakeCandidate()]
        self.model_version = "gemini-3.8-flash"


class _FakeModels:
    def __init__(self, text: str = "câu trả lời") -> None:
        self.text = text
        self.last_kwargs: dict | None = None

    def generate_content(self, **kwargs) -> _FakeResponse:
        self.last_kwargs = kwargs
        return _FakeResponse(self.text)

    def generate_content_stream(self, **kwargs):
        self.last_kwargs = kwargs
        return iter([_FakeResponse(self.text)])


class _FakeClient:
    def __init__(self, text: str = "câu trả lời") -> None:
        self.models = _FakeModels(text)


def test_generate_answer_injects_length_guidance_into_system_instruction(
    dummy_settings_env,
):
    service = GenerationService()
    service.client = _FakeClient("câu trả lời")

    service.generate_answer(
        question="câu hỏi",
        history_text="",
        reference_text="",
        language="Vietnamese",
        target_words=150,
        max_output_tokens=4096,
        style_key="formal",
    )

    config = service.client.models.last_kwargs["config"]
    assert STYLE_PROMPT_FRAGMENTS["formal"] in config.system_instruction
    assert "từ" in config.system_instruction


def test_generate_answer_stream_injects_length_guidance_into_system_instruction(
    dummy_settings_env,
):
    service = GenerationService()
    service.client = _FakeClient("câu trả lời")

    list(
        service.generate_answer_stream(
            question="câu hỏi",
            history_text="",
            reference_text="",
            language="Vietnamese",
            target_words=1200,
            max_output_tokens=32768,
            style_key="friendly",
        )
    )

    config = service.client.models.last_kwargs["config"]
    assert STYLE_PROMPT_FRAGMENTS["friendly"] in config.system_instruction


def test_generate_answer_without_style_key_still_has_length_guidance(
    dummy_settings_env,
):
    service = GenerationService()
    service.client = _FakeClient("câu trả lời")

    service.generate_answer(
        question="câu hỏi",
        history_text="",
        reference_text="",
        target_words=150,
        max_output_tokens=4096,
    )

    config = service.client.models.last_kwargs["config"]
    assert "từ" in config.system_instruction


def test_generate_answer_always_uses_automatic_thinking_budget(
    dummy_settings_env,
):
    # A really-benchmarked issue: forcing a specific thinking_budget (even
    # a "safe" ratio) is more likely to cut the model's thinking off
    # mid-way than AUTOMATIC (-1) + a generous enough max_output_tokens —
    # the main generate node must ALWAYS use -1, regardless of any input.
    service = GenerationService()
    service.client = _FakeClient("câu trả lời")

    service.generate_answer(
        question="câu hỏi",
        history_text="",
        reference_text="",
        target_words=150,
        max_output_tokens=4096,
    )

    config = service.client.models.last_kwargs["config"]
    assert config.thinking_config.thinking_budget == -1
