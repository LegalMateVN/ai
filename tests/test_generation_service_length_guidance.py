"""Test _build_length_guidance (generation_service.py) — hướng dẫn độ dài
dựa trực tiếp trên `target_words` (số từ mục tiêu, gắn theo preset độ dài
admin chọn — xem ThinkingLevel.targetWords bên backend), CỘNG THÊM đoạn
phong cách cố định theo `style_key` enum (không thay thế).

Đã bỏ hẳn việc quy đổi từ (max_output_tokens - thinking_budget) — thinking
giờ dùng AUTOMATIC (thinking_budget=-1, xem generate_answer), không còn
thinking_budget cụ thể để trừ ra nữa. Đã benchmark thật: ép trần cứng cho
thinking dễ khiến model bị cắt suy nghĩ giữa chừng hơn là để tự động + trần
max_output_tokens đủ rộng.

Dùng dummy_settings_env (xem conftest.py) cho phần test qua GenerationService
— KHÔNG cần key Gemini thật, dùng fake client như các test token-limit khác.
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
    # 2 mức khác targetWords -> câu hướng dẫn phải khác nhau (không chỉ khác
    # số từ, còn khác cả phần độ sâu).
    assert guidance_low != guidance_high


def test_length_guidance_scales_with_target_words():
    guidance_small = _build_length_guidance(target_words=150, style_key=None)
    guidance_big = _build_length_guidance(target_words=1200, style_key=None)

    assert guidance_small != guidance_big


def test_length_guidance_range_brackets_target_words():
    # words_low = round(300*0.8) = 240, words_high = round(300*1.3) = 390 —
    # khớp đúng benchmark thật (model thường vượt nhẹ target, không thiếu).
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
    # Phần định lượng (số từ) vẫn phải còn — style CỘNG THÊM chứ không
    # thay thế.
    assert "từ" in guidance


def test_length_guidance_appends_friendly_style_fragment():
    guidance = _build_length_guidance(target_words=300, style_key="friendly")

    assert STYLE_PROMPT_FRAGMENTS["friendly"] in guidance


def test_length_guidance_unknown_style_key_falls_back_to_neutral():
    # style_key lạ/hỏng (dữ liệu cũ, bug FE...) không được làm crash cả câu
    # trả lời — coi như neutral, chỉ mất phần phong cách, không mất phần
    # định lượng.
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
    # Bug đã benchmark thật: ép thinking_budget cụ thể (kể cả tỉ lệ "an
    # toàn") dễ khiến model bị cắt suy nghĩ giữa chừng hơn AUTOMATIC (-1) +
    # max_output_tokens đủ rộng — node generate chính LUÔN phải dùng -1,
    # không phụ thuộc input nào.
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
