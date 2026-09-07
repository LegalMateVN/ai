"""Test _build_length_guidance (generation_service.py) — hướng dẫn độ dài
tự động quy đổi từ (max_output_tokens - thinking_budget), CỘNG THÊM
promptGuidance admin tự viết (không thay thế).

Cả 2 phải luôn nhất quán với sự thật đã kiểm chứng bằng test gọi Gemini API
thật: max_output_tokens là quỹ CHUNG cho thinking + câu trả lời, nên phần
CHẮC CHẮN còn lại cho câu trả lời là (max_output_tokens - thinking_budget),
không phải max_output_tokens một mình — nếu ai lỡ sửa công thức quay lại
kiểu cũ (dùng nguyên max_output_tokens), test dưới đây sẽ bắt được ngay.

Dùng dummy_settings_env (xem conftest.py) cho phần test qua GenerationService
— KHÔNG cần key Gemini thật, dùng fake client như các test token-limit khác.
"""

from src.services.generation_service import (
    GenerationService,
    _build_length_guidance,
)


def test_length_guidance_uses_remaining_budget_after_thinking():
    # thinking_budget=1024, max_output_tokens=2048 -> còn lại 1024 cho answer
    guidance = _build_length_guidance(
        thinking_budget=1024, max_output_tokens=2048, prompt_guidance=None
    )

    # Không được dựa trên nguyên max_output_tokens (2048) — nếu công thức
    # sai quay lại kiểu cũ, khoảng từ sẽ lớn hơn hẳn khoảng đúng dựa trên
    # phần còn lại (1024). Range đúng: round(1024*0.4)=410 .. round(1024*0.6)=614.
    assert "410-614 từ" in guidance


def test_length_guidance_scales_with_remaining_budget_not_raw_max_output():
    # Cùng max_output_tokens=4096, nhưng thinking_budget khác nhau -> phần
    # còn lại cho answer khác nhau -> khoảng từ PHẢI khác nhau. Nếu công
    # thức chỉ dựa trên max_output_tokens (bỏ qua thinking_budget), 2 câu
    # hướng dẫn này sẽ giống hệt nhau — test này bắt đúng lỗi đó.
    guidance_low_thinking = _build_length_guidance(
        thinking_budget=0, max_output_tokens=4096, prompt_guidance=None
    )
    guidance_high_thinking = _build_length_guidance(
        thinking_budget=3000, max_output_tokens=4096, prompt_guidance=None
    )

    assert guidance_low_thinking != guidance_high_thinking


def test_length_guidance_appends_custom_prompt_guidance():
    guidance = _build_length_guidance(
        thinking_budget=256,
        max_output_tokens=1024,
        prompt_guidance="Suy nghĩ đơn giản, đi thẳng vào trọng tâm.",
    )

    assert "Suy nghĩ đơn giản, đi thẳng vào trọng tâm." in guidance
    # Phần định lượng (số từ) vẫn phải còn — promptGuidance CỘNG THÊM chứ
    # không thay thế.
    assert "từ" in guidance


def test_length_guidance_without_custom_guidance_has_no_extra_text():
    guidance = _build_length_guidance(
        thinking_budget=256, max_output_tokens=1024, prompt_guidance=None
    )

    assert "Suy nghĩ" not in guidance


def test_length_guidance_ignores_blank_custom_guidance():
    guidance_none = _build_length_guidance(
        thinking_budget=256, max_output_tokens=1024, prompt_guidance=None
    )
    guidance_blank = _build_length_guidance(
        thinking_budget=256, max_output_tokens=1024, prompt_guidance="   "
    )

    assert guidance_none == guidance_blank


def test_length_guidance_stays_valid_when_thinking_budget_exceeds_max_output():
    # Trần chặn ở backend (assertValidTokenBudget) không cho phép cấu hình
    # này lọt qua admin panel, nhưng AI service tự nó vẫn phải trả về hướng
    # dẫn hợp lệ (không âm/không rỗng) nếu lỡ nhận giá trị bất thường —
    # phòng thủ ở tầng thấp nhất, không phụ thuộc validation tầng trên.
    guidance = _build_length_guidance(
        thinking_budget=5000, max_output_tokens=4096, prompt_guidance=None
    )

    assert "từ" in guidance


def test_length_guidance_generic_for_arbitrary_max_output_tokens():
    # Giá trị "lạ" không khớp bất kỳ mức low/medium/high nào đang seed sẵn —
    # khẳng định công thức là hàm thuần f(thinking_budget, max_output_tokens),
    # không tra bảng theo tên/id mức cụ thể nào.
    guidance = _build_length_guidance(
        thinking_budget=777, max_output_tokens=9999, prompt_guidance=None
    )

    assert "từ" in guidance


class _FakeUsageMetadata:
    prompt_token_count = 1
    candidates_token_count = 1
    thoughts_token_count = 0
    total_token_count = 2


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text
        self.usage_metadata = _FakeUsageMetadata()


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
        thinking_budget=256,
        max_output_tokens=1024,
        prompt_guidance="Suy nghĩ đơn giản.",
    )

    config = service.client.models.last_kwargs["config"]
    assert "Suy nghĩ đơn giản." in config.system_instruction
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
            thinking_budget=1024,
            max_output_tokens=8192,
            prompt_guidance="Phân tích sâu, đầy đủ.",
        )
    )

    config = service.client.models.last_kwargs["config"]
    assert "Phân tích sâu, đầy đủ." in config.system_instruction


def test_generate_answer_without_prompt_guidance_still_has_length_guidance(
    dummy_settings_env,
):
    service = GenerationService()
    service.client = _FakeClient("câu trả lời")

    service.generate_answer(
        question="câu hỏi",
        history_text="",
        reference_text="",
        thinking_budget=256,
        max_output_tokens=1024,
    )

    config = service.client.models.last_kwargs["config"]
    assert "từ" in config.system_instruction
