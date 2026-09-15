"""Test IntentGuardService._classify_with_llm áp đúng trần
intent_guard_max_output_tokens và ngân sách thinking nhỏ
intent_guard_thinking_budget (config.py) khi gọi Gemini.

Node này (khác với rewrite/translate/title/reformat) KHÔNG tắt hẳn thinking
(thinking_budget=0) mà để một ngân sách nhỏ — giữ lại phần lợi ích suy luận
cho câu hỏi mập mờ, nhưng đủ nhỏ so với max_output_tokens để không tái diễn
bug JSON bị cắt giữa chừng (thinking ăn hết trần -> json.loads() lỗi ->
fail-closed nhầm câu hỏi hợp lệ) từng xảy ra thật ở node khác cùng nhóm.

Dùng dummy_settings_env (xem conftest.py) nên KHÔNG cần key Gemini thật —
genai.Client(api_key=...) không gọi mạng lúc khởi tạo. Thay self.client bằng
fake client trả JSON hợp lệ, không gọi Gemini thật.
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
    """Bug thật đã xảy ra (commit 0778a8a, 2026-09-14): AskService ngừng
    truyền `model` xuống IntentGuardService với giả định guard tự fallback về
    settings.intent_guard_model (model NHẸ, riêng cho node này), nhưng
    __init__ lại fallback nhầm về settings.default_gemini_model (model TRẢ
    LỜI, nặng hơn) — khiến intent_guard âm thầm dùng lại model nặng suốt từ
    lúc đó. Test này khoá lại đúng hành vi PHẢI có.
    """
    service = IntentGuardService()

    assert service.model == service.settings.intent_guard_model
    assert service.model != service.settings.default_gemini_model


def test_explicit_model_argument_still_overrides_default(dummy_settings_env):
    service = IntentGuardService(model="some-explicit-override-model")

    assert service.model == "some-explicit-override-model"


def test_intent_guard_thinking_budget_leaves_enough_room_for_json(dummy_settings_env):
    """Bảo vệ chống tái diễn bug JSON bị cắt giữa chừng: thinking_budget phải
    luôn nhỏ hơn HẲN max_output_tokens (không phải chỉ nhỏ hơn), để phần JSON
    hiển thị (label, is_reformat_only, language, question_vi, reason) luôn
    còn đủ chỗ dù thinking dùng hết ngân sách được cấp.
    """
    service = IntentGuardService()

    assert (
        service.settings.intent_guard_thinking_budget
        < service.settings.intent_guard_max_output_tokens
    )
