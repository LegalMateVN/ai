"""Test IntentGuardService._classify_with_llm áp đúng trần
intent_guard_max_output_tokens (config.py) khi gọi Gemini.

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
