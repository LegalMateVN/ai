"""Tests that GenerationService applies the correct static max_output_tokens
cap (config.py) to each SECONDARY LLM node (rewrite, translate, title,
reformat) — unlike the main generate_answer node, which gets
max_output_tokens via a runtime parameter decided by ThinkingLevel (admin
CRUD), not a static cap here.

Also asserts thinking_config.thinking_budget == 0 for these nodes — a real
bug happened when max_output_tokens was added but disabling thinking was
FORGOTTEN: the model enables thinking by default when thinking_config is
missing, and those hidden reasoning tokens eat into the same
max_output_tokens budget, truncating the visible text (a title was once
really truncated to the single word "Nhiệm"). This test locks that in so
it doesn't happen again.

Uses dummy_settings_env (see conftest.py) so it needs NO real Gemini key —
genai.Client(api_key=...) makes no network call at construction. Replaces
self.client with a fake client that records the kwargs passed into
generate_content/generate_content_stream, to assert the config is correct
without calling real Gemini.
"""

from src.services.generation_service import GenerationService


class _FakeUsageMetadata:
    prompt_token_count = 1
    candidates_token_count = 1
    thoughts_token_count = 0
    total_token_count = 2


class _FakeCandidate:
    finish_reason = "STOP"


class _FakeChunk:
    def __init__(self, text: str) -> None:
        self.text = text
        self.usage_metadata = _FakeUsageMetadata()
        self.candidates = [_FakeCandidate()]
        self.model_version = "gemini-3.8-flash"


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text
        self.usage_metadata = _FakeUsageMetadata()
        self.candidates = [_FakeCandidate()]
        self.model_version = "gemini-3.8-flash"


class _FakeModels:
    """Only records the most recent call's kwargs — never calls real
    Gemini."""

    def __init__(self, text: str = "ok") -> None:
        self.text = text
        self.last_kwargs: dict | None = None

    def generate_content(self, **kwargs) -> _FakeResponse:
        self.last_kwargs = kwargs
        return _FakeResponse(self.text)

    def generate_content_stream(self, **kwargs):
        self.last_kwargs = kwargs
        return iter([_FakeChunk(self.text)])


class _FakeClient:
    def __init__(self, text: str = "ok") -> None:
        self.models = _FakeModels(text)


def test_rewrite_query_uses_rewrite_max_output_tokens(dummy_settings_env):
    service = GenerationService()
    service.client = _FakeClient("câu hỏi viết lại")

    result = service.rewrite_query("câu hỏi gốc", "")

    assert result == "câu hỏi viết lại"
    config = service.client.models.last_kwargs["config"]
    assert config.max_output_tokens == service.settings.rewrite_max_output_tokens
    assert config.thinking_config.thinking_budget == 0


def test_translate_fixed_answer_uses_translate_max_output_tokens(dummy_settings_env):
    service = GenerationService()
    service.client = _FakeClient("translated text")

    # A non-Vietnamese language to force going through the Gemini-calling
    # branch (the Vietnamese branch returns directly, without calling the
    # client) — see translate_fixed_answer.
    result = service.translate_fixed_answer("văn bản gốc", "English")

    assert result == "translated text"
    config = service.client.models.last_kwargs["config"]
    assert (
        config.max_output_tokens
        == service.settings.translate_fixed_answer_max_output_tokens
    )
    assert config.thinking_config.thinking_budget == 0


def test_generate_title_uses_title_max_output_tokens(dummy_settings_env):
    service = GenerationService()
    service.client = _FakeClient("Tiêu đề ngắn gọn")

    result = service.generate_title("câu hỏi", "câu trả lời")

    assert result == "Tiêu đề ngắn gọn"
    config = service.client.models.last_kwargs["config"]
    assert config.max_output_tokens == service.settings.title_max_output_tokens
    assert config.thinking_config.thinking_budget == 0


def test_generate_title_stream_uses_title_max_output_tokens(dummy_settings_env):
    service = GenerationService()
    service.client = _FakeClient("Tiêu đề")

    list(service.generate_title_stream("câu hỏi", "câu trả lời"))

    config = service.client.models.last_kwargs["config"]
    assert config.max_output_tokens == service.settings.title_max_output_tokens
    assert config.thinking_config.thinking_budget == 0


def test_reformat_answer_uses_reformat_max_output_tokens(dummy_settings_env):
    service = GenerationService()
    service.client = _FakeClient("câu trả lời đã viết lại")

    result = service.reformat_answer("yêu cầu", "câu trả lời trước")

    assert result == "câu trả lời đã viết lại"
    config = service.client.models.last_kwargs["config"]
    assert config.max_output_tokens == service.settings.reformat_max_output_tokens
    assert config.thinking_config.thinking_budget == 0


def test_reformat_answer_stream_uses_reformat_max_output_tokens(dummy_settings_env):
    service = GenerationService()
    service.client = _FakeClient("câu trả lời")

    list(service.reformat_answer_stream("yêu cầu", "câu trả lời trước"))

    config = service.client.models.last_kwargs["config"]
    assert config.max_output_tokens == service.settings.reformat_max_output_tokens
    assert config.thinking_config.thinking_budget == 0
