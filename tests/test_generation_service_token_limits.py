"""Test GenerationService áp đúng trần max_output_tokens tĩnh (config.py) cho
từng node LLM PHỤ (rewrite, translate, title, reformat) — khác với node
generate_answer chính, vốn nhận max_output_tokens qua tham số runtime do
ThinkingLevel (admin CRUD) quyết định, không phải trần tĩnh ở đây.

Cũng assert thinking_config.thinking_budget == 0 cho các node này — bug thật
đã xảy ra khi thêm max_output_tokens mà QUÊN tắt thinking: model bật thinking
mặc định khi thiếu thinking_config, token suy luận ẩn ăn vào cùng ngân sách
max_output_tokens, cắt cụt phần chữ hiển thị (title từng bị cắt còn 1 từ
"Nhiệm" trong thực tế). Test này khoá lại để không tái diễn.

Dùng dummy_settings_env (xem conftest.py) nên KHÔNG cần key Gemini thật —
genai.Client(api_key=...) không gọi mạng lúc khởi tạo. Thay self.client bằng
fake client ghi lại kwargs được truyền vào generate_content/
generate_content_stream để assert đúng config, không gọi Gemini thật.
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
    """Chỉ ghi lại kwargs của lệnh gọi gần nhất — không gọi Gemini thật."""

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

    # Ngôn ngữ khác Vietnamese để bắt buộc đi qua nhánh gọi Gemini (nhánh
    # Vietnamese trả thẳng, không gọi client) — xem translate_fixed_answer.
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
