import pytest

from src.core.config import get_settings

# Các field Settings không có default (bắt buộc) — set giá trị giả để test
# không phụ thuộc file .env thật/key Gemini thật của máy dev.
_REQUIRED_DUMMY_ENV = {
    "GEMINI_API_KEY": "test-gemini-key",
    "POSTGRES_DB": "test_db",
    "POSTGRES_USER": "test_user",
    "POSTGRES_PASSWORD": "test_password",
    "MINIO_ACCESS_KEY": "test_access_key",
    "MINIO_SECRET_KEY": "test_secret_key",
}


@pytest.fixture
def dummy_settings_env(monkeypatch):
    """Set các biến môi trường bắt buộc bằng giá trị giả, không dùng .env thật
    của máy dev — genai.Client(api_key=...) không gọi mạng lúc khởi tạo nên
    key giả không sao, chỉ cần khác None/rỗng.
    """
    for key, value in _REQUIRED_DUMMY_ENV.items():
        monkeypatch.setenv(key, value)

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
