import pytest

from src.core.config import get_settings

# Settings fields with no default (required) — set to fake values so tests
# don't depend on the dev machine's real .env file/real Gemini key.
_REQUIRED_DUMMY_ENV = {
    "GEMINI_API_KEY": "test-gemini-key",
    "POSTGRES_DB": "test_db",
    "POSTGRES_USER": "test_user",
    "POSTGRES_PASSWORD": "test_password",
    "MINIO_ACCESS_KEY": "test_access_key",
    "MINIO_SECRET_KEY": "test_secret_key",
    # Web search off unless a test turns it on with a fake client — the
    # dev machine's .env may hold a real Tavily key.
    "TAVILY_API_KEY": "",
}


@pytest.fixture
def dummy_settings_env(monkeypatch):
    """Sets the required environment variables to fake values, without
    using the dev machine's real .env — genai.Client(api_key=...) makes no
    network call at construction, so a fake key is fine, it just needs to
    be non-None/non-empty.
    """
    for key, value in _REQUIRED_DUMMY_ENV.items():
        monkeypatch.setenv(key, value)

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
