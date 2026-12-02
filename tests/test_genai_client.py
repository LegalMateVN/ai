"""The shared Gemini client's timeouts: how long to wait for data, and how
long Gemini may take in all (the SDK sends the first as the second unless
told otherwise, which cut long answers off mid-stream)."""

from src.core import genai_client
from src.core.gemini_provider import GeminiProvider


def test_waiting_for_data_is_not_the_deadline_of_the_whole_call(
    dummy_settings_env, monkeypatch
):
    monkeypatch.setenv("GEMINI_REQUEST_TIMEOUT_SECONDS", "90")
    monkeypatch.setenv("GEMINI_SERVER_TIMEOUT_SECONDS", "400")
    genai_client.get_settings.cache_clear()
    genai_client._get_or_create_client.cache_clear()

    client = genai_client.build_genai_client(GeminiProvider.AI_STUDIO)
    options = client._api_client._http_options
    request = client._api_client._build_request("post", "models/x", {}, None)

    assert options.timeout == 90_000
    assert request.headers["X-Server-Timeout"] == "400"
    genai_client._get_or_create_client.cache_clear()
