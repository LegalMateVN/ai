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


@pytest.fixture(autouse=True)
def no_real_clarify_decision(monkeypatch, request):
    """The clarify decision (GenerationService.decide_clarify) is a real
    Gemini call AskService starts on its own whenever a turn may clarify —
    in tests that stub only the answer model it would go to the network
    with a fake key. Default: "answer now", instantly. Tests of the
    decision itself opt out with @pytest.mark.real_clarify_decision.
    """
    if request.node.get_closest_marker("real_clarify_decision"):
        return
    from src.services.generation_service import ClarifyDecision, GenerationService

    monkeypatch.setattr(
        GenerationService, "decide_clarify", lambda self, *a, **k: ClarifyDecision()
    )


@pytest.fixture(autouse=True)
def no_real_conditions_query(monkeypatch, request):
    """AskService starts the conditions search (a lite Gemini call) on
    every turn, in the background — with a fake key it would go to the
    network. Default: no query, instantly. Tests of the call itself opt
    out with @pytest.mark.real_conditions_query."""
    if request.node.get_closest_marker("real_conditions_query"):
        return
    from src.schemas.token_usage import TokenUsage
    from src.services.conditions_query_service import ConditionsQueryService

    monkeypatch.setattr(
        ConditionsQueryService, "write", lambda self, *a, **k: ("", TokenUsage())
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "real_clarify_decision: keep GenerationService.decide_clarify unstubbed",
    )
    config.addinivalue_line(
        "markers",
        "real_conditions_query: keep ConditionsQueryService.write unstubbed",
    )
    config.addinivalue_line(
        "markers",
        "real_web_query: keep WebQueryService.write unstubbed",
    )


@pytest.fixture(autouse=True)
def no_real_web_query(monkeypatch, request):
    """AskService asks WebQueryService (a lite Gemini call) to write the web
    query of a turn with a file or a person's name — with a fake key it
    would go to the network. Default: the question itself, nobody named, a
    law question ("xu_ly"). Tests that need a reading set their own
    (tests/test_web_query.py); tests of the call opt out with
    @pytest.mark.real_web_query."""
    if request.node.get_closest_marker("real_web_query"):
        return
    from src.schemas.token_usage import TokenUsage
    from src.services.web_query_service import WebQuery, WebQueryService

    monkeypatch.setattr(
        WebQueryService,
        "write",
        lambda self, question, *a, **k: (WebQuery(query=question), TokenUsage()),
    )
