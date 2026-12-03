from functools import lru_cache

from google import genai
from google.genai import types

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider


def build_genai_client(provider: GeminiProvider) -> genai.Client:
    """Returns the genai.Client shared by every service that calls Gemini —
    a single place that decides whether to authenticate via an AI Studio
    API key or Vertex AI, so switching billing channel (admin picks it on
    the NestJS management page, sent with every request via the
    gemini_provider field — see AskRequest/GenerateTitleRequest) doesn't
    require editing every service. The model-call payload/logic
    (models.generate_content, contents, config...) stays 100% identical in
    both modes — only the Client construction differs.

    The Client is ACTUALLY cached (see _get_or_create_client) — real
    measurement showed genai.Client() takes ~400-600ms to construct (not a
    network call, it still costs that much every time), and previously
    IntentGuardService/EmbeddingService/GenerationService each created
    their OWN Client per request even though they usually share one
    provider — see latency-optimization-notes.md.

    Still prints a log line EVERY CALL (not just on a cache miss) — this
    log line exists for a specific reason: a real incident once happened
    where an admin switched provider in the management UI but billing kept
    hitting the old AI Studio wallet, and it was only caught by reading the
    log against the request timeline. Caching the Client must not lose the
    ability to verify "which request actually went through which channel".
    """
    settings = get_settings()
    if provider == GeminiProvider.VERTEX_AI:
        print(
            f"[genai_client] provider=vertex_ai project={settings.gcp_project_id} "
            f"location={settings.gcp_location}"
        )
    else:
        print("[genai_client] provider=ai_studio (api_key)")
    return _get_or_create_client(provider)


@lru_cache(maxsize=None)
def _get_or_create_client(provider: GeminiProvider) -> genai.Client:
    """The part that ACTUALLY costs ~400-600ms, cached per provider — there
    are only ever 2 possible provider values, so the cache never grows
    unbounded. get_settings() is already @lru_cache'd too (settings don't
    change across requests within the same process run — changing the API
    key/project requires a restart, not a runtime reload), so caching per
    provider alone is enough, no need to factor settings into the key.
    """
    settings = get_settings()
    http_options = types.HttpOptions(
        timeout=int(settings.gemini_request_timeout_seconds * 1000),
        headers={"X-Server-Timeout": str(settings.gemini_server_timeout_seconds)},
    )
    if provider == GeminiProvider.VERTEX_AI:
        return genai.Client(
            vertexai=True,
            project=settings.gcp_project_id,
            location=settings.gcp_location,
            http_options=http_options,
        )
    return genai.Client(api_key=settings.gemini_api_key, http_options=http_options)
