import time

from google.genai import types

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider
from src.core.genai_client import build_genai_client
from src.schemas.token_usage import TokenUsage


class EmbeddingService:
    def __init__(self, provider: GeminiProvider | None = None) -> None:
        self.settings = get_settings()
        self.client = build_genai_client(
            self.settings, provider or self.settings.default_gemini_provider
        )
        self.last_usage = TokenUsage()

    def embed_text(self, text: str) -> list[float]:
        wait_seconds = self.settings.embedding_initial_retry_seconds

        for attempt in range(1, self.settings.embedding_max_retries + 1):
            try:
                response = self.client.models.embed_content(
                    model=self.settings.embedding_model,
                    contents=text,
                    config=types.EmbedContentConfig(
                        output_dimensionality=self.settings.embedding_dimensions,
                    ),
                )

                billable_characters = (
                    response.metadata.billable_character_count
                    if response.metadata
                    else None
                )
                self.last_usage = TokenUsage(
                    embedding_characters=billable_characters or 0
                )

                return list(response.embeddings[0].values)

            except Exception as exc:
                error_text = str(exc)

                should_retry = (
                    "429" in error_text
                    or "RESOURCE_EXHAUSTED" in error_text
                    or "503" in error_text
                    or "UNAVAILABLE" in error_text
                )

                if should_retry and attempt < self.settings.embedding_max_retries:
                    print(
                        f"Embedding failed on attempt {attempt}/"
                        f"{self.settings.embedding_max_retries}. "
                        f"Retrying after {wait_seconds} seconds..."
                    )
                    time.sleep(wait_seconds)
                    wait_seconds *= 2
                    continue

                raise

        raise RuntimeError("Unable to generate embedding after retries.")