import time

from google import genai
from google.genai import types

from src.core.config import get_settings


class EmbeddingService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = genai.Client(api_key=self.settings.gemini_api_key)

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