from enum import StrEnum


class GeminiProvider(StrEnum):
    # Authenticates with an AI Studio API key — billed against the AI
    # Studio prepay wallet.
    AI_STUDIO = "ai_studio"
    # Authenticates with a GCP project (ADC/service account) — billed
    # against Cloud Credit (e.g. a $300 trial), requires gcp_project_id
    # with the Vertex AI API enabled.
    VERTEX_AI = "vertex_ai"
