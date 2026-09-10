from enum import StrEnum


class GeminiProvider(StrEnum):
    # Xác thực bằng API key AI Studio — trừ tiền vào ví Prepay AI Studio.
    AI_STUDIO = "ai_studio"
    # Xác thực bằng project GCP (ADC/service account) — trừ vào Cloud Credit
    # (vd gói dùng thử $300), cần gcp_project_id đã bật Vertex AI API.
    VERTEX_AI = "vertex_ai"
