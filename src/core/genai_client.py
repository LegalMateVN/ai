from google import genai

from src.core.config import Settings
from src.core.gemini_provider import GeminiProvider


def build_genai_client(settings: Settings, provider: GeminiProvider) -> genai.Client:
    """Tạo genai.Client dùng chung cho mọi service gọi Gemini — 1 chỗ duy
    nhất quyết định xác thực qua AI Studio API key hay Vertex AI, để đổi kênh
    billing (admin chọn ở trang quản trị NestJS, gửi kèm mỗi request qua
    field gemini_provider — xem AskRequest/GenerateTitleRequest) không phải
    sửa từng service. Payload/logic gọi model (models.generate_content,
    contents, config...) giữ nguyên 100% ở cả 2 chế độ — chỉ khác cách khởi
    tạo Client.
    """
    # In rõ provider + auth path thật sự dùng cho MỖI client tạo ra — không
    # có log này thì không cách nào xác minh từ ngoài request nào thật sự đi
    # qua kênh nào (đã xảy ra thật: user đổi provider ở admin UI nhưng billing
    # vẫn trừ ví AI Studio, cần bằng chứng chứ không đoán qua log mơ hồ).
    if provider == GeminiProvider.VERTEX_AI:
        print(
            f"[genai_client] provider=vertex_ai project={settings.gcp_project_id} "
            f"location={settings.gcp_location}"
        )
        return genai.Client(
            vertexai=True,
            project=settings.gcp_project_id,
            location=settings.gcp_location,
        )
    print("[genai_client] provider=ai_studio (api_key)")
    return genai.Client(api_key=settings.gemini_api_key)
