from functools import lru_cache

from google import genai

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider


def build_genai_client(provider: GeminiProvider) -> genai.Client:
    """Trả về genai.Client dùng chung cho mọi service gọi Gemini — 1 chỗ duy
    nhất quyết định xác thực qua AI Studio API key hay Vertex AI, để đổi kênh
    billing (admin chọn ở trang quản trị NestJS, gửi kèm mỗi request qua
    field gemini_provider — xem AskRequest/GenerateTitleRequest) không phải
    sửa từng service. Payload/logic gọi model (models.generate_content,
    contents, config...) giữ nguyên 100% ở cả 2 chế độ — chỉ khác cách khởi
    tạo Client.

    Client THẬT SỰ được cache lại (xem _get_or_create_client) — đo thật
    genai.Client() tốn ~400-600ms để khởi tạo (không phải network call, vẫn
    tốn ngần đó thời gian mỗi lần), và trước đây IntentGuardService/
    EmbeddingService/GenerationService đều tự tạo Client RIÊNG cho mỗi
    request dù thường dùng chung 1 provider — xem latency-optimization-notes.md.

    Vẫn in log MỖI LẦN GỌI (không chỉ lúc cache miss) — dòng log này tồn tại
    vì lý do cụ thể: từng có sự cố thật, admin đổi provider ở giao diện quản
    trị nhưng billing vẫn trừ ví AI Studio cũ, phải nhìn log theo timeline
    request mới phát hiện ra. Cache lại Client không được phép làm mất khả
    năng xác minh "request nào thật sự đi qua kênh nào" đó.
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
    """Phần THẬT SỰ tốn ~400-600ms, cache theo provider — chỉ có đúng 2 giá
    trị provider khả dĩ nên cache không bao giờ phình to. get_settings()
    cũng đã @lru_cache sẵn (settings không đổi giữa các request trong cùng 1
    lần chạy process — đổi API key/project phải khởi động lại, không phải
    reload runtime), nên cache theo mỗi provider là đủ, không cần tính tới
    settings trong key.
    """
    settings = get_settings()
    if provider == GeminiProvider.VERTEX_AI:
        return genai.Client(
            vertexai=True,
            project=settings.gcp_project_id,
            location=settings.gcp_location,
        )
    return genai.Client(api_key=settings.gemini_api_key)
