from langdetect import LangDetectException, detect


def detect_language_offline(text: str) -> str:
    """Đoán ngôn ngữ bằng thống kê n-gram cục bộ (thư viện langdetect), KHÔNG
    gọi mạng/LLM — dùng đúng lúc KHÔNG THỂ gọi Gemini để dịch (chính Gemini
    đang lỗi/hết quota, gọi thêm sẽ lỗi tiếp), chỉ để CHỌN 1 bản dịch tĩnh đã
    viết sẵn theo mã ISO 639-1 (xem AskService._security_fallback_node,
    AskService._service_unavailable_fallback_node,
    GenerationService._pick_fixed_error_answer) — không dùng để phân loại/
    suy luận nghiệp vụ, không phá tinh thần "độc lập LLM" của các nhánh gọi
    nó, và không mặc định tiếng Anh cho người hỏi bằng ngôn ngữ khác (hệ
    thống phục vụ đa ngôn ngữ). Trả "en" nếu không đoán được (text quá ngắn,
    toàn số/ký hiệu).
    """
    try:
        return detect(text)
    except LangDetectException:
        return "en"
