from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

from src.core.gemini_provider import GeminiProvider


class Settings(BaseSettings):
    app_name: str = "LegalMateVN AI Service"
    app_env: str = "development"
    app_host: str = "localhost"
    app_port: int = 8000

    ocr_lang: str = "vie+eng"
    pdf_text_min_chars: int = 20
    tesseract_cmd: str | None = None
    poppler_path: str | None = None

    # Bắt buộc khi có request dùng provider AI_STUDIO (mặc định). Provider
    # VERTEX_AI không cần key này — xác thực bằng ADC (gcloud auth
    # application-default login) hoặc GOOGLE_APPLICATION_CREDENTIALS — xem
    # build_genai_client (src/core/genai_client.py).
    gemini_api_key: str | None = None
    # Provider dùng khi caller (NestJS) không gửi field gemini_provider —
    # bảo toàn hành vi cũ cho các request/script chưa cập nhật. NestJS resolve
    # provider thật từ bảng GeminiProviderSettings (admin đổi live, không cần
    # redeploy AI service) rồi gửi kèm mỗi request /ask, /titles — xem
    # AskRequest.gemini_provider, GenerateTitleRequest.gemini_provider.
    default_gemini_provider: GeminiProvider = GeminiProvider.AI_STUDIO
    # Chỉ cần khi có request dùng provider VERTEX_AI — project đã bật Vertex
    # AI API + xác thực ADC trên máy/server chạy service này.
    gcp_project_id: str | None = None
    gcp_location: str = "us-central1"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    embedding_max_retries: int = 5
    embedding_initial_retry_seconds: int = 20

    guard_max_retries: int = 3
    guard_initial_retry_seconds: int = 5

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str
    postgres_user: str
    postgres_password: str
    postgres_vector_dimensions: int = 768

    elasticsearch_url: str = "http://localhost:9200"
    elasticsearch_index: str = "legal_hybrid_index"

    minio_endpoint: str = "localhost:9000"
    minio_access_key: str
    minio_secret_key: str
    minio_bucket: str = "legal-documents"
    minio_secure: bool = False

    # Model dùng khi caller (NestJS) không gửi field gemini_model trong
    # request — giá trị thật do admin chọn RIÊNG cho từng provider ở trang
    # quản trị (GeminiProviderSettings.aiStudioModel/vertexAiModel), gửi kèm
    # mỗi request /ask, /titles, có hiệu lực ngay không cần redeploy AI
    # service — xem GenerationService.
    default_gemini_model: str = "gemini-3.8-flash"
    # Model RIÊNG cho intent_guard — trước đây dùng chung default_gemini_model
    # (model admin chọn cho CHẤT LƯỢNG câu trả lời), nhưng phân loại
    # LEGAL/UNSAFE/OUT_OF_SCOPE + dịch câu hỏi không cần model mạnh bằng model
    # sinh câu trả lời chính, mà node này chạy trên 100% request và luôn đứng
    # đầu pipeline (chặn mọi node sau) — xem latency-optimization-notes.md,
    # đo thật intent_guard chiếm ~2.8s (p50)/8.1s (p90) mỗi request. Đổi sang
    # bản "-lite" nhanh hơn đáng kể, không ảnh hưởng chất lượng câu trả lời
    # cuối (model đó không đụng vào). AskService vẫn cho phép override qua
    # tham số model của IntentGuardService nếu sau này cần.
    intent_guard_model: str = "gemini-3.5-flash-lite"
    generation_temperature: float = 0.3
    chat_history_max_turns: int = 5

    # Trần max_output_tokens cho các node LLM PHỤ (không phải node sinh câu
    # trả lời chính — node đó dùng ThinkingLevel.maxOutputTokens do admin cấu
    # hình runtime, xem GenerationService.generate_answer). Chỉ cần một trần
    # tĩnh để chặn Gemini sinh output vượt kỳ vọng (tốn token/tiền/latency)
    # khi model đi lệch hướng — không cần admin tune runtime như node chính.
    #
    # intent_guard trả JSON có field question_vi CHỨA NGUYÊN VĂN bản dịch câu
    # hỏi người dùng (không phải output ngắn cố định) — FE không giới hạn độ
    # dài câu hỏi, nên cần trần rộng để câu hỏi dài (mô tả tình huống nhiều
    # câu) không bị cắt giữa JSON. Cắt giữa chừng -> json.loads() lỗi -> rơi
    # vào nhánh fail-closed (SERVICE_UNAVAILABLE) ngay cả khi câu hỏi hợp lệ.
    intent_guard_max_output_tokens: int = 2048
    # intent_guard là node duy nhất trong nhóm này KHÔNG tắt hẳn thinking
    # (thinking_budget=0) — trước đây (khi chưa giới hạn max_output_tokens)
    # node luôn ngầm dùng thinking mặc định của Gemini, có thể đã góp phần
    # vào độ chính xác phân loại các câu hỏi mập mờ (vd câu hỏi luật lao động
    # hỏi kiểu thân mật — xem commit fix(intent_guard) cũ). Đặt một ngân sách
    # NHỎ thay vì 0 để vẫn giữ được phần đó, nhưng đủ nhỏ so với
    # intent_guard_max_output_tokens để không tái diễn bug JSON bị cắt giữa
    # chừng (thinking ăn hết trần) từng gây fail-closed nhầm câu hỏi hợp lệ.
    intent_guard_thinking_budget: int = 256
    # Tương tự: câu hỏi viết lại có thể dài nếu gộp nhiều ngữ cảnh lịch sử
    # hội thoại, không chỉ là 1 câu ngắn.
    rewrite_max_output_tokens: int = 1024
    title_max_output_tokens: int = 64
    # Reformat có thể dài tương đương câu trả lời gốc (người dùng chỉ đổi
    # định dạng/ngôn ngữ, không đổi độ dài nội dung) nên dùng chung mức trần
    # với default của generate_answer thay vì giới hạn ngắn như các node khác.
    reformat_max_output_tokens: int = 2048
    translate_fixed_answer_max_output_tokens: int = 512

    retrieval_top_k: int = 5
    retrieval_knn_k: int = 10
    retrieval_num_candidates: int = 50
    retrieval_rrf_k: int = 60
    retrieval_min_rrf_score: float = 0.015

    # Tắt mặc định (opt-in) — bật bằng RERANK_ENABLED=true sau khi có
    # COHERE_API_KEY và đã test xong chất lượng/latency.
    rerank_enabled: bool = False
    cohere_api_key: str | None = None
    rerank_model: str = "rerank-v3.5"
    # Số chunk lấy thô từ hybrid_search trước khi rerank — rộng hơn
    # retrieval_top_k để reranker có nhiều lựa chọn hơn RRF thô.
    rerank_candidate_pool_size: int = 20
    rerank_timeout_seconds: float = 4.0
    # Ngưỡng relevance_score (thang 0-1 của Cohere) tối thiểu để giữ lại một
    # chunk sau rerank — mặc định 0.0 (không lọc gì, giữ hành vi cũ). Chỉ có
    # tác dụng khi rerank_enabled=true.
    rerank_min_relevance_score: float = 0.0

    # Ghi thời gian chạy thật của từng node trong graph LangGraph ra file
    # JSONL cục bộ (KHÔNG chứa nội dung câu hỏi/câu trả lời) để tổng hợp số
    # liệu vận hành thật cho báo cáo — xem scripts/print_node_metrics.py.
    # Không gọi dịch vụ ngoài nào (không LangSmith), tắt được nếu cần.
    node_metrics_enabled: bool = True
    node_metrics_log_path: str = "logs/node_metrics.jsonl"
    # Tự xoay vòng khi vượt dung lượng này — tránh phình to vô hạn theo thời
    # gian (xem NodeMetricsRecorder._rotate). Tổng dung lượng tối đa trên đĩa
    # ~ node_metrics_max_bytes * (node_metrics_backup_count + 1).
    node_metrics_max_bytes: int = 5 * 1024 * 1024
    node_metrics_backup_count: int = 5

    # Chỉ dùng cho eval offline bằng dataset TỰ SOẠN (evals/run_eval.py) —
    # khác hẳn quyết định KHÔNG bật LangSmith tracing trên traffic thật vì lý
    # do bảo mật dữ liệu khách hàng (xem evals/dataset.py). Không set thì
    # evals/run_eval.py tự báo lỗi rõ ràng thay vì chạy rồi lỗi giữa chừng.
    langsmith_api_key: str | None = None
    langsmith_project: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
