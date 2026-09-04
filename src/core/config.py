from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "LegalMateVN AI Service"
    app_env: str = "development"
    app_host: str = "localhost"
    app_port: int = 8000

    ocr_lang: str = "vie+eng"
    pdf_text_min_chars: int = 20
    tesseract_cmd: str | None = None
    poppler_path: str | None = None

    gemini_api_key: str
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

    generation_model: str = "gemini-2.5-flash"
    generation_temperature: float = 0.3
    chat_history_max_turns: int = 5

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
