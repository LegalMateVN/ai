"""Test AskService._maybe_start_speculative_embed/_consume_speculative_embed
— cơ chế chạy embed SONG SONG với intent_guard cho trường hợp đơn giản/an
toàn (câu hỏi tiếng Việt, không phụ thuộc ngữ cảnh hội thoại trước đó), xem
latency-optimization-notes.md mục #7/#14.

Nguyên tắc test quan trọng nhất: ĐOÁN SAI không bao giờ được làm sai kết quả,
chỉ mất phần latency dự định tiết kiệm — mọi test "miss" bên dưới đều phải
verify _consume trả về None (bắt buộc _retrieve_node tự gọi embed_text lại
bình thường), không phải verify 1 giá trị sai nào khác.

Dùng dummy_settings_env (xem conftest.py) nên KHÔNG cần key Gemini/Postgres/
Minio thật.
"""

from src.services.ask_service import AskService


def test_vietnamese_question_without_context_words_starts_speculative_embed(
    dummy_settings_env, monkeypatch
):
    service = AskService()
    monkeypatch.setattr(
        service.embedder, "embed_text", lambda text: [0.1, 0.2, 0.3]
    )

    service._maybe_start_speculative_embed(
        "Bộ luật Hình sự có nhiệm vụ gì", history_text=""
    )

    assert service._speculative_embed is not None


def test_consume_hits_when_retrieval_query_matches_started_question(
    dummy_settings_env, monkeypatch
):
    service = AskService()
    calls: list[str] = []

    def _fake_embed(text: str) -> list[float]:
        calls.append(text)
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(service.embedder, "embed_text", _fake_embed)

    question = "Bộ luật Hình sự có nhiệm vụ gì"
    service._maybe_start_speculative_embed(question, history_text="")

    vector = service._consume_speculative_embed(question)

    assert vector == [0.1, 0.2, 0.3]
    # Chỉ gọi embed_text ĐÚNG 1 lần (lúc chạy nền) — consume không gọi lại.
    assert calls == [question]


def test_consume_misses_when_retrieval_query_differs_from_started_question(
    dummy_settings_env, monkeypatch
):
    """Guard dịch/rewrite ra khác câu hỏi gốc đã dùng để đoán trước (vd
    langdetect đoán nhầm, hoặc model chuẩn hoá lại câu hỏi) -> phải miss, để
    _retrieve_node tự embed lại câu ĐÚNG, không được trả nhầm vector của câu
    khác.
    """
    service = AskService()
    monkeypatch.setattr(
        service.embedder, "embed_text", lambda text: [0.1, 0.2, 0.3]
    )

    service._maybe_start_speculative_embed(
        "Bộ luật Hình sự có nhiệm vụ gì", history_text=""
    )

    vector = service._consume_speculative_embed("một câu hỏi hoàn toàn khác")

    assert vector is None


def test_non_vietnamese_question_does_not_start_speculative_embed(
    dummy_settings_env, monkeypatch
):
    service = AskService()
    called = False

    def _fake_embed(text: str) -> list[float]:
        nonlocal called
        called = True
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(service.embedder, "embed_text", _fake_embed)

    service._maybe_start_speculative_embed(
        "What are the duties defined in the Penal Code?", history_text=""
    )

    assert service._speculative_embed is None
    assert called is False


def test_context_dependent_question_does_not_start_speculative_embed(
    dummy_settings_env, monkeypatch
):
    """Câu hỏi có từ khoá phụ thuộc ngữ cảnh (CONTEXT_DEPENDENT_WORDS) ->
    question_vi rất có thể sẽ khác/cần rewrite -> không đáng đoán trước, bỏ
    qua ngay từ đầu thay vì tốn 1 lệnh embed gần như chắc chắn phí.
    """
    service = AskService()
    called = False

    def _fake_embed(text: str) -> list[float]:
        nonlocal called
        called = True
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(service.embedder, "embed_text", _fake_embed)

    service._maybe_start_speculative_embed("vậy còn mức phạt này", history_text="")

    assert service._speculative_embed is None
    assert called is False


def test_consume_without_any_started_speculation_returns_none(dummy_settings_env):
    service = AskService()

    assert service._consume_speculative_embed("bất kỳ câu hỏi nào") is None


def test_speculative_embed_error_is_swallowed_and_reported_as_miss(
    dummy_settings_env, monkeypatch
):
    """Lệnh embed đoán trước tự nó lỗi (network/quota) -> _consume phải trả
    None (không raise), để _retrieve_node tự thử lại bằng đường bình thường
    (có retry riêng trong EmbeddingService.embed_text).
    """
    service = AskService()

    def _raise(text: str) -> list[float]:
        raise RuntimeError("boom")

    monkeypatch.setattr(service.embedder, "embed_text", _raise)

    question = "Bộ luật Hình sự có nhiệm vụ gì"
    service._maybe_start_speculative_embed(question, history_text="")

    assert service._consume_speculative_embed(question) is None


def test_consume_clears_state_so_it_is_only_used_once(dummy_settings_env, monkeypatch):
    service = AskService()
    monkeypatch.setattr(
        service.embedder, "embed_text", lambda text: [0.1, 0.2, 0.3]
    )

    question = "Bộ luật Hình sự có nhiệm vụ gì"
    service._maybe_start_speculative_embed(question, history_text="")
    service._consume_speculative_embed(question)

    assert service._speculative_embed is None
    assert service._consume_speculative_embed(question) is None
