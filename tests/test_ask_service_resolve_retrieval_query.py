"""Test AskService._resolve_retrieval_query sau khi gộp rewrite vào cùng lệnh
intent_guard (xem latency-optimization-notes.md mục #10) — đảm bảo:
1. Điều kiện "cần rewrite" (CONTEXT_DEPENDENT_WORDS) giữ NGUYÊN như trước.
2. Không cần rewrite -> trả thẳng question_vi, không đụng gì tới
   retrieval_query_vi.
3. Cần rewrite -> dùng retrieval_query_vi (đã tính sẵn từ intent_guard) thay
   vì tự gọi thêm 1 lệnh Gemini riêng (generator.rewrite_query).

Dùng dummy_settings_env (xem conftest.py) nên KHÔNG cần key Gemini/Postgres/
Minio thật — mọi service con chỉ tạo client, không gọi mạng lúc __init__.
"""

from src.services.ask_service import AskService


def test_no_rewrite_needed_returns_question_vi_unchanged(dummy_settings_env):
    service = AskService()

    result = service._resolve_retrieval_query(
        "Bộ luật Hình sự có nhiệm vụ gì",
        history_text="",
        retrieval_query_vi="không nên dùng tới giá trị này",
    )

    assert result == "Bộ luật Hình sự có nhiệm vụ gì"


def test_rewrite_needed_uses_retrieval_query_vi_from_guard(dummy_settings_env):
    service = AskService()

    result = service._resolve_retrieval_query(
        "vậy còn Điều 2 thì sao",
        history_text="user: Điều 1 Bộ luật Hình sự nói gì?",
        retrieval_query_vi="Điều 2 Bộ luật Hình sự quy định gì",
    )

    assert result == "Điều 2 Bộ luật Hình sự quy định gì"


def test_rewrite_needed_but_history_empty_does_not_trigger_rewrite(
    dummy_settings_env,
):
    """CONTEXT_DEPENDENT_WORDS khớp nhưng không có lịch sử hội thoại (vd lượt
    hỏi đầu tiên) -> không có gì để "giải quyết ngữ cảnh" -> giữ nguyên hành
    vi cũ, không rewrite.
    """
    service = AskService()

    result = service._resolve_retrieval_query(
        "vậy còn mức phạt này",
        history_text="",
        retrieval_query_vi="không nên dùng tới giá trị này",
    )

    assert result == "vậy còn mức phạt này"


def test_rewrite_needed_but_guard_left_field_empty_falls_back_to_question(
    dummy_settings_env,
):
    """retrieval_query_vi rỗng (guard trả thiếu field, hoặc lỗi parse đã tự
    default rỗng ở tầng gọi) -> fallback về chính question_vi, không trả
    chuỗi rỗng cho retrieval.
    """
    service = AskService()

    result = service._resolve_retrieval_query(
        "vậy còn mức phạt này",
        history_text="user: Điều 1 nói gì?",
        retrieval_query_vi="",
    )

    assert result == "vậy còn mức phạt này"
