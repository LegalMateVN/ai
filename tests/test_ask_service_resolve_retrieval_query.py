"""Tests which query goes to retrieval and web search
(search_query.pick_search_query, called by
AskService._resolve_retrieval_query). retrieval_query_vi is written by
intent_guard in the same call as the classification
(latency-optimization-notes.md item #10), so using it costs no extra
Gemini call. Ensures:
1. A follow-up (any conversation) uses it — also one that only leaves the
   topic out, which the old CONTEXT_DEPENDENT_WORDS rule missed.
2. A long first question uses it (condensed) — searched word for word it
   found nothing.
3. An image question uses it (keywords for what the image shows).
4. A short first question is searched exactly as written, even if the
   model rephrased it a little.
5. Empty/blank -> question_vi, never an empty query.

Uses dummy_settings_env (see conftest.py) so it needs NO real
Gemini/Postgres/Minio key — every sub-service only constructs a client, no
network call at __init__.
"""

from src.services.ask_service import AskService
from src.services.search_query import SHORT_QUESTION_MAX_WORDS, pick_search_query

LONG_WAGE_QUESTION = (
    "Tôi làm công nhân ở công ty may Bình Dương, công ty nợ lương 2 tháng, "
    "mỗi tháng 12 triệu đồng, tôi đã nhắc nhiều lần mà vẫn chưa trả. Tôi nên "
    "làm gì?"
)
CONDENSED_WAGE_QUERY = (
    "Người lao động bị công ty nợ lương thì cần làm gì, khiếu nại hay khởi kiện ở đâu"
)


def test_follow_up_without_a_context_word_uses_the_guards_query(dummy_settings_env):
    service = AskService()

    result = service._resolve_retrieval_query(
        "Công ty có bị phạt không?",
        "Công ty chậm trả lương cho người lao động có bị xử phạt không?",
        has_conversation=True,
    )

    assert result == "Công ty chậm trả lương cho người lao động có bị xử phạt không?"


def test_long_first_question_is_searched_condensed(dummy_settings_env):
    assert len(LONG_WAGE_QUESTION.split()) > SHORT_QUESTION_MAX_WORDS
    service = AskService()

    result = service._resolve_retrieval_query(
        LONG_WAGE_QUESTION, CONDENSED_WAGE_QUERY, has_conversation=False
    )

    assert result == CONDENSED_WAGE_QUERY


def test_image_question_uses_the_guards_keywords(dummy_settings_env):
    service = AskService()

    result = service._resolve_retrieval_query(
        "ảnh này vi phạm luật gì",
        "ảnh này vi phạm luật gì; hành vi dùng vũ lực nhằm chiếm đoạt tài sản, cướp tài sản",
        has_conversation=False,
        has_image_attachment=True,
    )

    assert "cướp tài sản" in result


def test_short_first_question_stays_exactly_as_written():
    # The lite model sometimes drops the "?" or swaps a word; a short
    # question has nothing to condense, so the user's wording wins.
    assert (
        pick_search_query(
            "Mức phạt vượt đèn đỏ với ô tô là bao nhiêu?",
            "Mức phạt vượt đèn đỏ đối với ô tô là bao nhiêu",
            has_conversation=False,
        )
        == "Mức phạt vượt đèn đỏ với ô tô là bao nhiêu?"
    )


def test_short_follow_up_still_gets_its_topic():
    assert (
        pick_search_query(
            "Mất bao lâu?",
            "Khởi kiện tranh chấp nợ lương ra Tòa án mất bao lâu?",
            has_conversation=True,
        )
        == "Khởi kiện tranh chấp nợ lương ra Tòa án mất bao lâu?"
    )


def test_empty_guard_query_falls_back_to_question():
    assert pick_search_query("vậy còn mức phạt này", "", has_conversation=True) == (
        "vậy còn mức phạt này"
    )
    assert pick_search_query(LONG_WAGE_QUESTION, "   ", has_conversation=False) == (
        LONG_WAGE_QUESTION
    )


# --- Restored from before the condensing change (same behavior, new API) ----


def test_follow_up_with_a_context_word_uses_the_guards_query():
    assert (
        pick_search_query(
            "vậy còn Điều 2 thì sao",
            "Điều 2 Bộ luật Hình sự quy định gì",
            has_conversation=True,
        )
        == "Điều 2 Bộ luật Hình sự quy định gì"
    )


def test_short_first_question_with_a_context_word_is_not_rewritten():
    """No conversation to resolve against (the very first question) ->
    the short question is searched as written, even with a word like
    "vậy còn" and whatever the guard returned."""
    assert (
        pick_search_query(
            "vậy còn mức phạt này",
            "không nên dùng tới giá trị này",
            has_conversation=False,
        )
        == "vậy còn mức phạt này"
    )


def test_standalone_question_in_a_conversation_keeps_the_guards_verbatim_copy():
    """A new topic mid-conversation: guard.md returns question_vi verbatim
    (no old context dragged in), and that is what is searched."""
    assert (
        pick_search_query(
            "Ly hôn cần giấy tờ gì?",
            "Ly hôn cần giấy tờ gì?",
            has_conversation=True,
        )
        == "Ly hôn cần giấy tờ gì?"
    )


# --- What _retrieve_node passes in -------------------------------------------


class _StopAfterResolve(Exception):
    pass


def _captured_resolve_args(service, monkeypatch, state):
    captured: dict = {}

    def _fake_resolve(question, retrieval_query_vi, has_conversation, has_image_attachment=False):
        captured.update(
            question=question,
            retrieval_query_vi=retrieval_query_vi,
            has_conversation=has_conversation,
            has_image_attachment=has_image_attachment,
        )
        raise _StopAfterResolve

    monkeypatch.setattr(service, "_resolve_retrieval_query", _fake_resolve)
    try:
        service._retrieve_node(state)
    except _StopAfterResolve:
        pass
    return captured


def test_retrieve_node_counts_a_summary_alone_as_a_conversation(
    dummy_settings_env, monkeypatch
):
    """A session whose older turns live only in the rolling summary still
    has a conversation, so a follow-up there gets its topic filled in."""
    service = AskService()

    captured = _captured_resolve_args(
        service,
        monkeypatch,
        {
            "question": "Mất bao lâu?",
            "question_vi": "Mất bao lâu?",
            "retrieval_query_vi": "Khởi kiện đòi lương ra Tòa án mất bao lâu",
            "history_text": "[TÓM TẮT CÁC LƯỢT TRƯỚC]\n- Người dùng muốn khởi kiện đòi lương",
        },
    )

    assert captured["question"] == "Mất bao lâu?"
    assert captured["retrieval_query_vi"] == "Khởi kiện đòi lương ra Tòa án mất bao lâu"
    assert captured["has_conversation"] is True
    assert captured["has_image_attachment"] is False


def test_retrieve_node_first_turn_with_an_image(dummy_settings_env, monkeypatch):
    from src.services.attachment_service import ResolvedAttachment

    service = AskService()
    image = ResolvedAttachment._make(
        ["anh.jpg", "image/jpeg", b"x", None]
        + [None] * (len(ResolvedAttachment._fields) - 4)
    )

    captured = _captured_resolve_args(
        service,
        monkeypatch,
        {
            "question": "ảnh này vi phạm luật gì",
            "question_vi": "ảnh này vi phạm luật gì",
            "retrieval_query_vi": "ảnh này vi phạm luật gì; cướp tài sản",
            "history_text": "",
            "attachments": [image],
        },
    )

    assert captured["has_conversation"] is False
    assert captured["has_image_attachment"] is True
