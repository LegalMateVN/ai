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
