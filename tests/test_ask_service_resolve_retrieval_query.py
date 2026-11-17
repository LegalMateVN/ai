"""Tests AskService._resolve_retrieval_query: which query goes to retrieval
and web search. retrieval_query_vi is written by intent_guard in the same
call as the classification (see latency-optimization-notes.md item #10),
so using it costs no extra Gemini call. Ensures:
1. No conversation (and no image) -> question_vi as is.
2. With a conversation -> retrieval_query_vi, for every follow-up — also
   one that just leaves the topic out ("Công ty có bị phạt không?"), not
   only one with a context-dependent keyword (the old rule missed those).
3. retrieval_query_vi empty -> question_vi, never an empty query.

Uses dummy_settings_env (see conftest.py) so it needs NO real
Gemini/Postgres/Minio key — every sub-service only constructs a client, no
network call at __init__.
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
    """No conversation history (e.g. the very first question) -> there's
    nothing to "resolve context" against -> no rewrite, even with a
    context-dependent word.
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
    """retrieval_query_vi is empty (the guard returned the field missing,
    or a parse error already defaulted it to empty at the call site) ->
    falls back to question_vi itself, never returns an empty string for
    retrieval.
    """
    service = AskService()

    result = service._resolve_retrieval_query(
        "vậy còn mức phạt này",
        history_text="user: Điều 1 nói gì?",
        retrieval_query_vi="",
    )

    assert result == "vậy còn mức phạt này"


def test_image_attachment_uses_retrieval_query_vi_even_on_first_turn(
    dummy_settings_env,
):
    """A vague first-turn question ("ảnh này vi phạm luật gì") has no
    history to rewrite from -> retrieval would never see the image-derived
    keywords guard.md packs into retrieval_query_vi.
    has_image_attachment=True must force it to be used anyway.
    """
    service = AskService()

    result = service._resolve_retrieval_query(
        "ảnh này vi phạm luật gì",
        history_text="",
        retrieval_query_vi=(
            "ảnh này vi phạm luật gì; hành vi dùng vũ lực nhằm chiếm đoạt "
            "tài sản, cướp tài sản"
        ),
        has_image_attachment=True,
    )

    assert "cướp tài sản" in result


def test_no_image_attachment_keeps_old_behavior_on_first_turn(dummy_settings_env):
    """Sanity check that has_image_attachment defaulting to False doesn't
    change behavior for the (overwhelmingly common) no-attachment case.
    """
    service = AskService()

    result = service._resolve_retrieval_query(
        "Bộ luật Hình sự có nhiệm vụ gì",
        history_text="",
        retrieval_query_vi="không nên dùng tới giá trị này",
    )

    assert result == "Bộ luật Hình sự có nhiệm vụ gì"


def test_follow_up_without_a_context_word_uses_the_guards_query(dummy_settings_env):
    """The bug this rule fixes: an elliptical follow-up with none of
    CONTEXT_DEPENDENT_WORDS was searched word for word ("Công ty có bị phạt
    không?") and found nothing about unpaid wages.
    """
    service = AskService()

    result = service._resolve_retrieval_query(
        "Công ty có bị phạt không?",
        history_text="user: Công ty nợ lương tôi 2 tháng, tôi nên làm gì?",
        retrieval_query_vi="Công ty chậm trả lương cho người lao động có bị xử phạt không?",
    )

    assert result == "Công ty chậm trả lương cho người lao động có bị xử phạt không?"


def test_standalone_question_in_a_conversation_keeps_the_guards_verbatim_copy(
    dummy_settings_env,
):
    """guard.md asks for question_vi verbatim when the question stands on
    its own (a new topic mid-conversation) — that is what comes back.
    """
    service = AskService()

    result = service._resolve_retrieval_query(
        "Ly hôn cần giấy tờ gì?",
        history_text="user: Công ty nợ lương tôi 2 tháng, tôi nên làm gì?",
        retrieval_query_vi="Ly hôn cần giấy tờ gì?",
    )

    assert result == "Ly hôn cần giấy tờ gì?"


def test_summary_alone_counts_as_a_conversation(dummy_settings_env):
    service = AskService()

    result = service._resolve_retrieval_query(
        "Mất bao lâu?",
        history_text="[TÓM TẮT CÁC LƯỢT TRƯỚC]\n- Người dùng muốn khởi kiện đòi lương",
        retrieval_query_vi="Thời hạn giải quyết vụ án tranh chấp tiền lương tại Tòa án",
    )

    assert result == "Thời hạn giải quyết vụ án tranh chấp tiền lương tại Tòa án"


def test_blank_guard_query_falls_back_to_question(dummy_settings_env):
    service = AskService()

    result = service._resolve_retrieval_query(
        "Công ty có bị phạt không?",
        history_text="user: Công ty nợ lương tôi.",
        retrieval_query_vi="   ",
    )

    assert result == "Công ty có bị phạt không?"

