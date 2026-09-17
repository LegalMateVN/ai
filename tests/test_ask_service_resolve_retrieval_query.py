"""Tests AskService._resolve_retrieval_query after folding rewrite into
the same intent_guard call (see latency-optimization-notes.md item #10) —
ensures:
1. The "needs rewrite" condition (CONTEXT_DEPENDENT_WORDS) stays UNCHANGED
   from before.
2. No rewrite needed -> returns question_vi directly, without touching
   retrieval_query_vi at all.
3. Rewrite needed -> uses retrieval_query_vi (already computed by
   intent_guard) instead of making a separate Gemini call
   (generator.rewrite_query).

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
    """CONTEXT_DEPENDENT_WORDS matches but there's no conversation history
    (e.g. the very first question) -> there's nothing to "resolve context"
    against -> old behavior is preserved, no rewrite.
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
    CONTEXT_DEPENDENT_WORDS match and no history to rewrite from, so the
    old needs_rewrite condition alone would return the question unchanged
    -> retrieval never sees the image-derived keywords guard.md now packs
    into retrieval_query_vi. has_image_attachment=True must force it to be
    used anyway.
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
