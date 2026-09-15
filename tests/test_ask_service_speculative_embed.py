"""Tests AskService._maybe_start_speculative_embed/_consume_speculative_embed
— the mechanism that runs embedding IN PARALLEL with intent_guard for the
simple/safe case (a Vietnamese question, not dependent on prior
conversation context), see latency-optimization-notes.md items #7/#14.

The most important testing principle here: a WRONG GUESS must never
produce a wrong result, only lose the latency this was meant to save —
every "miss" test below must verify that _consume returns None (forcing
_retrieve_node to call embed_text normally itself), not verify some other
wrong value.

Uses dummy_settings_env (see conftest.py) so it needs NO real
Gemini/Postgres/Minio key.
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
    # embed_text is called EXACTLY once (in the background) — consume
    # doesn't call it again.
    assert calls == [question]


def test_consume_misses_when_retrieval_query_differs_from_started_question(
    dummy_settings_env, monkeypatch
):
    """The guard translates/rewrites into something different from the
    original question used for the speculative guess (e.g. langdetect
    guessed wrong, or the model normalized the question) -> must miss, so
    _retrieve_node embeds the CORRECT sentence itself, instead of wrongly
    returning another sentence's vector.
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
    """A question containing a context-dependent keyword
    (CONTEXT_DEPENDENT_WORDS) -> question_vi will very likely differ/need a
    rewrite -> not worth guessing ahead, skip it right away instead of
    wasting an embed call that's almost certainly wasted anyway.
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
    """The speculative embed call itself fails (network/quota) -> _consume
    must return None (not raise), so _retrieve_node retries through the
    normal path itself (which has its own retry in
    EmbeddingService.embed_text).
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
