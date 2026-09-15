"""Tests AskService._expand_hits_to_full_articles / _merge_article_chunks
— the step that reassembles the full content of an Điều that LegalChunker
split up (khoản/điểm) before building the reference_text that goes into
the prompt (see legal_chunker.py and ask_service.py::_retrieve_node).

Before this step existed, hybrid_search only returned the TOP-K
disjointed fragments of a long Điều (e.g. Điều 3 of the Penal Code split
into ~8-10 khoản/điểm-level chunks) — the model received incomplete
context and reported "incomplete documents" even though the source text
was complete. This test locks in the correct reassembly behavior, with no
need for real Elasticsearch (mocks
ElasticsearchChunkStore.get_chunks_by_parent_ids).

Uses dummy_settings_env (see conftest.py) so it needs NO real
Gemini/Postgres/Minio key — every sub-service only constructs a client, no
network call at __init__.
"""

from src.services.ask_service import AskService


def _chunk(content: str, chunk_index: int, chunk_level: str, parent_id: str) -> dict:
    return {
        "content": content,
        "metadata": {
            "parent_id": parent_id,
            "chunk_index": chunk_index,
            "chunk_level": chunk_level,
            "article": "Điều 3",
            "article_title": "Nguyên tắc xử lý",
        },
    }


# --- _merge_article_chunks ---------------------------------------------------


def test_merge_article_chunks_dedupes_repeated_article_and_clause_heading(
    dummy_settings_env,
):
    """Each child chunk repeats the Điều heading line (and the Khoản one
    too, for a "point"-level chunk) at the start of its content —
    reassembly must keep each heading exactly once, not repeat "Điều 3..."
    or "1. Đối với người phạm tội:" multiple times.
    """
    service = AskService()

    parent_id = "bo_luat_hinh_su.pdf::Điều 3"
    chunks = [
        _chunk(
            "Điều 3. Nguyên tắc xử lý\n"
            "1. Đối với người phạm tội:\n"
            "d) Nghiêm trị người phạm tội dùng thủ đoạn xảo quyệt.",
            chunk_index=2,
            chunk_level="point",
            parent_id=parent_id,
        ),
        _chunk(
            "Điều 3. Nguyên tắc xử lý\n"
            "1. Đối với người phạm tội:\n"
            "đ) Đối với người lần đầu phạm tội ít nghiêm trọng.",
            chunk_index=3,
            chunk_level="point",
            parent_id=parent_id,
        ),
        _chunk(
            "Điều 3. Nguyên tắc xử lý\n"
            "2. Đối với pháp nhân thương mại phạm tội:\n"
            "a) Mọi hành vi phạm tội do pháp nhân thương mại thực hiện.",
            chunk_index=5,
            chunk_level="point",
            parent_id=parent_id,
        ),
    ]

    merged = service._merge_article_chunks(chunks, fallback=chunks[0])

    assert merged["content"] == (
        "Điều 3. Nguyên tắc xử lý\n"
        "1. Đối với người phạm tội:\n"
        "d) Nghiêm trị người phạm tội dùng thủ đoạn xảo quyệt.\n"
        "đ) Đối với người lần đầu phạm tội ít nghiêm trọng.\n"
        "2. Đối với pháp nhân thương mại phạm tội:\n"
        "a) Mọi hành vi phạm tội do pháp nhân thương mại thực hiện."
    )
    assert merged["metadata"]["clause"] is None
    assert merged["metadata"]["point"] is None
    assert merged["metadata"]["chunk_level"] == "article_full"
    assert merged["metadata"]["article"] == "Điều 3"


def test_merge_article_chunks_sorts_by_chunk_index_even_if_input_out_of_order(
    dummy_settings_env,
):
    service = AskService()
    parent_id = "bo_luat_hinh_su.pdf::Điều 3"

    chunk_index_5 = _chunk(
        "Điều 3. Nguyên tắc xử lý\n2. Khoản hai.",
        chunk_index=5,
        chunk_level="clause",
        parent_id=parent_id,
    )
    chunk_index_1 = _chunk(
        "Điều 3. Nguyên tắc xử lý\n1. Khoản một.",
        chunk_index=1,
        chunk_level="clause",
        parent_id=parent_id,
    )

    merged = service._merge_article_chunks(
        [chunk_index_5, chunk_index_1], fallback=chunk_index_1
    )

    assert merged["content"] == "Điều 3. Nguyên tắc xử lý\n1. Khoản một.\n2. Khoản hai."


def test_merge_article_chunks_falls_back_when_all_chunks_empty(dummy_settings_env):
    service = AskService()
    fallback = _chunk(
        "Điều 3. Nguyên tắc xử lý\n1. Khoản một.",
        chunk_index=1,
        chunk_level="clause",
        parent_id="x::Điều 3",
    )

    merged = service._merge_article_chunks([], fallback=fallback)

    assert merged is fallback


# --- _expand_hits_to_full_articles -------------------------------------------


def test_expand_hits_without_parent_id_pass_through_unchanged(dummy_settings_env):
    """A hit without a parent_id (old data from before this field existed,
    or a chunk that isn't part of the Điều/Khoản/Điểm structure) -> passed
    through unchanged, no extra ES call.
    """
    service = AskService()
    source = {"content": "Một đoạn không thuộc điều luật nào cụ thể.", "metadata": {}}
    hits = [(source, 0.9)]

    result = service._expand_hits_to_full_articles(hits)

    assert result == hits


def test_expand_hits_collapses_multiple_hits_of_same_article_into_one(
    dummy_settings_env, monkeypatch
):
    """2 different hits (2 different points of the same Điều 3) make the
    top-k -> after expanding, only EXACTLY 1 fully-assembled block for
    Điều 3 remains, not duplicated twice, and get_chunks_by_parent_ids is
    called EXACTLY ONCE (batched) despite 2 hits sharing the same
    parent_id -- this is the key point that keeps latency from increasing
    noticeably (see latency-optimization-notes.md).
    """
    service = AskService()
    parent_id = "bo_luat_hinh_su.pdf::Điều 3"

    hit_point_d = _chunk(
        "Điều 3. Nguyên tắc xử lý\n1. Đối với người phạm tội:\nd) Nghiêm trị...",
        chunk_index=2,
        chunk_level="point",
        parent_id=parent_id,
    )
    hit_point_dd = _chunk(
        "Điều 3. Nguyên tắc xử lý\n1. Đối với người phạm tội:\nđ) Đối với người lần đầu...",
        chunk_index=3,
        chunk_level="point",
        parent_id=parent_id,
    )

    all_siblings = [
        hit_point_d,
        hit_point_dd,
        _chunk(
            "Điều 3. Nguyên tắc xử lý\n1. Đối với người phạm tội:\ne) Đối với người bị phạt tù...",
            chunk_index=4,
            chunk_level="point",
            parent_id=parent_id,
        ),
    ]

    call_count = {"n": 0}

    def fake_get_chunks_by_parent_ids(parent_ids):
        call_count["n"] += 1
        # get_chunks_by_parent_ids (the real ES version) dedupes itself
        # via set() internally (see elasticsearch_chunk_store.py) -- the
        # caller doesn't need to filter duplicates before calling, it just
        # needs to guarantee EXACTLY ONE call.
        assert set(parent_ids) == {parent_id}
        return {parent_id: all_siblings}

    monkeypatch.setattr(
        service.es_store, "get_chunks_by_parent_ids", fake_get_chunks_by_parent_ids
    )

    hits = [(hit_point_d, 0.95), (hit_point_dd, 0.80)]
    result = service._expand_hits_to_full_articles(hits)

    assert call_count["n"] == 1
    assert len(result) == 1
    merged_source, score = result[0]
    assert score == 0.95  # keeps the score of the first-appearing hit (higher rank)
    assert "d) Nghiêm trị" in merged_source["content"]
    assert "đ) Đối với người lần đầu" in merged_source["content"]
    assert "e) Đối với người bị phạt tù" in merged_source["content"]
    # "1. Đối với người phạm tội:" appears exactly once even though all 3
    # siblings repeat this line in their original content.
    assert merged_source["content"].count("1. Đối với người phạm tội:") == 1


def test_expand_hits_mixes_expanded_and_passthrough_hits(dummy_settings_env, monkeypatch):
    service = AskService()
    parent_id = "bo_luat_hinh_su.pdf::Điều 3"

    hit_with_parent = _chunk(
        "Điều 3. Nguyên tắc xử lý\n1. Khoản một.",
        chunk_index=1,
        chunk_level="clause",
        parent_id=parent_id,
    )
    hit_without_parent = {"content": "Đoạn không có parent_id.", "metadata": {}}

    monkeypatch.setattr(
        service.es_store,
        "get_chunks_by_parent_ids",
        lambda parent_ids: {parent_id: [hit_with_parent]},
    )

    hits = [(hit_with_parent, 0.9), (hit_without_parent, 0.5)]
    result = service._expand_hits_to_full_articles(hits)

    assert len(result) == 2
    assert result[1] == (hit_without_parent, 0.5)
