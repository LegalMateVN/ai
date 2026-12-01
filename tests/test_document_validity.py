"""Document validity (ai-upgrade-plan.md Phần 4, mục E): số hiệu, ngày
hiệu lực, tình trạng hiệu lực in chunk metadata — ingest/update API,
retrieval down-weighting of expired documents, and the reference block that
tells the model a document is no longer in force.
"""

from datetime import date

from fastapi.testclient import TestClient

from src.core.gemini_provider import GeminiProvider
from src.schemas.ingestion import IngestDocumentRequest, UpdateDocumentMetadataRequest
from src.services.ask_service import AskService
from src.services.document_validity import (
    apply_validity_weights,
    effective_status,
    validity_lines,
)

TODAY = date(2026, 11, 18)

OLD_LAND_LAW = {
    "document_title": "Luật Đất đai 2013",
    "document_number": "45/2013/QH13",
    "issued_date": "2013-11-29",
    "effective_date": "2014-07-01",
    "expired_date": "2024-08-01",
    "validity_status": "expired",
    "replaced_by": "Luật Đất đai 2024 (31/2024/QH15)",
}


# --- effective_status ---------------------------------------------------------


def test_no_validity_data_counts_as_in_force():
    assert effective_status({"document_title": "BLHS"}, TODAY) == "in_force"


def test_passed_expiry_date_counts_as_expired_even_if_status_in_force():
    metadata = {"validity_status": "in_force", "expired_date": "2025-01-01"}
    assert effective_status(metadata, TODAY) == "expired"


def test_future_expiry_date_is_still_in_force():
    metadata = {"validity_status": "in_force", "expired_date": "2027-01-01"}
    assert effective_status(metadata, TODAY) == "in_force"


def test_partially_expired_stays_partially_expired():
    metadata = {"validity_status": "partially_expired", "expired_date": "2020-01-01"}
    assert effective_status(metadata, TODAY) == "partially_expired"


# --- validity_lines -------------------------------------------------------------


def test_lines_empty_for_chunk_without_validity_data():
    assert validity_lines({"document_title": "BLHS", "article": "Điều 1"}, TODAY) == []


def test_lines_for_expired_document_name_date_and_replacement():
    lines = validity_lines(OLD_LAND_LAW, TODAY)
    assert lines == [
        (
            "Văn bản: số hiệu 45/2013/QH13, ban hành ngày 29/11/2013, "
            "có hiệu lực từ ngày 01/07/2014"
        ),
        (
            "Tình trạng hiệu lực: ĐÃ HẾT HIỆU LỰC từ ngày 01/08/2024, "
            "được thay bằng Luật Đất đai 2024 (31/2024/QH15)"
        ),
    ]


def test_lines_for_in_force_and_not_yet_effective():
    assert validity_lines({"validity_status": "in_force"}, TODAY) == [
        "Tình trạng hiệu lực: Còn hiệu lực"
    ]
    assert validity_lines({"effective_date": "2027-01-01"}, TODAY)[-1] == (
        "Tình trạng hiệu lực: CHƯA CÓ HIỆU LỰC (có hiệu lực từ ngày 01/01/2027)"
    )


def test_lines_for_partially_expired():
    lines = validity_lines({"validity_status": "partially_expired"}, TODAY)
    assert lines == ["Tình trạng hiệu lực: HẾT HIỆU LỰC MỘT PHẦN"]


# --- apply_validity_weights -----------------------------------------------------


def _hit(name: str, score: float, **metadata) -> tuple[dict, float]:
    return ({"content": name, "metadata": metadata}, score)


def test_expired_document_ranks_below_in_force_but_is_kept():
    hits = [
        _hit("old", 0.9, validity_status="expired"),
        _hit("new", 0.6, validity_status="in_force"),
        _hit("plain", 0.5),
    ]
    weighted = apply_validity_weights(hits, 0.5, TODAY)
    assert [source["content"] for source, _ in weighted] == ["new", "plain", "old"]
    assert weighted[-1][1] == 0.45


def test_weights_leave_list_without_expired_document_unchanged():
    hits = [_hit("a", 0.9), _hit("b", 0.7, validity_status="in_force"), _hit("c", 0.7)]
    assert apply_validity_weights(hits, 0.5, TODAY) == hits


def test_factor_one_turns_weighting_off():
    hits = [_hit("old", 0.9, validity_status="expired"), _hit("new", 0.6)]
    assert apply_validity_weights(hits, 1.0, TODAY) == hits


# --- request schemas ------------------------------------------------------------


def test_ingest_request_accepts_camel_case_validity_from_fe_be():
    payload = IngestDocumentRequest.model_validate(
        {
            "documentId": 7,
            "objectKey": "documents/x.pdf",
            "title": "Luật Đất đai 2013",
            "documentNumber": "45/2013/QH13",
            "effectiveDate": "2014-07-01",
            "expiredDate": "2024-08-01",
            "validityStatus": "expired",
            "replacedBy": "Luật Đất đai 2024",
        }
    )
    metadata = payload.validity_metadata()
    assert metadata["document_number"] == "45/2013/QH13"
    assert metadata["effective_date"] == "2014-07-01"
    assert metadata["validity_status"] == "expired"
    assert metadata["issued_date"] is None


def test_ingest_request_without_validity_still_valid():
    payload = IngestDocumentRequest.model_validate(
        {"documentId": 7, "objectKey": "documents/x.pdf", "title": "BLHS"}
    )
    assert all(value is None for value in payload.validity_metadata().values())


def test_update_request_only_set_keeps_explicit_nulls_and_skips_missing():
    payload = UpdateDocumentMetadataRequest.model_validate(
        {"validityStatus": "in_force", "expiredDate": None, "replacedBy": "  "}
    )
    assert payload.validity_metadata(only_set=True) == {
        "validity_status": "in_force",
        "expired_date": None,
        "replaced_by": None,
    }


# --- API --------------------------------------------------------------------------


class _FakeIngestion:
    calls: list[tuple] = []
    providers: list = []

    def __init__(self, gemini_provider=None):
        _FakeIngestion.providers.append(gemini_provider)

    def update_document_metadata(self, document_id, fields):
        _FakeIngestion.calls.append(("update", document_id, fields))
        return {
            "document_id": document_id,
            "title": fields.get("document_title"),
            "updated_fields": sorted(fields),
            "postgres_updated": 3,
            "elasticsearch_updated": 3,
        }

    def ingest_minio_document(self, document_id, object_key, source_file, title, validity):
        _FakeIngestion.calls.append(("ingest", document_id, validity))
        return {
            "document_id": document_id,
            "source_file": source_file or "x.pdf",
            "object_key": object_key,
            "total_chunks": 1,
            "postgres_saved": 1,
            "elasticsearch_saved": 1,
            "title": title,
        }


def _client(monkeypatch) -> TestClient:
    import src.api.ingestion as ingestion_api

    _FakeIngestion.calls = []
    _FakeIngestion.providers = []
    monkeypatch.setattr(ingestion_api, "IngestionService", _FakeIngestion)
    from src.main import app

    return TestClient(app)


def test_update_metadata_old_backend_title_only_body(dummy_settings_env, monkeypatch):
    client = _client(monkeypatch)
    response = client.patch(
        "/ingestions/documents/7/metadata", json={"title": "Bộ luật Hình sự 2015"}
    )
    assert response.status_code == 200
    assert response.json()["title"] == "Bộ luật Hình sự 2015"
    assert _FakeIngestion.calls == [
        ("update", 7, {"document_title": "Bộ luật Hình sự 2015"})
    ]


def test_update_metadata_validity_without_title(dummy_settings_env, monkeypatch):
    client = _client(monkeypatch)
    response = client.patch(
        "/ingestions/documents/7/metadata",
        json={"validityStatus": "expired", "expiredDate": "2024-08-01"},
    )
    assert response.status_code == 200
    assert response.json()["updated_fields"] == ["expired_date", "validity_status"]
    assert _FakeIngestion.calls == [
        ("update", 7, {"validity_status": "expired", "expired_date": "2024-08-01"})
    ]


def test_update_metadata_rejects_unknown_status(dummy_settings_env, monkeypatch):
    client = _client(monkeypatch)
    response = client.patch(
        "/ingestions/documents/7/metadata", json={"validityStatus": "repealed"}
    )
    assert response.status_code == 422


def test_ingest_passes_only_given_validity_fields(dummy_settings_env, monkeypatch):
    client = _client(monkeypatch)
    response = client.post(
        "/ingestions/documents",
        json={
            "documentId": 7,
            "objectKey": "documents/x.pdf",
            "title": "Luật Đất đai 2013",
            "validityStatus": "expired",
            "replacedBy": "Luật Đất đai 2024",
        },
    )
    assert response.status_code == 200
    assert _FakeIngestion.calls == [
        ("ingest", 7, {"validity_status": "expired", "replaced_by": "Luật Đất đai 2024"})
    ]
    # An fe-be that doesn't send the provider: DEFAULT_GEMINI_PROVIDER.
    assert _FakeIngestion.providers == [None]


def test_ingest_embeds_with_the_provider_fe_be_sends(dummy_settings_env, monkeypatch):
    client = _client(monkeypatch)
    response = client.post(
        "/ingestions/documents",
        json={
            "documentId": 7,
            "objectKey": "documents/x.pdf",
            "title": "BLHS",
            "geminiProvider": "vertex_ai",
        },
    )
    assert response.status_code == 200
    assert _FakeIngestion.providers == [GeminiProvider.VERTEX_AI]


def test_ingest_rejects_unknown_provider(dummy_settings_env, monkeypatch):
    client = _client(monkeypatch)
    response = client.post(
        "/ingestions/documents",
        json={
            "documentId": 7,
            "objectKey": "documents/x.pdf",
            "geminiProvider": "openai",
        },
    )
    assert response.status_code == 422


def test_ingestion_service_hands_the_provider_to_the_embedder(
    dummy_settings_env, monkeypatch
):
    import src.services.ingestion_service as ingestion_module

    built: list = []

    class _Embedder:
        def __init__(self, provider=None):
            built.append(provider)

    monkeypatch.setattr(ingestion_module, "EmbeddingService", _Embedder)
    for name in ("PostgresChunkStore", "ElasticsearchChunkStore", "MinioService"):
        monkeypatch.setattr(ingestion_module, name, lambda: object())

    ingestion_module.IngestionService(GeminiProvider.VERTEX_AI)
    ingestion_module.IngestionService()
    assert built == [GeminiProvider.VERTEX_AI, None]


# --- reference block + retrieval ---------------------------------------------------


def test_reference_block_and_citation_carry_validity(dummy_settings_env):
    service = AskService()
    metadata = {**OLD_LAND_LAW, "article": "Điều 1", "document_id": 7}
    reference_text, citations = service._build_reference(
        [({"content": "Điều 1. Phạm vi điều chỉnh", "metadata": metadata}, 0.5)]
    )
    assert "Tình trạng hiệu lực: ĐÃ HẾT HIỆU LỰC từ ngày 01/08/2024" in reference_text
    assert reference_text.index("Tình trạng hiệu lực") < reference_text.index("Nội dung:")
    assert citations[0].validity_status == "expired"
    assert citations[0].replaced_by == "Luật Đất đai 2024 (31/2024/QH15)"
    assert citations[0].document_number == "45/2013/QH13"


def test_reference_block_unchanged_for_chunk_without_validity(dummy_settings_env):
    service = AskService()
    metadata = {"document_title": "BLHS", "article": "Điều 1", "document_id": 1}
    reference_text, citations = service._build_reference(
        [({"content": "Điều 1.", "metadata": metadata}, 0.5)]
    )
    assert reference_text == (
        "--- TÀI LIỆU 1 (điểm: 0.5000) ---\n"
        "Nguồn: BLHS - Điều 1\n"
        "Nội dung: Điều 1.\n"
    )
    assert citations[0].validity_status is None


def test_retrieve_down_weights_expired_and_keeps_top_k(dummy_settings_env, monkeypatch):
    service = AskService()
    service.settings.retrieval_top_k = 2
    pools: list[int] = []

    def _search(vector, text, pool_size=None):
        pools.append(pool_size)
        return [
            _hit("old law", 0.05, document_title="Luật cũ", validity_status="expired"),
            _hit("new law", 0.04, document_title="Luật mới"),
            _hit("other", 0.03, document_title="Khác"),
        ]

    monkeypatch.setattr(service.embedder, "embed_text", lambda text: [0.1])
    monkeypatch.setattr(service.es_store, "hybrid_search", _search)
    monkeypatch.setattr(service.es_store, "get_chunks_by_parent_ids", lambda ids: {})

    result = service._retrieve_node(
        {"question": "Điều kiện chuyển nhượng đất", "request_id": "t"}
    )

    # Fetched more than top_k so an in-force document can take the
    # expired one's place.
    assert pools == [service.settings.retrieval_candidate_pool_size]
    assert [c.document_title for c in result["citations"]] == ["Luật mới", "Khác"]


# --- links between documents of the store ("Liên kết văn bản cũ") ---------------


def test_lines_for_amending_and_replacing_document():
    lines = validity_lines(
        {
            "document_number": "12/2026/QH15",
            "replaces": ["Luật A (1/2010/QH12)"],
            "amends": ["Luật B (2/2015/QH13)", "Luật C"],
        },
        TODAY,
    )
    assert lines == [
        "Văn bản: số hiệu 12/2026/QH15",
        "Tình trạng hiệu lực: Còn hiệu lực",
        "Văn bản này thay thế: Luật A (1/2010/QH12)",
        "Văn bản này sửa đổi, bổ sung: Luật B (2/2015/QH13); Luật C",
    ]


def test_lines_for_amended_document():
    lines = validity_lines(
        {
            "validity_status": "partially_expired",
            "amended_by": ["Luật sửa đổi 2026 (12/2026/QH15)"],
        },
        TODAY,
    )
    assert lines == [
        "Tình trạng hiệu lực: HẾT HIỆU LỰC MỘT PHẦN",
        "Đã bị sửa đổi, bổ sung bởi: Luật sửa đổi 2026 (12/2026/QH15)",
    ]


def test_empty_relation_lists_add_no_line():
    assert validity_lines({"amends": [], "amended_by": None}, TODAY) == []


def test_update_request_accepts_relations_and_clears_with_null():
    request = UpdateDocumentMetadataRequest.model_validate(
        {"amends": [" Luật B ", ""], "amendedBy": None, "replaces": []}
    )
    assert request.validity_metadata(only_set=True) == {
        "amends": ["Luật B"],
        "amended_by": None,
        "replaces": None,
    }


def test_update_metadata_relations(dummy_settings_env, monkeypatch):
    client = _client(monkeypatch)
    response = client.patch(
        "/ingestions/documents/7/metadata",
        json={"amendedBy": ["Luật sửa đổi 2026"], "validityStatus": "partially_expired"},
    )
    assert response.status_code == 200
    assert _FakeIngestion.calls == [
        (
            "update",
            7,
            {"validity_status": "partially_expired", "amended_by": ["Luật sửa đổi 2026"]},
        )
    ]


def test_reference_block_carries_relation_lines(dummy_settings_env):
    service = AskService()
    metadata = {
        "document_title": "Luật sửa đổi 2026",
        "article": "Điều 1",
        "document_id": 9,
        "amends": ["Luật Đất đai 2024 (31/2024/QH15)"],
    }
    reference_text, _ = service._build_reference(
        [({"content": "Điều 1. Sửa đổi Điều 5", "metadata": metadata}, 0.5)]
    )
    assert (
        "Văn bản này sửa đổi, bổ sung: Luật Đất đai 2024 (31/2024/QH15)\n"
        in reference_text
    )
    assert reference_text.index("sửa đổi, bổ sung") < reference_text.index("Nội dung:")
