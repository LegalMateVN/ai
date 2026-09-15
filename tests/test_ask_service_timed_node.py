"""Tests AskService._timed_node in isolation — doesn't construct a real
AskService() (which would need Gemini/Elasticsearch/Postgres) since
_timed_node only touches self.metrics. Calls the unbound method directly
on a fake "self" that has exactly the attribute needed.
"""

import pytest

from src.services.ask_service import AskService


class _FakeMetricsRecorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, float]] = []

    def record(self, request_id: str, node: str, duration_ms: float) -> None:
        self.calls.append((request_id, node, duration_ms))


class _FakeAskService:
    """Plays the role of self for AskService._timed_node — only needs the
    metrics attribute."""

    def __init__(self) -> None:
        self.metrics = _FakeMetricsRecorder()


def test_timed_node_records_duration_with_request_id():
    fake_self = _FakeAskService()

    with AskService._timed_node(fake_self, {"request_id": "req-1"}, "retrieve"):
        pass

    assert len(fake_self.metrics.calls) == 1
    request_id, node, duration_ms = fake_self.metrics.calls[0]
    assert request_id == "req-1"
    assert node == "retrieve"
    assert duration_ms >= 0


def test_timed_node_defaults_to_empty_request_id_when_missing():
    fake_self = _FakeAskService()

    with AskService._timed_node(fake_self, {}, "generate"):
        pass

    request_id, node, _ = fake_self.metrics.calls[0]
    assert request_id == ""
    assert node == "generate"


def test_timed_node_records_even_when_body_raises():
    fake_self = _FakeAskService()

    with pytest.raises(ValueError):
        with AskService._timed_node(fake_self, {"request_id": "req-1"}, "generate"):
            raise ValueError("boom")

    assert len(fake_self.metrics.calls) == 1
