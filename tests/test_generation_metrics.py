"""Tests the extra fields the answer nodes write to node_metrics (time to
first chunk, token counts, cached tokens, finish_reason) and how they
reach the JSONL file and the aggregate report.
"""

import json
from types import SimpleNamespace

import pytest

from src.core.config import get_settings
from src.schemas.ask import AskIntent
from src.schemas.token_usage import TokenUsage
from src.services.ask_service import AskService
from src.services.generation_service import GenerationService
from src.services.intent_guard_service import IntentClassification
from src.services.node_metrics_service import NodeMetricsRecorder, aggregate
from src.services.web_search_service import WebResult


def test_record_writes_extra_fields_and_drops_none(tmp_path):
    log = tmp_path / "m.jsonl"
    NodeMetricsRecorder(str(log)).record(
        "r1", "generate", 1200.456, first_chunk_ms=800.123, thinking_tokens=900,
        finish_reason="STOP", cached_tokens=None,
    )

    row = json.loads(log.read_text(encoding="utf-8"))
    assert row == {
        "request_id": "r1",
        "node": "generate",
        "duration_ms": 1200.46,
        "first_chunk_ms": 800.12,
        "thinking_tokens": 900,
        "finish_reason": "STOP",
    }


def test_record_never_raises_on_unserializable_extra(tmp_path, capsys):
    log = tmp_path / "m.jsonl"
    NodeMetricsRecorder(str(log)).record("r1", "generate", 1.0, bad=object())
    assert "Không ghi được metrics" in capsys.readouterr().out


def test_aggregate_reports_first_chunk_as_its_own_row(tmp_path):
    log = tmp_path / "m.jsonl"
    recorder = NodeMetricsRecorder(str(log))
    recorder.record("a", "generate", 3000.0, first_chunk_ms=1000.0)
    recorder.record("b", "generate", 5000.0, first_chunk_ms=3000.0)
    recorder.record("c", "retrieve", 100.0)

    stats = aggregate(str(log))

    assert stats["generate"]["median_ms"] == 4000.0
    assert stats["generate.first_chunk"]["median_ms"] == 2000.0
    assert "retrieve.first_chunk" not in stats


def test_timed_node_writes_fields_the_body_adds():
    calls = []
    fake_self = SimpleNamespace(
        metrics=SimpleNamespace(record=lambda *a, **k: calls.append((a, k)))
    )

    with AskService._timed_node(fake_self, {"request_id": "r"}, "generate") as extra:
        extra["thinking_tokens"] = 42

    (args, kwargs), = calls
    assert args[:2] == ("r", "generate")
    assert kwargs == {"thinking_tokens": 42}


def test_generator_remembers_finish_reason_and_cached_tokens(dummy_settings_env):
    generator = GenerationService()
    candidates = [SimpleNamespace(finish_reason=SimpleNamespace(name="MAX_TOKENS"))]
    usage = SimpleNamespace(cached_content_token_count=1536)

    generator._remember_answer_metrics(candidates, usage)

    assert generator.last_finish_reason == "MAX_TOKENS"
    assert generator.last_cached_tokens == 1536

    generator._remember_answer_metrics(None, None)
    assert generator.last_finish_reason is None
    assert generator.last_cached_tokens == 0


def test_streamed_web_answer_records_first_chunk_and_tokens(dummy_settings_env, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    get_settings.cache_clear()
    service = AskService()
    rows = []
    monkeypatch.setattr(
        service.metrics, "record", lambda rid, node, ms, **extra: rows.append((node, extra))
    )
    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    monkeypatch.setattr(service, "_retrieve_node", lambda state: {"citations": []})
    monkeypatch.setattr(
        service.web_search,
        "search",
        lambda query: [WebResult("Luật", "https://vbpl.vn/a", "Nội dung", 0.9, "vbpl.vn", True)],
    )
    monkeypatch.setattr(
        service.guard,
        "classify",
        lambda question, history_text="", attachments=None, practice_areas=None, persona=None: IntentClassification(
            intent=AskIntent.LEGAL,
            is_reformat_only=False,
            is_full_history_summary=False,
            is_greeting=False,
            language="Vietnamese",
            question_vi=question,
            retrieval_query_vi=question,
        ),
    )

    def _fake_stream(*args, web=False, **kwargs):
        yield "*Thông tin từ web.*\n\n"
        yield "Theo luật [[1]]."
        service.generator.last_usage = TokenUsage(
            prompt_tokens=2000, thinking_tokens=900, answer_tokens=120
        )
        service.generator.last_finish_reason = "STOP"
        service.generator.last_cached_tokens = 1024

    monkeypatch.setattr(service.generator, "generate_answer_stream", _fake_stream)

    list(service.ask_stream("nuôi chim yến", []))

    extra = dict(rows)["generate_web"]
    assert extra["first_chunk_ms"] >= 0
    assert extra["thinking_tokens"] == 900
    assert extra["answer_tokens"] == 120
    assert extra["prompt_tokens"] == 2000
    assert extra["cached_tokens"] == 1024
    assert extra["finish_reason"] == "STOP"


@pytest.mark.parametrize(
    ("finish", "thoughts", "cut"),
    [("MAX_TOKENS", 7863, True), ("STOP", 7863, True), ("STOP", 2000, False)],
)
def test_streamed_answer_notes_cut_off_thinking(dummy_settings_env, finish, thoughts, cut):
    get_settings.cache_clear()
    generator = GenerationService()

    def chunk(text, reason=None, usage=None):
        part = SimpleNamespace(text=text, thought=None)
        return SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(parts=[part]),
                    finish_reason=SimpleNamespace(name=reason) if reason else None,
                )
            ],
            usage_metadata=usage,
            model_version="gemini",
        )

    usage = SimpleNamespace(
        prompt_token_count=10,
        candidates_token_count=20,
        thoughts_token_count=thoughts,
        total_token_count=30 + thoughts,
        cached_content_token_count=0,
    )
    stream = [chunk("Điều "), chunk("173."), chunk("", finish, usage)]
    generator.client = SimpleNamespace(
        models=SimpleNamespace(generate_content_stream=lambda **kwargs: iter(stream))
    )

    text = "".join(
        generator.generate_answer_stream(
            "q", "", "TÀI LIỆU 1", max_output_tokens=8192, thinking_level="medium"
        )
    )

    assert text == "Điều 173."
    assert generator.last_thinking_cut is cut
