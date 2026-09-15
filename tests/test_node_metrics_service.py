import json

from src.services.node_metrics_service import NodeMetricsRecorder, aggregate


def test_record_appends_one_json_line(tmp_path):
    log_path = tmp_path / "node_metrics.jsonl"
    recorder = NodeMetricsRecorder(str(log_path))

    recorder.record("req-1", "retrieve", 123.456)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record == {"request_id": "req-1", "node": "retrieve", "duration_ms": 123.46}


def test_record_creates_missing_parent_directories(tmp_path):
    log_path = tmp_path / "nested" / "dir" / "node_metrics.jsonl"
    recorder = NodeMetricsRecorder(str(log_path))

    recorder.record("req-1", "generate", 10.0)

    assert log_path.exists()


def test_record_is_noop_when_disabled(tmp_path):
    log_path = tmp_path / "node_metrics.jsonl"
    recorder = NodeMetricsRecorder(str(log_path), enabled=False)

    recorder.record("req-1", "retrieve", 123.0)

    assert not log_path.exists()


def test_record_swallows_write_errors(tmp_path, monkeypatch, capsys):
    # A log-write error (e.g. disk full) must never be allowed to break
    # the main answer flow for the user — record() must swallow the error,
    # not raise.
    log_path = tmp_path / "node_metrics.jsonl"
    recorder = NodeMetricsRecorder(str(log_path))

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(
        "src.services.node_metrics_service.Path.mkdir",
        boom,
    )

    recorder.record("req-1", "retrieve", 1.0)

    assert "Không ghi được metrics" in capsys.readouterr().out


def test_aggregate_computes_stats_per_node(tmp_path):
    log_path = tmp_path / "node_metrics.jsonl"
    recorder = NodeMetricsRecorder(str(log_path))
    recorder.record("req-1", "retrieve", 100.0)
    recorder.record("req-2", "retrieve", 200.0)
    recorder.record("req-3", "retrieve", 300.0)
    recorder.record("req-1", "generate", 50.0)

    stats = aggregate(str(log_path))

    assert stats["retrieve"] == {
        "count": 3,
        "avg_ms": 200.0,
        "min_ms": 100.0,
        "max_ms": 300.0,
        "median_ms": 200.0,
    }
    assert stats["generate"] == {
        "count": 1,
        "avg_ms": 50.0,
        "min_ms": 50.0,
        "max_ms": 50.0,
        "median_ms": 50.0,
    }


def test_aggregate_returns_empty_dict_when_log_missing(tmp_path):
    missing_path = tmp_path / "does_not_exist.jsonl"

    assert aggregate(str(missing_path)) == {}


def test_record_rotates_when_file_exceeds_max_bytes(tmp_path):
    log_path = tmp_path / "node_metrics.jsonl"
    # max_bytes=1 -> right after the first line, the file already exceeds
    # the threshold -> the next write must rotate before writing.
    recorder = NodeMetricsRecorder(str(log_path), max_bytes=1, backup_count=3)

    recorder.record("req-1", "retrieve", 10.0)
    recorder.record("req-2", "retrieve", 20.0)

    current = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert current["request_id"] == "req-2"

    backup = json.loads((tmp_path / "node_metrics.jsonl.1").read_text(encoding="utf-8").strip())
    assert backup["request_id"] == "req-1"


def test_record_drops_oldest_backup_beyond_backup_count(tmp_path):
    log_path = tmp_path / "node_metrics.jsonl"
    recorder = NodeMetricsRecorder(str(log_path), max_bytes=1, backup_count=2)

    # Every record() after the file already exists triggers a rotation
    # (max_bytes=1) -> 4 writes = 4 generations of data, with only 2
    # backups (.1, .2) kept.
    for i in range(4):
        recorder.record(f"req-{i}", "retrieve", float(i))

    assert not (tmp_path / "node_metrics.jsonl.3").exists()
    current = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert current["request_id"] == "req-3"
    backup_1 = json.loads(
        (tmp_path / "node_metrics.jsonl.1").read_text(encoding="utf-8").strip()
    )
    assert backup_1["request_id"] == "req-2"
    backup_2 = json.loads(
        (tmp_path / "node_metrics.jsonl.2").read_text(encoding="utf-8").strip()
    )
    assert backup_2["request_id"] == "req-1"


def test_start_new_window_moves_current_data_to_backup(tmp_path):
    log_path = tmp_path / "node_metrics.jsonl"
    # A large max_bytes -> a normal record() can't trigger a rotation on
    # its own.
    recorder = NodeMetricsRecorder(str(log_path), max_bytes=10_000)
    recorder.record("req-1", "retrieve", 10.0)

    recorder.start_new_window()

    assert not log_path.exists()
    backup = json.loads((tmp_path / "node_metrics.jsonl.1").read_text(encoding="utf-8").strip())
    assert backup["request_id"] == "req-1"

    recorder.record("req-2", "generate", 5.0)
    current = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert current["request_id"] == "req-2"


def test_start_new_window_is_safe_when_no_log_exists_yet(tmp_path):
    recorder = NodeMetricsRecorder(str(tmp_path / "node_metrics.jsonl"))

    recorder.start_new_window()  # must not raise even though nothing was ever written

    assert not (tmp_path / "node_metrics.jsonl.1").exists()


def test_aggregate_skips_blank_lines(tmp_path):
    log_path = tmp_path / "node_metrics.jsonl"
    log_path.write_text(
        '{"request_id": "req-1", "node": "retrieve", "duration_ms": 10.0}\n'
        "\n"
        '{"request_id": "req-2", "node": "retrieve", "duration_ms": 20.0}\n',
        encoding="utf-8",
    )

    stats = aggregate(str(log_path))

    assert stats["retrieve"]["count"] == 2
