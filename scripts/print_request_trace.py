"""Prints the timeline OF ONE SPECIFIC REQUEST (which node ran, how long it
took, in actual execution order) — reads the JSONL file written by
NodeMetricsRecorder while running real traffic (see ask_service.py:
_timed_node). Unlike print_node_metrics.py (AVERAGE statistics across many
requests), this script focuses on a single request_id to see the exact
order + timing of one specific question turn. Calls no external service
(not LangSmith) — the log file only has node name + duration, no
question/answer content, so it's safe to use anytime, even against a real
server (unlike scripts/debug_ask.py).

No request_id given: defaults to the MOST RECENT request in the file —
convenient for running a test question through the API and immediately
calling this script to see the breakdown.

Run: poetry run python scripts/print_request_trace.py [request_id]
"""

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.config import get_settings  # noqa: E402


def _load_records(log_path: str) -> list[dict]:
    path = Path(log_path)
    if not path.exists():
        return []

    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> None:
    settings = get_settings()
    records = _load_records(settings.node_metrics_log_path)

    if not records:
        print(f"Chưa có dữ liệu trong: {settings.node_metrics_log_path}")
        print("Hãy chạy thử 1 câu hỏi thật qua hệ thống trước, rồi chạy lại script này.")
        return

    # Default: the request_id of the LAST line in the file — record()
    # writes as soon as a node finishes, so the last line always belongs
    # to the most recent request.
    request_id = sys.argv[1] if len(sys.argv) > 1 else records[-1]["request_id"]

    rows = [r for r in records if r["request_id"] == request_id]
    if not rows:
        print(f"Không tìm thấy request_id: {request_id}")
        return

    total_ms = sum(r["duration_ms"] for r in rows)

    print(f"request_id: {request_id}")
    print(f"tổng thời gian các node đã ghi: {total_ms:.1f}ms\n")

    header = f"{'#':<4}{'node':<32}{'ms':>10}{'% tổng':>10}{'cộng dồn (ms)':>16}"
    print(header)
    print("-" * len(header))

    cumulative = 0.0
    for i, r in enumerate(rows, start=1):
        cumulative += r["duration_ms"]
        pct = (r["duration_ms"] / total_ms * 100) if total_ms else 0
        print(
            f"{i:<4}{r['node']:<32}{r['duration_ms']:>10.1f}{pct:>9.1f}%{cumulative:>16.1f}"
        )


if __name__ == "__main__":
    main()
