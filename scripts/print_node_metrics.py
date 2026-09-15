"""Prints a table of each node's REAL running-time statistics — reads the
JSONL file written by NodeMetricsRecorder while running real traffic (see
ask_service.py: _timed_node). This file only contains the node name +
duration, no question/answer content at all, so the numbers here are safe
to put into a report.

Run: poetry run python scripts/print_node_metrics.py
"""

import sys
from pathlib import Path

# Windows' default console uses the cp1252 codepage, which can't encode
# accented Vietnamese text -> force UTF-8 so print() doesn't crash when run
# outside a terminal.
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.config import get_settings  # noqa: E402
from src.services.node_metrics_service import aggregate  # noqa: E402


def main() -> None:
    settings = get_settings()
    stats = aggregate(settings.node_metrics_log_path)

    if not stats:
        print(f"Chưa có dữ liệu trong: {settings.node_metrics_log_path}")
        print("Hãy chạy thử vài câu hỏi thật qua hệ thống trước, rồi chạy lại script này.")
        return

    total_requests = max(s["count"] for s in stats.values())
    header = f"{'node':<32}{'lượt':>8}{'% traffic':>12}{'avg (ms)':>12}{'median (ms)':>14}{'min (ms)':>12}{'max (ms)':>12}"
    print(header)
    print("-" * len(header))

    for node, s in sorted(stats.items(), key=lambda item: item[1]["count"], reverse=True):
        pct = s["count"] / total_requests * 100
        print(
            f"{node:<32}{s['count']:>8}{pct:>11.1f}%{s['avg_ms']:>12.1f}"
            f"{s['median_ms']:>14.1f}{s['min_ms']:>12.1f}{s['max_ms']:>12.1f}"
        )


if __name__ == "__main__":
    main()
