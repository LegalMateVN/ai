"""Closes out the current measurement window before starting a new data
collection round for a report — old data is rolled into
node_metrics.jsonl.1 (still kept for cross-checking), NOT manually
deleted/gone for good like with rm.

Run: poetry run python scripts/reset_node_metrics_window.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.config import get_settings  # noqa: E402
from src.services.node_metrics_service import NodeMetricsRecorder  # noqa: E402


def main() -> None:
    settings = get_settings()
    recorder = NodeMetricsRecorder(
        settings.node_metrics_log_path,
        enabled=settings.node_metrics_enabled,
        max_bytes=settings.node_metrics_max_bytes,
        backup_count=settings.node_metrics_backup_count,
    )
    recorder.start_new_window()
    print(f"Đã chốt sổ. Dữ liệu mới sẽ ghi lại từ đầu vào: {settings.node_metrics_log_path}")
    print(f"Dữ liệu cũ vẫn còn ở: {settings.node_metrics_log_path}.1")


if __name__ == "__main__":
    main()
