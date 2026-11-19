"""Logs each LangGraph node's (AskService.app) real running time to a local
JSONL file, to aggregate real operational metrics (real requests, not fake
data) for reporting — see scripts/print_node_metrics.py and
scripts/generate_graph_diagram.py.

Only logs the node name + processing time, NEVER the user's
question/answer content — so it's safe to keep long-term on local disk,
and makes no outbound network request whatsoever (no LangSmith, no
third-party service).
"""

import json
from pathlib import Path
from statistics import mean, median
from typing import TypedDict


class NodeMetricsStats(TypedDict):
    count: int
    avg_ms: float
    min_ms: float
    max_ms: float
    median_ms: float


class NodeMetricsRecorder:
    """Rotates the file automatically once max_bytes is exceeded (like
    Python's standard RotatingFileHandler, but self-implemented instead of
    using logging.handlers — that handler keeps one file handle open for
    the whole process lifetime, which can lock the file on Windows when a
    test tries to clean up tmp_path; here every record() opens/writes/closes
    the file itself, holding nothing open).

    The current file (log_path) is always the MOST RECENT data — older
    ones shift down into log_path.1, .2, ... up to backup_count and then
    get overwritten (gone for good). Total disk usage is capped at roughly
    max_bytes * (backup_count + 1), it doesn't grow unbounded over time.
    """

    def __init__(
        self,
        log_path: str,
        enabled: bool = True,
        max_bytes: int = 5 * 1024 * 1024,
        backup_count: int = 5,
    ) -> None:
        self.log_path = Path(log_path)
        self.enabled = enabled
        self.max_bytes = max_bytes
        self.backup_count = backup_count

    def record(
        self, request_id: str, node: str, duration_ms: float, **extra: object
    ) -> None:
        """`extra` adds numeric/label fields to the row (token counts,
        finish_reason, first_chunk_ms of the answer nodes). None values
        are left out. Never pass question/answer text here.
        """
        if not self.enabled:
            return

        record = {
            "request_id": request_id,
            "node": node,
            "duration_ms": round(duration_ms, 2),
        }
        for key, value in extra.items():
            if value is None:
                continue
            record[key] = round(value, 2) if isinstance(value, float) else value

        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            if self._exceeds_max_bytes():
                self._rotate()
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except (OSError, TypeError, ValueError) as exc:
            # A failed metrics write/rotation (e.g. disk full, or an extra
            # field that isn't JSON-serializable) must never be allowed to
            # break the main answer flow for the user.
            print(f"[node_metrics] Không ghi được metrics: {exc}")

    def start_new_window(self) -> None:
        """Rolls all current data into a backup file (.1) and starts a
        fresh, empty file — called before starting a dedicated data
        collection window for a report, INSTEAD OF manually deleting the
        log file (the old data is preserved in .1 for later
        cross-checking/audit, not gone for good like with rm).
        """
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            if self.log_path.exists():
                self._rotate()
        except OSError as exc:
            print(f"[node_metrics] Không chốt được cửa sổ đo mới: {exc}")

    def _exceeds_max_bytes(self) -> bool:
        return self.log_path.exists() and self.log_path.stat().st_size >= self.max_bytes

    def _backup_path(self, index: int) -> Path:
        return Path(f"{self.log_path}.{index}")

    def _rotate(self) -> None:
        # Shifts older backup files up one slot (newest to oldest), the
        # oldest one at backup_count gets permanently overwritten by
        # Path.replace() — exactly as intended to cap total disk usage,
        # not keep unlimited history.
        for index in range(self.backup_count - 1, 0, -1):
            src = self._backup_path(index)
            if src.exists():
                src.replace(self._backup_path(index + 1))

        if self.log_path.exists():
            self.log_path.replace(self._backup_path(1))


def aggregate(log_path: str) -> dict[str, NodeMetricsStats]:
    """Reads the JSONL file written by NodeMetricsRecorder, returning
    processing-time (ms) statistics per node: count/avg/min/max/median.
    """
    durations_by_node: dict[str, list[float]] = {}

    path = Path(log_path)
    if not path.exists():
        return {}

    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            durations_by_node.setdefault(record["node"], []).append(
                record["duration_ms"]
            )
            # Time until the answer's first chunk reached the user, kept
            # as its own row in the report next to the node's total time.
            if "first_chunk_ms" in record:
                durations_by_node.setdefault(
                    f"{record['node']}.first_chunk", []
                ).append(record["first_chunk_ms"])

    return {
        node: {
            "count": len(durations),
            "avg_ms": round(mean(durations), 2),
            "min_ms": round(min(durations), 2),
            "max_ms": round(max(durations), 2),
            "median_ms": round(median(durations), 2),
        }
        for node, durations in durations_by_node.items()
    }
