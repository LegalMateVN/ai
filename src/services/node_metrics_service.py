"""Ghi lại thời gian chạy thật của từng node trong graph LangGraph
(AskService.app) ra file JSONL cục bộ, để tổng hợp số liệu vận hành thật
(request thật, không phải data giả) phục vụ báo cáo — xem
scripts/print_node_metrics.py và scripts/generate_graph_diagram.py.

Chỉ ghi tên node + thời gian xử lý, KHÔNG ghi nội dung câu hỏi/câu trả lời
của người dùng — nên an toàn để giữ lâu dài trên đĩa cục bộ, và không có bất
kỳ request mạng nào ra ngoài (không LangSmith, không dịch vụ thứ 3 nào).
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
    """Tự xoay vòng file khi vượt max_bytes (giống RotatingFileHandler chuẩn
    của Python, nhưng tự implement thay vì dùng logging.handlers — handler đó
    giữ 1 file handle mở suốt vòng đời process, dễ kẹt file trên Windows khi
    test dọn tmp_path; ở đây mỗi record() tự mở/ghi/đóng file, không giữ gì).

    File hiện tại (log_path) luôn là dữ liệu MỚI NHẤT — các bản cũ hơn dồn
    dần sang log_path.1, .2, ... tới backup_count rồi bị ghi đè (mất hẳn).
    Tổng dung lượng tối đa trên đĩa bị chặn ở khoảng
    max_bytes * (backup_count + 1), không phình to vô hạn theo thời gian.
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

    def record(self, request_id: str, node: str, duration_ms: float) -> None:
        if not self.enabled:
            return

        record = {
            "request_id": request_id,
            "node": node,
            "duration_ms": round(duration_ms, 2),
        }

        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            if self._exceeds_max_bytes():
                self._rotate()
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            # Ghi/xoay vòng metrics thất bại (vd hết dung lượng đĩa) không
            # được phép làm hỏng luồng trả lời chính cho người dùng.
            print(f"[node_metrics] Không ghi được metrics: {exc}")

    def start_new_window(self) -> None:
        """Chốt toàn bộ dữ liệu đang có sang file backup (.1) và bắt đầu 1
        file rỗng mới — gọi trước khi bắt đầu 1 đợt thu thập số liệu riêng
        cho báo cáo, THAY vì xoá tay file log (dữ liệu cũ vẫn được giữ lại
        trong .1 để đối chiếu/audit sau này, không mất hẳn như rm).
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
        # Đẩy các file backup cũ lên 1 bậc (mới nhất tới cũ nhất), file bậc
        # backup_count cũ nhất bị Path.replace() ghi đè mất hẳn — đúng ý đồ
        # giới hạn tổng dung lượng, không giữ lịch sử vô hạn.
        for index in range(self.backup_count - 1, 0, -1):
            src = self._backup_path(index)
            if src.exists():
                src.replace(self._backup_path(index + 1))

        if self.log_path.exists():
            self.log_path.replace(self._backup_path(1))


def aggregate(log_path: str) -> dict[str, NodeMetricsStats]:
    """Đọc file JSONL đã ghi bởi NodeMetricsRecorder, trả về thống kê thời
    gian xử lý (ms) của mỗi node: count/avg/min/max/median.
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
