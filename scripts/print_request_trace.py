"""In timeline CỦA MỘT REQUEST CỤ THỂ (node nào chạy, mất bao nhiêu giây,
theo đúng thứ tự thực thi) — đọc từ file JSONL do NodeMetricsRecorder ghi lúc
chạy traffic thật (xem ask_service.py: _timed_node). Khác với
print_node_metrics.py (thống kê TRUNG BÌNH qua nhiều request), script này chỉ
tập trung vào 1 request_id để xem đúng thứ tự + thời gian của 1 lượt hỏi cụ
thể. Không gọi dịch vụ ngoài nào (không LangSmith) — file log chỉ có tên
node + thời gian, không có nội dung câu hỏi/câu trả lời, nên an toàn dùng bất
kỳ lúc nào, kể cả trên server thật (khác scripts/debug_ask.py).

Không truyền request_id: mặc định lấy request GẦN NHẤT ghi trong file — tiện
để chạy thử 1 câu hỏi qua API xong, gọi ngay script này xem breakdown.

Chạy: poetry run python scripts/print_request_trace.py [request_id]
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

    # Mặc định: request_id của dòng CUỐI CÙNG trong file — record() ghi ngay
    # khi 1 node chạy xong nên dòng cuối luôn thuộc request mới nhất.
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
