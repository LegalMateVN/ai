"""Sinh sơ đồ Mermaid THẬT của graph LangGraph đang chạy trong AskService —
đọc trực tiếp từ StateGraph đã compile trong ask_service.py, không phải hình
vẽ tay, nên code đổi thì sơ đồ đổi theo.

Chỉ dùng draw_mermaid() (trả về text) — KHÔNG dùng draw_mermaid_png(), vì
biến thể đó gọi ra dịch vụ public mermaid.ink để rasterize ảnh. Ở đây build
xong text thì mermaid được render local (VS Code preview, hoặc dán vào
artifact) — không có request mạng nào ra ngoài.

Chạy: poetry run python scripts/generate_graph_diagram.py
"""

import sys
from pathlib import Path

# Console mặc định trên Windows dùng codepage cp1252, không encode được tiếng
# Việt có dấu -> ép UTF-8 để print() không crash khi chạy ngoài terminal.
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.services.ask_service import AskService  # noqa: E402

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "graph_diagram.mmd"


def main() -> None:
    service = AskService()
    mermaid = service.app.get_graph().draw_mermaid()

    OUTPUT_PATH.write_text(mermaid, encoding="utf-8")
    print(f"Đã ghi sơ đồ graph thật vào: {OUTPUT_PATH}")
    print("Render bằng VS Code (extension Markdown Preview Mermaid Support),")
    print("mermaid.live, hoặc dán trực tiếp nội dung file vào Claude/artifact.")


if __name__ == "__main__":
    main()
