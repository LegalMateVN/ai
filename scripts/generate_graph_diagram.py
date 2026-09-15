"""Generates the REAL Mermaid diagram of the LangGraph graph running inside
AskService — reads directly from the compiled StateGraph in
ask_service.py, not a hand-drawn picture, so the diagram changes whenever
the code does.

Only uses draw_mermaid() (returns text) — NOT draw_mermaid_png(), since
that variant calls out to the public mermaid.ink service to rasterize an
image. Here, once the text is built, mermaid gets rendered locally (VS
Code preview, or pasted into an artifact) — no outbound network request.

Run: poetry run python scripts/generate_graph_diagram.py
"""

import sys
from pathlib import Path

# Windows' default console uses the cp1252 codepage, which can't encode
# accented Vietnamese text -> force UTF-8 so print() doesn't crash when run
# outside a terminal.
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
