"""Runs one question through the real AskService, enabling LangSmith
tracing ONLY within this process to visualize it on the LangSmith
dashboard: which node the request went through, how long each node took,
input/output at each step — LangGraph automatically generates a nested
span for each node in the graph, no extra code needed.

ONLY use MADE-UP questions for testing, NEVER real customer
questions/data — same principle as evals/dataset.py. The environment
variable enabling tracing is only set within this script's own process,
NEVER written to .env/main.py/the real server — see src/core/config.py
(langsmith_api_key) for why LangSmith tracing is NOT enabled on real
traffic (customer data privacy).

Requires LANGSMITH_API_KEY in .env (sign up/get a key at
https://smith.langchain.com/settings).

Run: poetry run python scripts/debug_ask.py "Bộ luật Hình sự có nhiệm vụ gì?"
"""

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os  # noqa: E402

from src.core.config import get_settings  # noqa: E402

# A dedicated project for manual debugging, separate from evals/run_eval.py's
# project — easier to clean up/filter on the dashboard, doesn't mix with
# automated eval runs.
DEBUG_PROJECT_SUFFIX = "-debug"

EPILOG = """\
Ví dụ:
  1 lượt:
    poetry run python scripts/debug_ask.py "Bộ luật Hình sự có nhiệm vụ gì?"

  2 lượt, để test node reformat/rewrite (cần lịch sử hội thoại) — lượt mở
  đầu chạy THẬT để lấy câu trả lời thật làm history, KHÔNG trace (chỉ là
  bước dựng ngữ cảnh phụ, không phải request đang debug):
    poetry run python scripts/debug_ask.py \\
      --with-history "Bộ luật Hình sự có nhiệm vụ gì?" \\
      "Trả lời ngắn gọn hơn"
"""


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy 1 câu hỏi qua AskService thật, có trace LangSmith.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--with-history",
        metavar="CÂU_HỎI_MỞ_ĐẦU",
        help=(
            "Chạy THẬT câu hỏi này trước để lấy câu trả lời thật, dùng làm "
            "lịch sử hội thoại (1 lượt user + 1 lượt assistant) cho câu hỏi "
            "chính — để test node reformat (vd 'Trả lời ngắn gọn hơn') hoặc "
            "rewrite câu hỏi phụ thuộc ngữ cảnh (vd 'Vậy còn ... thì sao'). "
            "Lượt mở đầu này không trace, chỉ có lượt chính mới trace."
        ),
    )
    parser.add_argument(
        "question",
        nargs="+",
        help="Câu hỏi TỰ NGHĨ RA muốn debug (không phải dữ liệu khách hàng thật).",
    )
    return parser.parse_args()


def main() -> None:
    settings = get_settings()

    if not settings.langsmith_api_key:
        raise SystemExit(
            "Thiếu LANGSMITH_API_KEY trong .env — lấy key tại "
            "https://smith.langchain.com/settings rồi thử lại."
        )

    args = _parse_args()
    question = " ".join(args.question).strip()

    from src.schemas.ask import ChatRole, ChatTurn  # noqa: E402
    from src.services.ask_service import AskService  # noqa: E402

    service = AskService()

    # The opening turn (if any) runs FOR REAL but is NOT traced — it's only
    # there to build real conversation history for the main turn, it isn't
    # the request being debugged.
    #
    # IMPORTANT: simply CALLING the graph once while tracing is off (even
    # outside `with trace(...)`) makes the SDK remember "tracing disabled"
    # in an internal global variable (langsmith._internal._context
    # .GLOBAL_TRACING_ENABLED) — this variable does NOT reset itself
    # between calls, so just turning LANGSMITH_TRACING=true back on
    # afterward for the main turn is NOT enough, the SDK still treats
    # tracing as disabled (really tested: the root run never got POSTed to
    # the server even though the code ran with no errors). Must explicitly
    # force it back on with `tracing_context(enabled=True)` (the SDK's
    # public context manager, which restores the previous state on exit)
    # wrapped around the main turn.
    history: list[ChatTurn] = []
    if args.with_history:
        print(f"Đang chạy lượt mở đầu (không trace): {args.with_history}")
        opening = service.ask(args.with_history, history=[])
        print(f"-> assistant trả lời: {opening.answer}\n")
        history = [
            ChatTurn(role=ChatRole.USER, content=args.with_history),
            ChatTurn(role=ChatRole.ASSISTANT, content=opening.answer),
        ]

    # Only set within this process (not written to .env, doesn't affect
    # the real server) — set RIGHT BEFORE the main turn (not at the top of
    # main()), though as explained above, the environment variable alone
    # still isn't enough for the second turn.
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    project = (settings.langsmith_project or "legalmate") + DEBUG_PROJECT_SUFFIX
    os.environ["LANGSMITH_PROJECT"] = project

    from langsmith.run_helpers import trace, tracing_context  # noqa: E402

    with (
        tracing_context(enabled=True),
        trace(
            name="debug_ask",
            project_name=project,
            inputs={
                "question": question,
                "history": [t.model_dump() for t in history],
            },
        ) as run_tree,
    ):
        response = service.ask(question, history=history)
        run_tree.end(
            outputs={
                "answer": response.answer,
                "status": response.status.value,
                "citations": [c.model_dump() for c in response.citations],
            }
        )

    # trace() resolves its own default client (reading the environment
    # variables just set) and assigns it to run_tree.client — flush using
    # THAT EXACT client (don't create a separate Client(): really tested
    # and found that creating a separate client silently dropped traces,
    # likely from conflicting with the client LangGraph uses internally to
    # trace each child node). The client batches writes into a background
    # queue, sent asynchronously — this is a short script that exits right
    # after printing the result, so it needs to wait for the send to
    # actually finish.
    run_tree.client.flush()

    print(f"status: {response.status.value}")
    print(f"answer: {response.answer}")
    print()
    try:
        print(f"Xem trace (từng node + thời gian) tại: {run_tree.get_url()}")
    except Exception:
        print(
            f"Không lấy được link trực tiếp — mở https://smith.langchain.com/, "
            f"chọn project '{project}', xem trace mới nhất."
        )


if __name__ == "__main__":
    main()
