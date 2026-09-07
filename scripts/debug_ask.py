"""Chạy 1 câu hỏi qua AskService thật, bật LangSmith tracing CHỈ trong tiến
trình này để xem trực quan trên dashboard LangSmith: request đi qua node nào,
mỗi node mất bao nhiêu giây, input/output từng bước — LangGraph tự sinh 1
span lồng nhau cho mỗi node trong graph, không cần thêm code nào khác.

CHỈ dùng câu hỏi TỰ NGHĨ RA để test, KHÔNG dùng câu hỏi/dữ liệu khách hàng
thật — cùng nguyên tắc với evals/dataset.py. Biến môi trường bật tracing chỉ
set trong tiến trình chạy script này, KHÔNG ghi vào .env/main.py/server thật
— xem src/core/config.py (langsmith_api_key) để biết lý do KHÔNG bật
LangSmith tracing trên traffic thật (bảo mật dữ liệu khách hàng).

Cần LANGSMITH_API_KEY trong .env (đăng ký/lấy key tại
https://smith.langchain.com/settings).

Chạy: poetry run python scripts/debug_ask.py "Bộ luật Hình sự có nhiệm vụ gì?"
"""

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os  # noqa: E402

from src.core.config import get_settings  # noqa: E402

# Project riêng cho debug thủ công, tách khỏi project của evals/run_eval.py
# — dễ dọn/lọc trên dashboard, không lẫn với các đợt eval tự động.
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

    # Lượt mở đầu (nếu có) chạy THẬT nhưng KHÔNG trace — chỉ để dựng lịch sử
    # hội thoại thật cho lượt chính, không phải request đang cần debug.
    #
    # QUAN TRỌNG: bản thân việc GỌI graph 1 lần lúc tracing đang tắt (dù
    # không nằm trong `with trace(...)`) làm SDK ghi nhớ "tracing disabled"
    # vào 1 biến toàn cục nội bộ (langsmith._internal._context
    # .GLOBAL_TRACING_ENABLED) — biến này KHÔNG tự reset theo từng lệnh gọi,
    # nên bật lại LANGSMITH_TRACING=true sau đó cho lượt chính KHÔNG đủ, SDK
    # vẫn coi tracing đang tắt (đã test thật: root run không hề được POST
    # lên server dù code chạy không lỗi gì). Phải ép bật lại tường minh bằng
    # `tracing_context(enabled=True)` (context manager công khai của SDK,
    # tự khôi phục trạng thái cũ sau khi thoát khối) bao quanh lượt chính.
    history: list[ChatTurn] = []
    if args.with_history:
        print(f"Đang chạy lượt mở đầu (không trace): {args.with_history}")
        opening = service.ask(args.with_history, history=[])
        print(f"-> assistant trả lời: {opening.answer}\n")
        history = [
            ChatTurn(role=ChatRole.USER, content=args.with_history),
            ChatTurn(role=ChatRole.ASSISTANT, content=opening.answer),
        ]

    # Chỉ set trong tiến trình này (không ghi vào .env, không ảnh hưởng server
    # thật) — set NGAY TRƯỚC lượt chính (không phải đầu hàm main()), dù như
    # giải thích ở trên, biến môi trường thôi vẫn chưa đủ cho lượt thứ 2.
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

    # trace() tự resolve 1 client mặc định (đọc từ biến môi trường vừa set) và
    # gán vào run_tree.client — dùng ĐÚNG client đó để flush (không tự tạo
    # Client() riêng: đã test thật và thấy tạo client riêng làm trace bị rớt
    # âm thầm, khả năng do xung đột với client mà LangGraph tự dùng để trace
    # từng node con). Client gom lệnh ghi vào hàng đợi nền, gửi bất đồng bộ —
    # script ngắn, thoát ngay sau khi in kết quả nên cần đợi gửi xong hẳn.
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
