"""Chạy LangSmith eval trên AskService thật, dùng bộ câu hỏi TỰ SOẠN (KHÔNG
phải traffic khách hàng thật — xem evals/dataset.py) theo 3 tiêu chí: rẽ
nhánh đúng, trích dẫn đúng nguồn, nội dung câu trả lời đúng.

Cần LANGSMITH_API_KEY trong .env (đăng ký/lấy key tại
https://smith.langchain.com/settings) để kết quả lên được dashboard
LangSmith — thiếu key sẽ báo lỗi rõ ràng ngay từ đầu thay vì chạy nửa chừng
mới lỗi.

Chạy: poetry run python evals/run_eval.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os  # noqa: E402

from langsmith import Client, evaluate  # noqa: E402

from evals.dataset import build_examples  # noqa: E402
from evals.evaluators import (  # noqa: E402
    answer_addresses_question,
    citations_are_grounded,
    status_matches_expected,
)
from src.core.config import get_settings  # noqa: E402
from src.services.ask_service import AskService  # noqa: E402


DATASET_NAME = "legalmate-ask-eval-dataset"


def _build_client(settings) -> Client:
    if not settings.langsmith_api_key:
        raise SystemExit(
            "Thiếu LANGSMITH_API_KEY trong .env — lấy key tại "
            "https://smith.langchain.com/settings rồi thử lại."
        )

    if settings.langsmith_project:
        # SDK LangSmith tự đọc project name từ biến môi trường này khi tạo
        # experiment — không có tham số project riêng trên Client/evaluate().
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project

    return Client(api_key=settings.langsmith_api_key)


def _sync_dataset(client: Client) -> str:
    """Đồng bộ Dataset THẬT trên LangSmith cho khớp đúng evals/dataset.py —
    LangSmith bắt buộc experiment phải gắn với 1 dataset đã tồn tại trên
    server (không chấp nhận Example tự tạo cục bộ), nên phải upload lên
    trước. Xoá-tạo-lại mỗi lần chạy để dataset trên đó luôn khớp code, không
    tích luỹ câu hỏi cũ/trùng lặp qua nhiều lần chạy.
    """
    if client.has_dataset(dataset_name=DATASET_NAME):
        client.delete_dataset(dataset_name=DATASET_NAME)

    client.create_dataset(
        dataset_name=DATASET_NAME,
        description=(
            "Bộ câu hỏi tự soạn để eval AskService (không phải traffic "
            "khách hàng thật) — nguồn: evals/dataset.py"
        ),
    )
    client.create_examples(dataset_name=DATASET_NAME, examples=build_examples())
    return DATASET_NAME


def main() -> None:
    settings = get_settings()
    client = _build_client(settings)
    dataset_name = _sync_dataset(client)

    service = AskService()

    def target(inputs: dict) -> dict:
        response = service.ask(inputs["question"], history=[])
        return {
            "answer": response.answer,
            "citations": [c.model_dump() for c in response.citations],
            "status": response.status.value,
        }

    evaluate(
        target,
        data=dataset_name,
        evaluators=[
            status_matches_expected,
            citations_are_grounded,
            answer_addresses_question,
        ],
        client=client,
        experiment_prefix="legalmate-ask-eval",
        description=(
            "Eval AskService trên bộ câu hỏi tự soạn — rẽ nhánh đúng, "
            "trích dẫn đúng nguồn, nội dung câu trả lời đúng."
        ),
    )


if __name__ == "__main__":
    main()
