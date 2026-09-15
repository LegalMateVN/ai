"""Runs a LangSmith eval against the real AskService, using a HAND-WRITTEN
question set (NOT real customer traffic — see evals/dataset.py) against 3
criteria: correct routing, correctly grounded citations, correct answer
content.

Requires LANGSMITH_API_KEY in .env (sign up/get a key at
https://smith.langchain.com/settings) for results to reach the LangSmith
dashboard — a missing key fails clearly up front instead of failing
partway through a run.

Run: poetry run python evals/run_eval.py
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
        # The LangSmith SDK reads the project name from this environment
        # variable itself when creating an experiment — there's no
        # separate project parameter on Client/evaluate().
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project

    return Client(api_key=settings.langsmith_api_key)


def _sync_dataset(client: Client) -> str:
    """Syncs the REAL Dataset on LangSmith to exactly match
    evals/dataset.py — LangSmith requires an experiment to be attached to
    a dataset that already exists on the server (it won't accept a
    locally-created Example), so it must be uploaded first. Deletes and
    recreates it on every run so the dataset up there always matches the
    code, instead of accumulating old/duplicate questions across runs.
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
