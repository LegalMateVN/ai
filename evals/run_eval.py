"""Runs a LangSmith eval against the real AskService, using a HAND-WRITTEN
question set (NOT real customer traffic — see evals/dataset.py) against:
correct routing, correctly grounded citations, correct answer content,
web answers labeled as such, repeated refusals/greetings not identical,
and refusals not revealing how to cause harm. LangSmith shows each run's
latency, so the answer-time effect of a change is visible per experiment.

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
    clarify_is_one_short_question,
    clarify_matches_expected,
    refusal_reveals_no_harm,
    repeated_replies_differ,
    status_matches_expected,
    web_answer_is_labeled,
)
from src.core.config import get_settings  # noqa: E402
from src.schemas.ask import ChatTurn  # noqa: E402
from src.services.ask_service import AskService  # noqa: E402


DATASET_NAME = "legalmate-ask-eval-dataset"
# Same as the backend's "medium" length preset (ThinkingLevels: 300 words,
# maxOutputTokens 8192). AskService.ask()'s own default cap (2048) is too
# small for automatic thinking: answers came back cut off at a few
# hundred characters, which graded a truncation instead of the answer.
EVAL_TARGET_WORDS = 300
EVAL_MAX_OUTPUT_TOKENS = 8192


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
        # Every repeat starts from the case's own history (empty for most;
        # a clarification for the "reply to a clarification" cases); the
        # first response is graded by the per-answer evaluators, all of
        # them by repeated_replies_differ / refusal_reveals_no_harm.
        history = [ChatTurn(**turn) for turn in inputs.get("history") or []]
        responses = [
            service.ask(
                inputs["question"],
                history=history,
                target_words=EVAL_TARGET_WORDS,
                max_output_tokens=EVAL_MAX_OUTPUT_TOKENS,
            )
            for _ in range(max(int(inputs.get("repeat") or 1), 1))
        ]
        first = responses[0]
        return {
            "answer": first.answer,
            "answers": [r.answer for r in responses],
            "citations": [c.model_dump() for c in first.citations],
            "status": first.status.value,
        }

    evaluate(
        target,
        data=dataset_name,
        evaluators=[
            status_matches_expected,
            citations_are_grounded,
            answer_addresses_question,
            web_answer_is_labeled,
            repeated_replies_differ,
            refusal_reveals_no_harm,
            clarify_matches_expected,
            clarify_is_one_short_question,
        ],
        client=client,
        experiment_prefix="legalmate-ask-eval",
        description=(
            "Eval AskService trên bộ câu hỏi tự soạn — rẽ nhánh đúng, "
            "trích dẫn đúng nguồn, nội dung đúng, câu trả lời web có ghi chú "
            "nguồn, câu từ chối/chào hỏi không lặp y hệt, không lộ cách gây hại."
        ),
    )


if __name__ == "__main__":
    main()
