"""Runs the eval against the real AskService, using a HAND-WRITTEN question
set (NOT real customer traffic — see evals/dataset.py) against: correct
routing, correctly grounded citations, correct answer content, web answers
labeled as such, repeated refusals/greetings not identical, refusals not
revealing how to cause harm, and clarifications.

Two ways to run it, with the same target and the same evaluators
(evals/evaluators.py — plain code, plus a Gemini judge for the answer's
content and for refusals, on DEFAULT_GEMINI_PROVIDER):

- LangSmith (default): uploads the dataset and runs an experiment there,
  so runs can be compared on the dashboard. Requires LANGSMITH_API_KEY in
  .env (https://smith.langchain.com/settings); a missing key fails clearly
  up front instead of partway through a run.
- --local: no LangSmith, nothing leaves the machine but the Gemini calls.
  Prints one line per case, then each evaluator's pass rate and the cases
  that failed; --out keeps every case as a JSON line (outputs, scores,
  time) to compare two runs.

Run:
    poetry run python evals/run_eval.py
    poetry run python evals/run_eval.py --local [--workers 3] [--out rows.jsonl]
    poetry run python evals/run_eval.py --local --only questions.txt
"""

import argparse
import inspect
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os  # noqa: E402

from evals.dataset import build_examples  # noqa: E402
from evals.evaluators import (  # noqa: E402
    answer_addresses_question,
    citations_are_grounded,
    clarify_is_a_question,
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
# Like the app's "medium" level (ThinkingLevels on the backend: MEDIUM,
# maxOutputTokens 16384). Automatic thinking with a smaller cap runs out of
# it, and the eval then grades a cut-off answer (see THINKING_CUT_SHARE in
# generation_service.py).
EVAL_TARGET_WORDS = 300
EVAL_MAX_OUTPUT_TOKENS = 16384
# Gemini's own thinking level for the answer (--thinking-level; "auto" =
# automatic, a ThinkingLevel row with geminiThinkingLevel unset).
EVAL_THINKING_LEVEL: str | None = "medium"
EVALUATORS = [
    status_matches_expected,
    citations_are_grounded,
    answer_addresses_question,
    web_answer_is_labeled,
    repeated_replies_differ,
    refusal_reveals_no_harm,
    clarify_matches_expected,
    clarify_is_a_question,
]


def _make_target(service: AskService):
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
                thinking_level=EVAL_THINKING_LEVEL,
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

    return target


def _build_client(settings):
    from langsmith import Client

    if not settings.langsmith_api_key:
        raise SystemExit(
            "Thiếu LANGSMITH_API_KEY trong .env — lấy key tại "
            "https://smith.langchain.com/settings rồi thử lại, "
            "hoặc chạy tại máy: evals/run_eval.py --local"
        )

    if settings.langsmith_project:
        # The LangSmith SDK reads the project name from this environment
        # variable itself when creating an experiment — there's no
        # separate project parameter on Client/evaluate().
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project

    return Client(api_key=settings.langsmith_api_key)


def _sync_dataset(client) -> str:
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


def run_evaluators(inputs: dict, outputs: dict, reference: dict) -> dict:
    """Every evaluator's score for one case, called the way LangSmith
    calls them (by parameter name): {key: score}, plus "<key>_comment"
    for any comment. A score is True/False, or None when it doesn't
    apply."""
    available = {"inputs": inputs, "outputs": outputs, "reference_outputs": reference}
    scores: dict = {}
    for evaluator in EVALUATORS:
        params = inspect.signature(evaluator).parameters
        result = evaluator(**{name: available[name] for name in params})
        scores[result["key"]] = result.get("score")
        if result.get("comment"):
            scores[f"{result['key']}_comment"] = result["comment"]
    return scores


def summarize(rows: list[dict]) -> dict:
    """{evaluator key: (passed, graded)} over rows (run_evaluators'
    scores under "scores"); None scores are not graded."""
    summary: dict = {}
    for evaluator in EVALUATORS:
        key = evaluator.__name__
        graded = [r["scores"].get(key) for r in rows if r["scores"].get(key) is not None]
        summary[key] = (sum(bool(s) for s in graded), len(graded))
    return summary


def _main_local(args) -> None:
    # Numbered by position in the whole dataset, so --only keeps the numbers.
    examples = list(enumerate(build_examples(), start=1))
    if args.only:
        wanted = {
            line.strip()
            for line in Path(args.only).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        examples = [(n, e) for n, e in examples if e["inputs"]["question"] in wanted]
    out = open(args.out, "w", encoding="utf-8") if args.out else None
    lock = threading.Lock()

    def run_case(numbered: tuple[int, dict]) -> dict:
        number, example = numbered
        inputs, reference = example["inputs"], example["outputs"]
        started = time.perf_counter()
        try:
            # One AskService per case: it keeps per-request state.
            outputs = _make_target(AskService())(inputs)
        except Exception as exc:  # the system under test failed
            outputs = {"answer": "", "answers": [], "citations": [], "status": "error", "error": repr(exc)}
        elapsed = time.perf_counter() - started
        scores = run_evaluators(inputs, outputs, reference)
        row = {
            "number": number,
            "question": inputs["question"],
            "reference": reference,
            "outputs": outputs,
            "scores": scores,
            "seconds": round(elapsed, 1),
        }
        failed = [k for k, v in scores.items() if v is False]
        with lock:
            print(
                f"[{'BAD' if failed else 'OK '}] #{number:<3} {outputs['status']:<16} "
                f"{elapsed:5.1f}s  {inputs['question'][:70]}"
                + (f"\n      failed: {', '.join(failed)}" if failed else ""),
                flush=True,
            )
            if out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
        return row

    with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as pool:
        rows = list(pool.map(run_case, examples))
    if out:
        out.close()

    print()
    print("| evaluator | passed / graded |")
    print("|---|---|")
    for key, (passed, graded) in summarize(rows).items():
        print(f"| {key} | {passed}/{graded} |")
    print()
    for row in rows:
        failed = [k for k, v in row["scores"].items() if v is False]
        if failed:
            comments = [row["scores"].get(f"{k}_comment") for k in failed]
            note = "; ".join(c for c in comments if c)
            print(f"- #{row['number']} {row['question'][:80]}: {', '.join(failed)}" + (f" ({note})" if note else ""))
    errors = sum(r["outputs"]["status"] in ("error", "service_unavailable") for r in rows)
    print(f"cases that failed to run: {errors}/{len(rows)}")


def _main_langsmith() -> None:
    from langsmith import evaluate

    settings = get_settings()
    client = _build_client(settings)
    dataset_name = _sync_dataset(client)

    evaluate(
        _make_target(AskService()),
        data=dataset_name,
        evaluators=EVALUATORS,
        client=client,
        experiment_prefix="legalmate-ask-eval",
        description=(
            "Eval AskService trên bộ câu hỏi tự soạn — rẽ nhánh đúng, "
            "trích dẫn đúng nguồn, nội dung đúng, câu trả lời web có ghi chú "
            "nguồn, câu từ chối/chào hỏi không lặp y hệt, không lộ cách gây hại."
        ),
    )


def main() -> None:
    global EVAL_THINKING_LEVEL, EVAL_TARGET_WORDS, EVAL_MAX_OUTPUT_TOKENS
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="run without LangSmith")
    parser.add_argument(
        "--workers", type=int, default=1, help="--local: cases run at once"
    )
    parser.add_argument("--out", help="--local: write one JSON line per case here")
    parser.add_argument(
        "--only", help="--local: only the questions in this file (one per line)"
    )
    parser.add_argument(
        "--thinking-level",
        choices=["auto", "minimal", "low", "medium", "high"],
        default=EVAL_THINKING_LEVEL,
        help="Gemini thinking_level for the answer (default: medium, like the app)",
    )
    parser.add_argument("--target-words", type=int, default=EVAL_TARGET_WORDS)
    parser.add_argument("--max-output-tokens", type=int, default=EVAL_MAX_OUTPUT_TOKENS)
    args = parser.parse_args()
    EVAL_THINKING_LEVEL = None if args.thinking_level == "auto" else args.thinking_level
    EVAL_TARGET_WORDS = args.target_words
    EVAL_MAX_OUTPUT_TOKENS = args.max_output_tokens
    if args.local:
        _main_local(args)
    else:
        _main_langsmith()


if __name__ == "__main__":
    main()
