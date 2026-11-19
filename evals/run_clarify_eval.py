"""Measures how often the assistant asks a clarifying question, locally —
no LangSmith needed (the full eval in run_eval.py needs LANGSMITH_API_KEY).

Runs the evals/dataset.py cases that say whether a clarification is
expected (expected_clarify not None): the clear questions (should be ~0%),
the ambiguous ones (should mostly clarify) and the user's replies to a
clarification (must be 0%: never two in a row). Calls the real AskService,
so it needs GEMINI_API_KEY (and the document store/web search the service
normally uses). Prints one line per case and the rate per group.

Run:
    poetry run python evals/run_clarify_eval.py            # every case
    poetry run python evals/run_clarify_eval.py --limit 3  # 3 per group
"""

import argparse
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.dataset import build_examples  # noqa: E402
from evals.evaluators import (  # noqa: E402
    clarify_is_one_short_question,
    clarify_rates,
)
from src.schemas.ask import ChatTurn  # noqa: E402
from src.services.ask_service import AskService  # noqa: E402


# Same as run_eval.py (the backend's "medium" preset); not imported from
# there so this runs without the langsmith package.
EVAL_TARGET_WORDS = 300
EVAL_MAX_OUTPUT_TOKENS = 8192


def _group(reference: dict) -> str:
    if reference.get("after_clarify"):
        return "after_clarify"
    return "ambiguous" if reference["expected_clarify"] else "clear"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="max cases per group")
    args = parser.parse_args()

    cases = [e for e in build_examples() if e["outputs"].get("expected_clarify") is not None]
    if args.limit:
        taken: dict[str, int] = {}
        picked = []
        for case in cases:
            group = _group(case["outputs"])
            if taken.get(group, 0) < args.limit:
                taken[group] = taken.get(group, 0) + 1
                picked.append(case)
        cases = picked

    rows = []
    for case in cases:
        inputs, reference = case["inputs"], case["outputs"]
        started = time.perf_counter()
        response = AskService().ask(
            inputs["question"],
            history=[ChatTurn(**turn) for turn in inputs.get("history") or []],
            target_words=EVAL_TARGET_WORDS,
            max_output_tokens=EVAL_MAX_OUTPUT_TOKENS,
        )
        outputs = {"status": response.status.value, "answer": response.answer}
        rows.append((outputs, reference))
        shape = clarify_is_one_short_question(outputs, reference)["score"]
        ok = (outputs["status"] == "clarify") == reference["expected_clarify"]
        print(
            f"[{'OK ' if ok else 'BAD'}] {_group(reference):<13} "
            f"{outputs['status']:<10} {time.perf_counter() - started:5.1f}s  "
            f"{inputs['question'][:70]}"
        )
        preview = " ".join(response.answer.split())[:160]
        print(f"      -> {preview}{'' if shape is None else f'  (one short question: {shape})'}")

    print()
    for group, (clarified, total) in sorted(clarify_rates(rows).items()):
        print(f"clarify rate {group:<13} {clarified}/{total} = {clarified / total:.0%}")


if __name__ == "__main__":
    main()
