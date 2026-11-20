"""Measures how often the assistant asks a clarifying question, locally —
no LangSmith needed (the full eval in run_eval.py needs LANGSMITH_API_KEY).

Runs the evals/dataset.py cases that say whether a clarification is
expected (expected_clarify not None): the clear questions (should be ~0%),
the ambiguous ones (should mostly clarify) and the user's replies to a
clarification (must be 0%: never two in a row). Calls the real AskService,
so it needs GEMINI_API_KEY (and the document store/web search the service
normally uses). Prints one line per case and the rate per group.

Each answer is also compared with every prompt under src/prompts/generation
(src/services/prompt_overlap.py): a long verbatim run means the model wrote
its instructions into the answer — the "leak" ai-upgrade-plan.md F2/F3 is
about. Runs of NOTABLE_RUN_CHARS or more are counted.

Run:
    poetry run python evals/run_clarify_eval.py              # every case once
    poetry run python evals/run_clarify_eval.py --limit 3    # 3 per group
    poetry run python evals/run_clarify_eval.py --repeat 3   # each case 3 times
"""

import argparse
import statistics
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
from src.services.prompt_overlap import (  # noqa: E402
    NOTABLE_RUN_CHARS,
    longest_shared_run,
)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "src" / "prompts" / "generation"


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
    parser.add_argument("--repeat", type=int, default=1, help="runs per case")
    args = parser.parse_args()
    # Every instruction the answer (or clarify decision) model could copy.
    instructions = "\n".join(p.read_text(encoding="utf-8") for p in PROMPTS_DIR.glob("*.md"))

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
    seconds: dict[str, list[float]] = {}
    notable_runs = 0
    for run in range(1, args.repeat + 1):
        for case in cases:
            inputs, reference = case["inputs"], case["outputs"]
            started = time.perf_counter()
            response = AskService().ask(
                inputs["question"],
                history=[ChatTurn(**turn) for turn in inputs.get("history") or []],
                target_words=EVAL_TARGET_WORDS,
                max_output_tokens=EVAL_MAX_OUTPUT_TOKENS,
            )
            elapsed = time.perf_counter() - started
            outputs = {"status": response.status.value, "answer": response.answer}
            rows.append((outputs, reference))
            seconds.setdefault(outputs["status"], []).append(elapsed)
            shape = clarify_is_one_short_question(outputs, reference)["score"]
            ok = (outputs["status"] == "clarify") == reference["expected_clarify"]
            run_text = longest_shared_run(response.answer, instructions)
            notable_runs += len(run_text) >= NOTABLE_RUN_CHARS
            print(
                f"[{'OK ' if ok else 'BAD'}] run {run} {_group(reference):<13} "
                f"{outputs['status']:<10} {elapsed:5.1f}s  overlap {len(run_text):3d}  "
                f"{inputs['question'][:70]}",
                flush=True,
            )
            preview = " ".join(response.answer.split())[:160]
            print(f"      -> {preview}{'' if shape is None else f'  (one short question: {shape})'}")
            if len(run_text) >= NOTABLE_RUN_CHARS:
                print(f"      !! shares with the prompts: {run_text!r}")

    print()
    for group, (clarified, total) in sorted(clarify_rates(rows).items()):
        print(f"clarify rate {group:<13} {clarified}/{total} = {clarified / total:.0%}")
    for status, values in sorted(seconds.items()):
        print(
            f"time {status:<10} median {statistics.median(values):5.1f}s  "
            f"max {max(values):5.1f}s  ({len(values)} turns)"
        )
    print(f"answers sharing >= {NOTABLE_RUN_CHARS} chars with the prompts: {notable_runs}/{len(rows)}")


if __name__ == "__main__":
    main()
