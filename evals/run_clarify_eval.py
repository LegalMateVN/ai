"""Measures how often the assistant asks a clarifying question, locally —
no LangSmith needed (the full eval in run_eval.py needs LANGSMITH_API_KEY).

Runs the evals/dataset.py cases that say whether a clarification is
expected (expected_clarify not None): the clear questions (should be ~0%),
the ambiguous ones (should mostly clarify) and the user's replies to a
clarification (must be 0%: never two in a row). The held-out cases
(held_out=True, never used to tune the decision prompt) are reported as
their own groups. Calls the real AskService.ask_stream, so it needs the
Gemini provider (and the document store/web search the service normally
uses). Prints one line per turn, then per group: the clarify rate, the
median time to the first chunk shown (the answer's first words, or the
clarifying question), the decision call's time, decision errors and
timeouts, and the turn's tokens.

The decision is configured like the service (CLARIFY_DECISION_MODEL,
CLARIFY_DECISION_THINKING_BUDGET, CLARIFY_DECISION_MODE,
CLARIFY_DECISION_TIMEOUT_SECONDS in the environment), so comparing
configurations is one run per set of variables.

Turn tokens are what the service reports in the "done" event. A parallel
-mode turn that asks drops the answer call mid-way: its tokens are not
reported (Gemini gives usage only at the end of a stream), so for those
turns the real cost is higher than shown.

Each answer is also compared with every prompt under src/prompts/generation
(src/services/prompt_overlap.py): a long verbatim run means the model wrote
its instructions into the answer — the "leak" ai-upgrade-plan.md F2/F3 is
about. Runs of NOTABLE_RUN_CHARS or more are counted. A web answer's
opening italic disclaimer is left out: system_web.md asks for it.

Run:
    poetry run python evals/run_clarify_eval.py              # every case once
    poetry run python evals/run_clarify_eval.py --limit 3    # 3 per group
    poetry run python evals/run_clarify_eval.py --repeat 3   # each case 3 times
    poetry run python evals/run_clarify_eval.py --workers 4 --out rows.jsonl
"""

import argparse
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.dataset import build_examples  # noqa: E402
from evals.evaluators import (  # noqa: E402
    CLARIFY_REVIEW_WORDS,
    clarify_is_one_short_question,
    clarify_lengths,
    clarify_rates,
)
from src.core.config import get_settings  # noqa: E402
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
        group = "after_clarify"
    else:
        group = "ambiguous" if reference["expected_clarify"] else "clear"
    return f"held_out/{group}" if reference.get("held_out") else group


def _run_turn(case: dict, instructions: str) -> dict:
    """One turn through ask_stream, with the clarify decision recorded."""
    inputs, reference = case["inputs"], case["outputs"]
    service = AskService()
    decisions: list = []
    decide = service.generator.decide_clarify

    def recording_decide(*args, **kwargs):
        decision = decide(*args, **kwargs)
        decisions.append(decision)
        return decision

    service.generator.decide_clarify = recording_decide
    started = time.perf_counter()
    first_chunk = None
    answer = ""
    done: dict = {}
    for event in service.ask_stream(
        inputs["question"],
        history=[ChatTurn(**turn) for turn in inputs.get("history") or []],
        target_words=EVAL_TARGET_WORDS,
        max_output_tokens=EVAL_MAX_OUTPUT_TOKENS,
    ):
        if event["type"] == "chunk":
            if first_chunk is None:
                first_chunk = time.perf_counter() - started
            answer += event["text"]
        elif event["type"] == "done":
            done = event
    elapsed = time.perf_counter() - started
    timeout_ms = get_settings().clarify_decision_timeout_seconds * 1000
    decision = decisions[0] if decisions else None
    usage = done.get("token_usage") or {}
    return {
        "question": inputs["question"],
        "group": _group(reference),
        "reference": reference,
        "status": done.get("status", "error"),
        "answer": answer,
        "first_chunk_s": first_chunk,
        "total_s": elapsed,
        "decided": decision is not None,
        "decision_ms": None if decision is None else round(decision.elapsed_ms),
        # A failed call comes back with no reasoning at all (decide_clarify).
        "decision_error": decision is not None and not decision.reason,
        "decision_timeout": decision is not None and decision.elapsed_ms > timeout_ms,
        "decision_reason": "" if decision is None else decision.reason,
        "decision_tokens": None if decision is None else decision.usage.total_tokens,
        "turn_tokens": usage.get("total_tokens"),
        "overlap": len(longest_shared_run(_without_web_disclaimer(answer), instructions)),
    }


def _without_web_disclaimer(answer: str) -> str:
    """A web answer must open with an italic line paraphrasing
    system_web.md rule 2 (often word for word) — sanctioned, not a leak."""
    first, _, rest = answer.lstrip().partition("\n")
    if first.startswith("*") and first.rstrip().endswith("*"):
        return rest
    return answer


def _median(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _fmt(value, spec: str = ".1f") -> str:
    return "-" if value is None else format(value, spec)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="max cases per group")
    parser.add_argument("--repeat", type=int, default=1, help="runs per case")
    parser.add_argument("--workers", type=int, default=1, help="turns run at once")
    parser.add_argument("--out", help="write one JSON line per turn here")
    args = parser.parse_args()
    settings = get_settings()
    print(
        f"decision model={settings.clarify_decision_model or '(lite) ' + settings.intent_guard_model} "
        f"thinking={settings.clarify_decision_thinking_budget} "
        f"mode={settings.clarify_decision_mode} "
        f"timeout={settings.clarify_decision_timeout_seconds}s "
        f"answer model={settings.default_gemini_model}",
        flush=True,
    )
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

    jobs = [(run, case) for run in range(1, args.repeat + 1) for case in cases]
    lock = threading.Lock()
    out = open(args.out, "a", encoding="utf-8") if args.out else None

    def run_job(job: tuple[int, dict]) -> dict:
        run, case = job
        try:
            row = _run_turn(case, instructions)
        except Exception as exc:  # one broken turn must not end the eval
            row = {
                "question": case["inputs"]["question"],
                "group": _group(case["outputs"]),
                "reference": case["outputs"],
                "status": "error",
                "answer": repr(exc),
            }
        row["run"] = run
        expected = row["reference"]["expected_clarify"]
        ok = (row["status"] == "clarify") == expected
        shape = clarify_is_one_short_question(row, row["reference"])["score"]
        preview = " ".join(row["answer"].split())[:200]
        with lock:
            print(
                f"[{'OK ' if ok else 'BAD'}] run {run} {row['group']:<23} "
                f"{row['status']:<10} first {_fmt(row.get('first_chunk_s'))}s "
                f"decision {_fmt(row.get('decision_ms'), 'd')}ms  "
                f"overlap {row.get('overlap', 0):3d}  {row['question'][:60]}",
                flush=True,
            )
            print(f"      -> {preview}{'' if shape is None else f'  (one short question: {shape})'}")
            if row.get("overlap", 0) >= NOTABLE_RUN_CHARS:
                print("      !! shares a long run with the prompts")
            if out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
        return row

    with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as pool:
        rows = list(pool.map(run_job, jobs))
    if out:
        out.close()

    print()
    rates = clarify_rates(
        [({"status": r["status"]}, r["reference"]) for r in rows], split_held_out=True
    )
    print(
        "| group | asked | first chunk median s (answered / clarify) | "
        "decision ms median | decision errors / timeouts | turn tokens median "
        "(answered / clarify) |"
    )
    print("|---|---|---|---|---|---|")
    for group in sorted(rates):
        clarified, total = rates[group]
        in_group = [r for r in rows if r["group"] == group]
        answered = [r for r in in_group if r["status"] != "clarify"]
        asked = [r for r in in_group if r["status"] == "clarify"]
        print(
            f"| {group} | {clarified}/{total} | "
            f"{_fmt(_median([r.get('first_chunk_s') for r in answered]))} / "
            f"{_fmt(_median([r.get('first_chunk_s') for r in asked]))} | "
            f"{_fmt(_median([r.get('decision_ms') for r in in_group]), '.0f')} | "
            f"{sum(bool(r.get('decision_error')) for r in in_group)} / "
            f"{sum(bool(r.get('decision_timeout')) for r in in_group)} | "
            f"{_fmt(_median([r.get('turn_tokens') for r in answered]), '.0f')} / "
            f"{_fmt(_median([r.get('turn_tokens') for r in asked]), '.0f')} |"
        )
    lengths = clarify_lengths(
        [" ".join(r["answer"].split()) for r in rows if r["status"] == "clarify"]
    )
    print(
        f"clarifying questions: {lengths['count']}, words median "
        f"{_fmt(lengths['median'])}, max {_fmt(lengths['max'], 'd')}, "
        f"over {CLARIFY_REVIEW_WORDS} words (review, not a failure): "
        f"{len(lengths['over_review'])}"
    )
    for question in lengths["over_review"]:
        print(f"  ({len(question.split())} words) {question}")
    errors = sum(r["status"] == "error" for r in rows)
    notable = sum(r.get("overlap", 0) >= NOTABLE_RUN_CHARS for r in rows)
    print(f"turns that failed: {errors}/{len(rows)}")
    print(f"answers sharing >= {NOTABLE_RUN_CHARS} chars with the prompts: {notable}/{len(rows)}")


if __name__ == "__main__":
    main()
