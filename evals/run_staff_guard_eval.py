"""How well the intent guard routes lawyers' and admins' questions, locally:
GUIDE (the platform's rules and how-tos, answered from the usage guide),
MY_DATA (their own records, answered from their data), LEGAL, LAWYER.

Runs evals/staff_guard_cases.py through the real IntentGuardService on
the configured Gemini provider. Prints a line per case that went wrong,
then the hit rate per persona and group. The guard is not deterministic,
so --repeat runs each case more than once and counts every run.

Run:
    poetry run python evals/run_staff_guard_eval.py
    poetry run python evals/run_staff_guard_eval.py --repeat 3 --workers 4
"""

import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.staff_guard_cases import CASES, StaffGuardCase
from src.services.intent_guard_service import IntentGuardService


def _classify(guard: IntentGuardService, case: StaffGuardCase) -> str:
    try:
        return str(guard.classify(case.question, persona=case.persona).intent)
    except Exception as exc:  # noqa: BLE001 - a failed call is a miss, not a crash
        return f"ERROR {exc}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    guard = IntentGuardService()
    runs = [case for case in CASES for _ in range(args.repeat)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        labels = list(pool.map(lambda case: _classify(guard, case), runs))

    hits: Counter[tuple[str, str]] = Counter()
    totals: Counter[tuple[str, str]] = Counter()
    for case, label in zip(runs, labels, strict=True):
        key = (str(case.persona), case.group)
        totals[key] += 1
        if label == str(case.expected):
            hits[key] += 1
        else:
            print(
                f"MISS [{case.persona}/{case.group}] got {label}, want {case.expected}: {case.question}"
            )

    print()
    for key in sorted(totals):
        print(f"{key[0]:<7} {key[1]:<20} {hits[key]}/{totals[key]}")
    print(f"{'all':<28} {sum(hits.values())}/{sum(totals.values())}")


if __name__ == "__main__":
    main()
