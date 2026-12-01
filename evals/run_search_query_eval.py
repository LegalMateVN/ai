"""Checks the search query intent_guard writes (see
evals/search_query_cases.py) against the REAL Gemini model, through the
same IntentGuardService the app uses. Hand-written cases only, no LangSmith
needed. Pass a number of rounds to repeat every case (the model is not
fully deterministic); a case counts as failed if any round fails.

Run: poetry run python evals/run_search_query_eval.py [ai_studio|vertex_ai] [rounds]
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.search_query_cases import build_cases, check  # noqa: E402
from src.core.gemini_provider import GeminiProvider  # noqa: E402
from src.schemas.ask import ChatRole, ChatTurn  # noqa: E402
from src.services.chat_history import build_history_text, format_turns  # noqa: E402
from src.services.intent_guard_service import IntentGuardService  # noqa: E402
from src.services.conditions_query_service import ConditionsQueryService  # noqa: E402
from src.services.search_query import pick_search_query  # noqa: E402


def main() -> None:
    provider = GeminiProvider(sys.argv[1]) if len(sys.argv) > 1 else None
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    guard = IntentGuardService(provider)
    conditions = ConditionsQueryService(provider)
    cases = build_cases()
    failed_names: set[str] = set()
    for round_number in range(1, rounds + 1):
        print(f"=== round {round_number}/{rounds}")
        for case in cases:
            turns = [
                ChatTurn(role=ChatRole(role), content=text)
                for role, text in case["turns"]
            ]
            history_text = build_history_text(case["summary"], format_turns(turns))
            result = guard.classify(case["question"], history_text)
            # What the app actually searches with (AskService._resolve_retrieval_query).
            query = pick_search_query(
                result.question_vi, result.retrieval_query_vi, bool(history_text.strip())
            )
            conditions_query = None
            if case["conditions_include"] or case["conditions_empty"]:
                conditions_query, _ = conditions.write(case["question"], history_text)
            problems = check(case, query, conditions_query)
            if problems:
                failed_names.add(case["name"])
            mark = "OK  " if not problems else "FAIL"
            print(f"{mark} [{case['name']}] {case['question']!r}")
            print(f"     -> {query!r}")
            if conditions_query:
                print(f"     conditions -> {conditions_query!r}")
            for problem in problems:
                print(f"     ! {problem}")
    passed = len(cases) - len(failed_names)
    print(f"\n{passed}/{len(cases)} cases passed in every round ({rounds} rounds)")
    for name in sorted(failed_names):
        print(f"  failed: {name}")
    sys.exit(1 if failed_names else 0)


if __name__ == "__main__":
    main()
