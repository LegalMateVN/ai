"""Checks the search query intent_guard writes for follow-up questions
(see evals/follow_up_queries.py) against the REAL Gemini model, through
the same IntentGuardService the app uses. Hand-written cases only, no
LangSmith needed.

Run: poetry run python evals/run_follow_up_query_eval.py [ai_studio|vertex_ai]
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.follow_up_queries import build_cases, check  # noqa: E402
from src.core.gemini_provider import GeminiProvider  # noqa: E402
from src.schemas.ask import ChatRole, ChatTurn  # noqa: E402
from src.services.chat_history import build_history_text, format_turns  # noqa: E402
from src.services.intent_guard_service import IntentGuardService  # noqa: E402


def main() -> None:
    provider = GeminiProvider(sys.argv[1]) if len(sys.argv) > 1 else None
    guard = IntentGuardService(provider)
    failed = 0
    cases = build_cases()
    for case in cases:
        turns = [ChatTurn(role=ChatRole(role), content=text) for role, text in case["turns"]]
        history_text = build_history_text(case["summary"], format_turns(turns))
        result = guard.classify(case["question"], history_text)
        problems = check(case, result.retrieval_query_vi)
        failed += bool(problems)
        mark = "OK  " if not problems else "FAIL"
        print(f"{mark} [{case['name']}] {case['question']!r}\n     -> {result.retrieval_query_vi!r}")
        for problem in problems:
            print(f"     ! {problem}")
    print(f"\n{len(cases) - failed}/{len(cases)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
