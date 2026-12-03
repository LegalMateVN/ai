"""Whether the article that decides a question reaches the answer's context
(evals/retrieval_cases.py), through AskService._retrieve_node: hybrid search,
rerank when RERANK_ENABLED, amendments, whole articles. Needs the corpus and
one embedding call per question; no answer is written.

Run: poetry run python evals/run_retrieval_eval.py [--pause 7]
(--pause: seconds between questions; a Cohere trial key allows 10 calls a
minute, past which reranking silently falls back to the search's own order)
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.retrieval_cases import LAW, RETRIEVAL_CASES  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.services.ask_service import AskService  # noqa: E402


def has_article(metadata: dict, number: str, law: str = LAW) -> bool:
    """The source is this article of the law, or amends it."""
    article = f"Điều {number}"
    if article in (metadata.get("amends_articles") or []):
        return True
    title = metadata.get("document_title") or ""
    return metadata.get("article") == article and title.startswith(law)


def sources_for(service: AskService, question: str) -> tuple[list[dict], int]:
    """The sources the answer would get, and the size of their text."""
    captured: list[list] = []
    build = service._build_reference

    def capture(hits):
        captured.append(hits)
        return build(hits)

    service._build_reference = capture
    state = {
        "request_id": "eval",
        "question": question,
        "question_vi": question,
        "retrieval_query_vi": "",
        "history_text": "",
    }
    try:
        result = service._retrieve_node(state)
    finally:
        service._build_reference = build
    hits = captured[-1] if captured else []
    return [source["metadata"] for source, _ in hits], len(
        result.get("reference_text") or ""
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pause", type=float, default=0)
    args = parser.parse_args()
    service = AskService()
    settings = get_settings()
    print(f"index={settings.elasticsearch_index} rerank={settings.rerank_enabled}")
    found, sizes, missed = 0, [], []
    for position, (question, articles) in enumerate(RETRIEVAL_CASES):
        if position and args.pause:
            time.sleep(args.pause)
        sources, size = sources_for(service, question)
        sizes.append(size)
        ok = any(has_article(m, n) for m in sources for n in articles)
        found += ok
        if not ok:
            missed.append(question)
        print(f"{'OK  ' if ok else 'MISS'} {articles} {question[:70]}")
    print(f"\narticle in context: {found}/{len(RETRIEVAL_CASES)}")
    print(f"context characters: median {statistics.median(sizes):.0f}, max {max(sizes)}")
    for question in missed:
        print(f"- {question}")


if __name__ == "__main__":
    main()
