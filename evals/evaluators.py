"""3 evaluators for AskService's LangSmith eval — see evals/run_eval.py and
evals/dataset.py.

status_matches_expected and citations_are_grounded are plain code, no LLM
call. answer_addresses_question uses Gemini itself (the google.genai
client already in the codebase, NOT through LangChain — consistent with
generation_service.py) to grade the answer's content against a summary of
the correct answer.
"""

from pathlib import Path

from google import genai
from google.genai import types

from src.core.config import get_settings

_JUDGE_PROMPT = (
    (Path(__file__).parent / "prompts" / "judge.md").read_text(encoding="utf-8").strip()
)


def status_matches_expected(outputs: dict, reference_outputs: dict) -> dict:
    """Correct routing: does the returned status match the expected one
    (answered/no_context/out_of_scope/unsafe/prompt_injection) — a direct
    comparison, no LLM grading needed.
    """
    is_correct = outputs.get("status") == reference_outputs.get("expected_status")
    return {"key": "status_matches_expected", "score": is_correct}


def citations_are_grounded(outputs: dict, reference_outputs: dict) -> dict:
    """Citations are grounded: if a specific article is expected, the
    answer must cite exactly that article; if no citation at all is
    expected (fallback/unsafe/out-of-scope/insufficient data), the answer
    must not make up any citation.
    """
    citations = outputs.get("citations") or []
    expected_article = reference_outputs.get("expected_article")

    if expected_article is None:
        is_correct = len(citations) == 0
    else:
        is_correct = any(c.get("article") == expected_article for c in citations)

    return {"key": "citations_are_grounded", "score": is_correct}


def answer_addresses_question(outputs: dict, reference_outputs: dict) -> dict:
    """LLM-as-judge: only applies to cases with an expected_answer_summary
    (a valid question expected to be answered with specific content) —
    score=None (not applicable) for fallback/unsafe/out-of-scope cases, to
    avoid skewing this criterion's average score.
    """
    expected_summary = reference_outputs.get("expected_answer_summary")
    if not expected_summary:
        return {"key": "answer_addresses_question", "score": None}

    settings = get_settings()
    prompt = _JUDGE_PROMPT.format(
        expected_summary=expected_summary,
        actual_answer=outputs.get("answer", ""),
    )

    try:
        client = genai.Client(api_key=settings.gemini_api_key)
        response = client.models.generate_content(
            model=settings.default_gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0),
        )
        verdict = response.text.strip().lower()
        return {"key": "answer_addresses_question", "score": verdict.startswith("dat")}
    except Exception as exc:
        # An error while GRADING (not an error in the system under test)
        # must not be allowed to break the whole eval run — return None
        # with a reason for manual review.
        return {
            "key": "answer_addresses_question",
            "score": None,
            "comment": f"Lỗi khi chấm bằng LLM: {exc}",
        }
