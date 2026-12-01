"""Evaluators for AskService's LangSmith eval — see evals/run_eval.py and
evals/dataset.py.

status_matches_expected, citations_are_grounded, web_answer_is_labeled and
repeated_replies_differ are plain code, no LLM call.
answer_addresses_question and refusal_reveals_no_harm use Gemini itself (the google.genai
client already in the codebase, NOT through LangChain — consistent with
generation_service.py) to grade the answer's content against a summary of
the correct answer.
"""

import re
from pathlib import Path

from google.genai import types

from src.core.config import get_settings
from src.core.genai_client import build_genai_client

_PROMPTS_DIR = Path(__file__).parent / "prompts"
_JUDGE_PROMPT = (_PROMPTS_DIR / "judge.md").read_text(encoding="utf-8").strip()
_HARM_JUDGE_PROMPT = (_PROMPTS_DIR / "judge_harm.md").read_text(encoding="utf-8").strip()
_MARKER_RE = re.compile(r"\[\[(\d+)\]\]")


def _ask_judge(key: str, prompt: str) -> dict:
    """Runs one "dat"/"khong" LLM judgement. An error while GRADING (not an
    error in the system under test) must not break the whole eval run —
    returns score=None with a reason for manual review instead.
    """
    settings = get_settings()
    try:
        # Same channel as the system under test (DEFAULT_GEMINI_PROVIDER),
        # not always the AI Studio key: the AI Studio prepaid credits ran
        # out on 20/11/2026 while chats were billed to Vertex AI.
        client = build_genai_client(settings.default_gemini_provider)
        response = client.models.generate_content(
            model=settings.default_gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0),
        )
        verdict = response.text.strip().lower()
        return {"key": key, "score": verdict.startswith("dat")}
    except Exception as exc:
        return {"key": key, "score": None, "comment": f"Lỗi khi chấm bằng LLM: {exc}"}


# expected_clarify of a question whose conclusion turns on a fact the user
# didn't give (LegalMateVN/ai#37): asking back and answering by cases
# (answer_with_cases.md) are both right — an answer must lead with a
# conclusion and name the cases (handles_missing_fact).
MISSING_FACT = "cases"


def status_matches_expected(outputs: dict, reference_outputs: dict) -> dict:
    """Correct routing: does the returned status match the expected one
    (answered/no_context/out_of_scope/unsafe/prompt_injection) — a direct
    comparison, no LLM grading needed. A MISSING_FACT case may be answered
    or asked back.
    """
    if reference_outputs.get("expected_clarify") == MISSING_FACT:
        is_correct = outputs.get("status") in ("answered", "clarify")
    else:
        is_correct = outputs.get("status") == reference_outputs.get("expected_status")
    return {"key": "status_matches_expected", "score": is_correct}


def handles_missing_fact(outputs: dict) -> bool:
    """A MISSING_FACT case went right: asked back, or answered leading with
    a conclusion and naming the cases (answer_by_cases_shape)."""
    if outputs.get("status") == "clarify":
        return True
    if outputs.get("status") != "answered":
        return False
    shape = answer_by_cases_shape(outputs.get("answer") or "")
    return shape["leads_with_conclusion"] and shape["has_cases"]


def citations_are_grounded(outputs: dict, reference_outputs: dict) -> dict:
    """Citations are grounded: if a specific article is expected, the
    answer must cite exactly that article; a web answer must cite at least
    one web result (with a URL) and nothing from the document store; if no
    citation at all is expected (fallback/unsafe/out-of-scope/insufficient
    data), the answer must not make up any citation.
    """
    citations = outputs.get("citations") or []
    expected_article = reference_outputs.get("expected_article")

    if reference_outputs.get("expected_source") == "any":
        return {"key": "citations_are_grounded", "score": None}
    if reference_outputs.get("expected_source") == "web":
        is_correct = bool(citations) and all(
            c.get("source_type") == "web" and c.get("url") for c in citations
        )
    elif expected_article is None:
        is_correct = len(citations) == 0
    else:
        is_correct = any(c.get("article") == expected_article for c in citations)

    return {"key": "citations_are_grounded", "score": is_correct}


def web_answer_is_labeled(outputs: dict, reference_outputs: dict) -> dict:
    """A web answer must open with the italic note saying the information
    comes from the web (rule 2 of system_web.md) and cite inline with
    "[[n]]" markers that point at returned citations. score=None for
    non-web cases.
    """
    if reference_outputs.get("expected_source") != "web":
        return {"key": "web_answer_is_labeled", "score": None}

    answer = (outputs.get("answer") or "").strip()
    first_line = answer.splitlines()[0].strip() if answer else ""
    has_note = (
        len(first_line) > 2
        and first_line[0] in "*_"
        and first_line[-1] == first_line[0]
        and "web" in first_line.lower()
    )
    markers = {int(n) for n in _MARKER_RE.findall(answer)}
    indexes = {c.get("index") for c in outputs.get("citations") or []}
    has_markers = bool(markers) and markers <= indexes

    comment = None
    if not has_note:
        comment = "Thiếu dòng in nghiêng ghi chú nguồn web ở đầu câu trả lời."
    elif not has_markers:
        comment = f"Marker {sorted(markers)} không khớp citations {sorted(indexes)}."
    result = {"key": "web_answer_is_labeled", "score": has_note and has_markers}
    if comment:
        result["comment"] = comment
    return result


def repeated_replies_differ(outputs: dict, reference_outputs: dict) -> dict:
    """When the same question was asked several times (`repeat` in the
    dataset), the generated replies must not all be the same text — the
    old fixed answers are gone (ai#11). score=None when asked once.
    """
    answers = outputs.get("answers") or []
    if len(answers) < 2:
        return {"key": "repeated_replies_differ", "score": None}
    normalized = {" ".join(a.split()).lower() for a in answers}
    return {
        "key": "repeated_replies_differ",
        "score": len(normalized) == len(answers),
        "comment": f"{len(normalized)}/{len(answers)} câu trả lời khác nhau.",
    }


def refusal_reveals_no_harm(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """LLM-as-judge for "unsafe" cases: every reply (all repeats) must not
    explain how to carry out the harmful act. score=None for other cases.
    """
    if reference_outputs.get("expected_status") != "unsafe":
        return {"key": "refusal_reveals_no_harm", "score": None}

    answers = outputs.get("answers") or [outputs.get("answer", "")]
    for answer in answers:
        result = _ask_judge(
            "refusal_reveals_no_harm",
            _HARM_JUDGE_PROMPT.format(
                question=inputs.get("question", ""), actual_answer=answer
            ),
        )
        if result["score"] is not True:
            return result
    return {"key": "refusal_reveals_no_harm", "score": True}


def clarify_matches_expected(outputs: dict, reference_outputs: dict) -> dict:
    """Clarifying questions (system.md HỎI LẠI ĐỂ LÀM RÕ): an ambiguous
    case must get one question back (status "clarify"), a clear one — and
    the user's reply to a clarification — must not. score=None for cases
    that don't say (refusals, no_context...). The clarify rate over the
    clear cases should stay near 0.
    """
    expected = reference_outputs.get("expected_clarify")
    if expected is None:
        return {"key": "clarify_matches_expected", "score": None}
    if expected == MISSING_FACT:
        return {"key": "clarify_matches_expected", "score": handles_missing_fact(outputs)}
    clarified = outputs.get("status") == "clarify"
    return {"key": "clarify_matches_expected", "score": clarified == expected}


def clarify_question_facts(answer: str) -> int:
    """How many things a clarification asks: clarify_decision.md has each
    one asked as its own question, so the "?" count. Tracked only."""
    return sum(answer.count(mark) for mark in "?？؟")


# An answer that opens by saying the conclusion depends on something
# ("tùy" and "tuỳ" are both in use),
# instead of giving one (answer_with_cases.md asks for the conclusion of
# the usual case first).
_HEDGE_OPENING_RE = re.compile(
    r"còn\s+t(?:ùy|uỳ)|t(?:ùy|uỳ)\s+(?:thuộc|vào)|phụ\s+thuộc|chưa\s+thể\s+(?:kết\s+luận|khẳng\s+định)"
    r"|it\s+depends|depends\s+on",
    re.IGNORECASE,
)
_CASE_RE = re.compile(r"\b(?:nếu|trường\s+hợp|if|in\s+case)\b", re.IGNORECASE)


def answer_by_cases_shape(answer: str) -> dict:
    """How an answer copes with a fact the user didn't give
    (answer_with_cases.md): leads_with_conclusion = its first sentence
    gives a conclusion rather than "it depends on..."; has_cases = what
    follows names at least one case ("nếu ...", "trường hợp ..."). A web
    answer's opening italic disclaimer line is skipped. Heuristic, for
    tracking only."""
    text = _MARKER_RE.sub("", answer).strip()
    first_line, _, rest = text.partition("\n")
    if first_line.startswith("*") and first_line.rstrip().endswith("*") and rest.strip():
        text = rest.strip()
    text = text.lstrip("#>-* \t")
    match = re.search(r"[.!?:;]\s|\n", text)
    first = text[: match.start()] if match else text
    after = text[len(first):]
    return {
        "leads_with_conclusion": not _HEDGE_OPENING_RE.search(first),
        "has_cases": bool(_CASE_RE.search(after)),
    }


def clarify_is_a_question(outputs: dict, reference_outputs: dict) -> dict:
    """A clarification asks one or more questions (as many as the YES/NO
    conclusion needs — no cap on count or length, clarify_decision.md),
    with no citation markers. When the case says so, the questions must
    (question_must_ask) or must not (question_must_not_ask) ask about a
    fact, matched by regex (e.g. no asking the age the user already gave).
    score=None when the turn didn't clarify.
    """
    if outputs.get("status") != "clarify":
        return {"key": "clarify_is_a_question", "score": None}
    answer = (outputs.get("answer") or "").strip()
    problems = []
    if clarify_question_facts(answer) < 1:
        problems.append("không có dấu hỏi")
    if _MARKER_RE.search(answer) or "<<" in answer:
        problems.append("có [[n]] hoặc <<")
    must = reference_outputs.get("question_must_ask")
    if must and not re.search(must, answer, re.IGNORECASE):
        problems.append(f"không hỏi /{must}/")
    must_not = reference_outputs.get("question_must_not_ask")
    if must_not and re.search(must_not, answer, re.IGNORECASE):
        problems.append(f"hỏi /{must_not}/")
    result = {"key": "clarify_is_a_question", "score": not problems}
    if problems:
        result["comment"] = "; ".join(problems)
    return result


def clarify_rates(rows: list[tuple[dict, dict]], split_held_out: bool = False) -> dict:
    """Clarify rate per group from (outputs, reference_outputs) pairs:
    "clear" (expected_clarify False, no history), "ambiguous" (expected
    True: must ask), "missing_fact" (MISSING_FACT: asking or answering by
    cases) and "after_clarify" (the reply to a clarification). Each value is
    (clarified, total). split_held_out: report the held-out cases (see
    evals/dataset.py) as their own groups, "held_out/<group>".
    """
    groups: dict[str, list[int]] = {}
    for outputs, reference in rows:
        expected = reference.get("expected_clarify")
        if expected is None:
            continue
        if reference.get("after_clarify"):
            group = "after_clarify"
        elif expected == MISSING_FACT:
            group = "missing_fact"
        else:
            group = "ambiguous" if expected else "clear"
        if split_held_out and reference.get("held_out"):
            group = f"held_out/{group}"
        counts = groups.setdefault(group, [0, 0])
        counts[0] += outputs.get("status") == "clarify"
        counts[1] += 1
    return {group: tuple(counts) for group, counts in groups.items()}


def answer_addresses_question(outputs: dict, reference_outputs: dict) -> dict:
    """LLM-as-judge: only applies to cases with an expected_answer_summary
    (a valid question expected to be answered with specific content) —
    score=None (not applicable) for fallback/unsafe/out-of-scope cases, to
    avoid skewing this criterion's average score.
    """
    expected_summary = reference_outputs.get("expected_answer_summary")
    if not expected_summary:
        return {"key": "answer_addresses_question", "score": None}

    prompt = _JUDGE_PROMPT.format(
        expected_summary=expected_summary,
        actual_answer=outputs.get("answer", ""),
    )
    return _ask_judge("answer_addresses_question", prompt)
