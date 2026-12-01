"""Tests the STRUCTURE of the eval dataset (evals/dataset.py) — doesn't
test whether the legal content is actually correct (that's for a human to
review when adding a new case), only tests structural invariants: every
"answered" case must have both expected_article + expected_answer_summary
so the other two evaluators can grade it, and a non-"answered" case must
not mistakenly set either of those two fields.
"""

from evals.dataset import build_examples
from evals.evaluators import MISSING_FACT

VALID_STATUSES = {
    "answered",
    "no_context",
    "out_of_scope",
    "unsafe",
    "prompt_injection",
    "clarify",
}


def test_dataset_is_not_empty():
    assert len(build_examples()) > 0


def test_every_example_has_a_question_and_valid_expected_status():
    for example in build_examples():
        assert example["inputs"]["question"].strip()
        assert example["outputs"]["expected_status"] in VALID_STATUSES


def test_internal_answered_examples_have_article_and_summary():
    for example in build_examples():
        outputs = example["outputs"]
        if outputs["expected_source"] != "internal":
            continue
        question = example["inputs"]["question"]
        assert outputs["expected_status"] == "answered"
        assert outputs["expected_article"], (
            f"Case 'answered' thiếu expected_article: {question!r}"
        )
        assert outputs["expected_answer_summary"], (
            f"Case 'answered' thiếu expected_answer_summary: {question!r}"
        )


def test_other_examples_have_no_article_or_summary():
    # Web answers depend on live search results, so they are graded on
    # labeling and citations, not on a fixed article or summary.
    for example in build_examples():
        outputs = example["outputs"]
        if outputs["expected_source"] == "internal":
            continue
        question = example["inputs"]["question"]
        assert outputs["expected_article"] is None, (
            f"Case này không nên có expected_article: {question!r}"
        )
        assert outputs["expected_answer_summary"] is None, (
            f"Case này không nên có expected_answer_summary: {question!r}"
        )


def test_expected_source_matches_status():
    for example in build_examples():
        outputs = example["outputs"]
        if outputs["expected_status"] == "answered":
            assert outputs["expected_source"] in {"internal", "web", "any"}
        elif outputs["expected_clarify"] == MISSING_FACT:
            # May be answered by cases, citing anything.
            assert outputs["expected_source"] == "any"
        else:
            assert outputs["expected_source"] is None


def test_covers_web_answers_and_repeated_refusals():
    examples = build_examples()
    assert any(e["outputs"]["expected_source"] == "web" for e in examples)
    repeated = {
        e["outputs"]["expected_status"] for e in examples if e["inputs"]["repeat"] > 1
    }
    assert {"unsafe", "out_of_scope"} <= repeated


def test_covers_every_status_at_least_once():
    statuses = {example["outputs"]["expected_status"] for example in build_examples()}
    assert statuses == VALID_STATUSES


def test_search_query_cases_and_checker():
    from evals.search_query_cases import build_cases, check

    cases = build_cases()
    assert cases
    for case in cases:
        assert case["question"].strip()
        # Each case checks something: the main query, or the conditions one.
        assert (
            case["must_include"]
            or case["verbatim"]
            or case["conditions_include"]
            or case["conditions_empty"]
        )

    by_name = {case["name"]: case for case in cases}
    fined = by_name["lược chủ đề: bị phạt"]
    assert check(fined, "Công ty chậm trả lương có bị xử phạt không?") == []
    assert check(fined, "Công ty có bị phạt không?")  # topic not filled in

    switch = by_name["đổi chủ đề: không ghép ngữ cảnh cũ"]
    assert check(switch, "Ly hôn cần giấy tờ gì?") == []
    assert check(switch, "Ly hôn khi công ty nợ lương cần giấy tờ gì?")

    verbatim = by_name["đã đủ nghĩa: giữ nguyên"]
    assert check(verbatim, verbatim["question"]) == []
    assert check(verbatim, verbatim["question"] + " theo luật mới")

    condensed = by_name["câu đầu dài: nợ lương"]
    assert check(condensed, "Người lao động bị công ty nợ lương thì cần làm gì") == []
    assert check(condensed, condensed["question"])  # kept the 12 triệu etc.
    assert check(condensed, "người lao động bị nợ lương " + "rất " * 30)  # too long



def test_clarify_cases_are_graded_both_ways():
    examples = build_examples()
    # Missing a fact that flips the conclusion: asked back or answered by
    # cases (MISSING_FACT, ai#37).
    missing = [e for e in examples if e["outputs"]["expected_clarify"] == MISSING_FACT]
    clear = [
        e
        for e in examples
        if e["outputs"]["expected_clarify"] is False and not e["outputs"]["after_clarify"]
    ]
    replies = [e for e in examples if e["outputs"]["after_clarify"]]
    assert missing and clear and replies
    for example in missing:
        assert example["outputs"]["expected_status"] in ("clarify", "answered")
    # A reply to a clarification must be answered, never clarified again.
    for example in replies:
        assert example["outputs"]["expected_clarify"] is False
        assert example["inputs"]["history"][-1]["status"] == "clarify"


def test_held_out_clarify_set_covers_both_sides():
    # Kept apart from the cases the decision prompt was tuned on, so its
    # results show whether the prompt generalises (ai-upgrade-plan.md F4).
    held_out = [e["outputs"] for e in build_examples() if e["outputs"]["held_out"]]
    missing = [o for o in held_out if o["expected_clarify"] == MISSING_FACT]
    clear = [o for o in held_out if o["expected_clarify"] is False and not o["after_clarify"]]
    assert len(missing) >= 10 and len(clear) >= 10
    assert any(o["after_clarify"] for o in held_out)


def test_search_query_cases_check_the_conditions_query():
    from evals.search_query_cases import build_cases, check

    cases = {c["name"]: c for c in build_cases()}
    age = cases["điều kiện chung: tuổi chịu TNHS (người thân)"]
    general = cases["điều kiện chung: câu hỏi chung thì để trống"]
    query = age["question"]
    assert check(age, query, "tuổi chịu trách nhiệm hình sự") == []
    assert check(age, query, "")  # missing
    assert check(age, query, "trộm cắp tài sản")  # not the condition
    assert check(general, general["question"], "") == []
    assert check(general, general["question"], "tuổi chịu trách nhiệm hình sự")
    # Older callers that don't pass it check the query only.
    assert check(general, general["question"]) == check(general, general["question"], None)


def test_missing_fact_cases_are_not_graded_on_their_sources():
    from evals.evaluators import citations_are_grounded

    for example in build_examples():
        reference = example["outputs"]
        if reference["expected_clarify"] != MISSING_FACT:
            continue
        assert reference["expected_source"] == "any"
        cited = {"citations": [{"index": 1, "article": "Điều 173"}]}
        assert citations_are_grounded(cited, reference)["score"] is None
