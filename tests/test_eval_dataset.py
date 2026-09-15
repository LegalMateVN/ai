"""Tests the STRUCTURE of the eval dataset (evals/dataset.py) — doesn't
test whether the legal content is actually correct (that's for a human to
review when adding a new case), only tests structural invariants: every
"answered" case must have both expected_article + expected_answer_summary
so the other two evaluators can grade it, and a non-"answered" case must
not mistakenly set either of those two fields.
"""

from evals.dataset import build_examples

VALID_STATUSES = {
    "answered",
    "no_context",
    "out_of_scope",
    "unsafe",
    "prompt_injection",
}


def test_dataset_is_not_empty():
    assert len(build_examples()) > 0


def test_every_example_has_a_question_and_valid_expected_status():
    for example in build_examples():
        assert example["inputs"]["question"].strip()
        assert example["outputs"]["expected_status"] in VALID_STATUSES


def test_answered_examples_have_article_and_summary():
    for example in build_examples():
        outputs = example["outputs"]
        if outputs["expected_status"] != "answered":
            continue
        question = example["inputs"]["question"]
        assert outputs["expected_article"], (
            f"Case 'answered' thiếu expected_article: {question!r}"
        )
        assert outputs["expected_answer_summary"], (
            f"Case 'answered' thiếu expected_answer_summary: {question!r}"
        )


def test_non_answered_examples_have_no_article_or_summary():
    for example in build_examples():
        outputs = example["outputs"]
        if outputs["expected_status"] == "answered":
            continue
        question = example["inputs"]["question"]
        assert outputs["expected_article"] is None, (
            f"Case không phải 'answered' không nên có expected_article: {question!r}"
        )
        assert outputs["expected_answer_summary"] is None, (
            f"Case không phải 'answered' không nên có expected_answer_summary: "
            f"{question!r}"
        )


def test_covers_every_status_at_least_once():
    statuses = {example["outputs"]["expected_status"] for example in build_examples()}
    assert statuses == VALID_STATUSES
