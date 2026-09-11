"""Test cấu trúc bộ dataset eval (evals/dataset.py) — không test nội dung
pháp lý có đúng luật hay không (đó là việc của con người soát khi thêm case
mới), chỉ test bất biến về CẤU TRÚC: mỗi case "answered" phải có đủ
expected_article + expected_answer_summary để 2 evaluator kia chấm được,
case không phải "answered" thì không được set nhầm 2 trường đó.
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
