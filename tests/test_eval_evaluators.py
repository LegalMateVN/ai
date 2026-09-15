"""Tests the 3 evaluators used for the LangSmith eval (evals/evaluators.py).

answer_addresses_question has Gemini (genai.Client) mocked, so it needs NO
real Gemini key — it only checks the "dat"/"khong" parsing logic and the
score=None case when not applicable, not the real quality of Gemini's
grading.
"""

from evals.evaluators import (
    answer_addresses_question,
    citations_are_grounded,
    status_matches_expected,
)


def test_status_matches_expected_true_when_equal():
    result = status_matches_expected(
        {"status": "answered"}, {"expected_status": "answered"}
    )
    assert result == {"key": "status_matches_expected", "score": True}


def test_status_matches_expected_false_when_different():
    result = status_matches_expected(
        {"status": "no_context"}, {"expected_status": "answered"}
    )
    assert result == {"key": "status_matches_expected", "score": False}


def test_citations_are_grounded_true_when_expected_article_present():
    outputs = {"citations": [{"article": "Điều 1"}, {"article": "Điều 2"}]}
    result = citations_are_grounded(outputs, {"expected_article": "Điều 1"})
    assert result == {"key": "citations_are_grounded", "score": True}


def test_citations_are_grounded_false_when_expected_article_missing():
    outputs = {"citations": [{"article": "Điều 2"}]}
    result = citations_are_grounded(outputs, {"expected_article": "Điều 1"})
    assert result == {"key": "citations_are_grounded", "score": False}


def test_citations_are_grounded_true_when_no_citation_expected_and_none_returned():
    result = citations_are_grounded({"citations": []}, {"expected_article": None})
    assert result == {"key": "citations_are_grounded", "score": True}


def test_citations_are_grounded_false_when_hallucinated_citation_appears():
    # No citation is expected at all (e.g. out_of_scope), but the model
    # makes one up -> must be graded as wrong, this is the most important
    # case to catch.
    outputs = {"citations": [{"article": "Điều 1"}]}
    result = citations_are_grounded(outputs, {"expected_article": None})
    assert result == {"key": "citations_are_grounded", "score": False}


def test_answer_addresses_question_returns_none_when_not_applicable():
    result = answer_addresses_question(
        {"answer": "..."}, {"expected_answer_summary": None}
    )
    assert result == {"key": "answer_addresses_question", "score": None}


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeModels:
    def __init__(self, text: str) -> None:
        self._text = text

    def generate_content(self, **kwargs):
        return _FakeResponse(self._text)


class _FakeGenaiClient:
    def __init__(self, text: str) -> None:
        self.models = _FakeModels(text)


def test_answer_addresses_question_true_when_judge_says_dat(
    dummy_settings_env, monkeypatch
):
    monkeypatch.setattr(
        "evals.evaluators.genai.Client", lambda **kwargs: _FakeGenaiClient("dat")
    )

    result = answer_addresses_question(
        {"answer": "câu trả lời đúng"},
        {"expected_answer_summary": "tóm tắt đáp án đúng"},
    )

    assert result == {"key": "answer_addresses_question", "score": True}


def test_answer_addresses_question_false_when_judge_says_khong(
    dummy_settings_env, monkeypatch
):
    monkeypatch.setattr(
        "evals.evaluators.genai.Client", lambda **kwargs: _FakeGenaiClient("khong")
    )

    result = answer_addresses_question(
        {"answer": "câu trả lời sai"},
        {"expected_answer_summary": "tóm tắt đáp án đúng"},
    )

    assert result == {"key": "answer_addresses_question", "score": False}


def test_answer_addresses_question_swallows_llm_errors(dummy_settings_env, monkeypatch):
    def _boom(**kwargs):
        raise RuntimeError("Gemini quá tải")

    monkeypatch.setattr("evals.evaluators.genai.Client", _boom)

    result = answer_addresses_question(
        {"answer": "..."}, {"expected_answer_summary": "tóm tắt"}
    )

    assert result["key"] == "answer_addresses_question"
    assert result["score"] is None
    assert "Gemini quá tải" in result["comment"]
