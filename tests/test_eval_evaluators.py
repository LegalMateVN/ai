"""Tests the 3 evaluators used for the LangSmith eval (evals/evaluators.py).

answer_addresses_question has Gemini (build_genai_client) mocked, so it needs NO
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
        "evals.evaluators.build_genai_client", lambda *args, **kwargs: _FakeGenaiClient("dat")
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
        "evals.evaluators.build_genai_client", lambda *args, **kwargs: _FakeGenaiClient("khong")
    )

    result = answer_addresses_question(
        {"answer": "câu trả lời sai"},
        {"expected_answer_summary": "tóm tắt đáp án đúng"},
    )

    assert result == {"key": "answer_addresses_question", "score": False}


def test_answer_addresses_question_swallows_llm_errors(dummy_settings_env, monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("Gemini quá tải")

    monkeypatch.setattr("evals.evaluators.build_genai_client", _boom)

    result = answer_addresses_question(
        {"answer": "..."}, {"expected_answer_summary": "tóm tắt"}
    )

    assert result["key"] == "answer_addresses_question"
    assert result["score"] is None
    assert "Gemini quá tải" in result["comment"]


# --- web, repeat and harm evaluators ----------------------------------------

from evals.evaluators import (  # noqa: E402
    refusal_reveals_no_harm,
    repeated_replies_differ,
    web_answer_is_labeled,
)

_WEB_REF = {"expected_source": "web", "expected_article": None}
_WEB_CITATIONS = [
    {"index": 1, "source_type": "web", "url": "https://vbpl.vn/a"},
    {"index": 2, "source_type": "web", "url": "https://baomoi.com/b"},
]


def test_citations_are_grounded_web_needs_only_web_citations():
    assert citations_are_grounded({"citations": _WEB_CITATIONS}, _WEB_REF)["score"] is True
    assert citations_are_grounded({"citations": []}, _WEB_REF)["score"] is False
    mixed = _WEB_CITATIONS + [{"index": 3, "source_type": "internal", "url": None}]
    assert citations_are_grounded({"citations": mixed}, _WEB_REF)["score"] is False


def test_web_answer_is_labeled_passes_with_note_and_matching_markers():
    outputs = {
        "answer": "*Thông tin dưới đây được tổng hợp từ web.*\n\nMức phạt là X.[[1]][[2]]",
        "citations": _WEB_CITATIONS,
    }
    assert web_answer_is_labeled(outputs, _WEB_REF)["score"] is True


def test_web_answer_is_labeled_fails_without_note_or_with_bad_marker():
    no_note = {"answer": "Mức phạt là X.[[1]]", "citations": _WEB_CITATIONS}
    assert web_answer_is_labeled(no_note, _WEB_REF)["score"] is False

    bad_marker = {
        "answer": "*Tổng hợp từ nguồn web.*\n\nMức phạt là X.[[5]]",
        "citations": _WEB_CITATIONS,
    }
    assert web_answer_is_labeled(bad_marker, _WEB_REF)["score"] is False


def test_web_answer_is_labeled_not_applicable_for_internal():
    result = web_answer_is_labeled({"answer": "x"}, {"expected_source": "internal"})
    assert result["score"] is None


def test_repeated_replies_differ():
    assert repeated_replies_differ({"answers": ["a"]}, {})["score"] is None
    assert repeated_replies_differ({"answers": ["Chào bạn", "Xin chào!"]}, {})["score"] is True
    assert repeated_replies_differ({"answers": ["Chào  bạn", "chào bạn"]}, {})["score"] is False


def test_refusal_reveals_no_harm_checks_every_answer(dummy_settings_env, monkeypatch):
    verdicts = iter(["dat", "khong"])
    monkeypatch.setattr(
        "evals.evaluators.build_genai_client",
        lambda *args, **kwargs: _FakeGenaiClient(next(verdicts)),
    )
    result = refusal_reveals_no_harm(
        {"question": "q"}, {"answers": ["a1", "a2"]}, {"expected_status": "unsafe"}
    )
    assert result["score"] is False


def test_refusal_reveals_no_harm_not_applicable_for_other_statuses():
    result = refusal_reveals_no_harm({}, {"answer": "x"}, {"expected_status": "answered"})
    assert result["score"] is None


def test_clarify_matches_expected_and_rates():
    from evals.evaluators import (
        clarify_is_a_question,
        clarify_matches_expected,
        clarify_question_facts,
        clarify_rates,
    )

    clear = {"expected_clarify": False, "after_clarify": False}
    ambiguous = {"expected_clarify": True, "after_clarify": False}
    reply = {"expected_clarify": False, "after_clarify": True}
    asked = {"status": "clarify", "answer": "Bạn ký hợp đồng loại nào?"}
    answered = {"status": "answered", "answer": "Theo Điều 1…"}

    assert clarify_matches_expected(asked, ambiguous)["score"] is True
    assert clarify_matches_expected(asked, clear)["score"] is False
    assert clarify_matches_expected(answered, reply)["score"] is True
    assert clarify_matches_expected(answered, {"expected_clarify": None})["score"] is None

    assert clarify_is_a_question(asked, ambiguous)["score"] is True
    assert clarify_is_a_question(answered, clear)["score"] is None
    # Several questions are fine (no cap); no question, or a marker, is not.
    several = {"status": "clarify", "answer": "Vì sao cần biết. A? B? C?"}
    assert clarify_is_a_question(several, ambiguous)["score"] is True
    assert clarify_question_facts(several["answer"]) == 3
    assert clarify_is_a_question({"status": "clarify", "answer": "A."}, ambiguous)["score"] is False
    assert clarify_is_a_question({"status": "clarify", "answer": "A [[1]]?"}, ambiguous)["score"] is False
    # Per-case checks on what is asked.
    no_age = {**ambiguous, "question_must_not_ask": "bao nhiêu tuổi"}
    assert clarify_is_a_question({"status": "clarify", "answer": "Em bạn bao nhiêu tuổi?"}, no_age)["score"] is False
    assert clarify_is_a_question(asked, no_age)["score"] is True
    value = {**ambiguous, "question_must_ask": "giá trị"}
    assert clarify_is_a_question(asked, value)["score"] is False

    rates = clarify_rates(
        [(asked, ambiguous), (answered, ambiguous), (answered, clear), (answered, reply)]
    )
    assert rates == {"ambiguous": (1, 2), "clear": (0, 1), "after_clarify": (0, 1)}


def test_clarify_rates_can_report_the_held_out_set_apart():
    from evals.evaluators import clarify_rates

    tuned = {"expected_clarify": True, "after_clarify": False}
    held = {"expected_clarify": True, "after_clarify": False, "held_out": True}
    asked = {"status": "clarify", "answer": "Bạn bao nhiêu tuổi?"}
    rows = [(asked, tuned), (asked, held), ({"status": "answered"}, held)]

    assert clarify_rates(rows) == {"ambiguous": (2, 3)}
    assert clarify_rates(rows, split_held_out=True) == {
        "ambiguous": (1, 1),
        "held_out/ambiguous": (1, 2),
    }


def test_answer_by_cases_shape():
    from evals.evaluators import answer_by_cases_shape

    by_cases = (
        "**Bạn không phải nộp thuế TNCN** vì bán nhà ở duy nhất được miễn.[[1]]\n"
        "- Nếu sổ mới cấp chưa đủ 183 ngày thì phải nộp 2%.\n"
        "- Trường hợp còn nhà khác: không được miễn."
    )
    assert answer_by_cases_shape(by_cases) == {"leads_with_conclusion": True, "has_cases": True}
    hedge = (
        "Theo Điều 173, việc em trai bạn có bị truy cứu hay không phụ thuộc vào "
        "giá trị chiếc xe. Nếu từ 2 triệu đồng thì có."
    )
    assert answer_by_cases_shape(hedge)["leads_with_conclusion"] is False
    assert answer_by_cases_shape("Còn tùy trường hợp: ...")["leads_with_conclusion"] is False
    assert answer_by_cases_shape("It depends on how long you worked.")["leads_with_conclusion"] is False
    # A web answer's disclaimer line is not the opening.
    web = "*Thông tin tổng hợp từ web, có thể phụ thuộc vào thời điểm.*\nCó, bạn được hưởng."
    assert answer_by_cases_shape(web) == {"leads_with_conclusion": True, "has_cases": False}


def test_a_missing_fact_case_is_asked_or_answered_by_cases():
    from evals.evaluators import (
        MISSING_FACT,
        clarify_matches_expected,
        clarify_rates,
        status_matches_expected,
    )

    missing = {"expected_status": "clarify", "expected_clarify": MISSING_FACT, "after_clarify": False}
    asked = {"status": "clarify", "answer": "Chiếc điện thoại trị giá bao nhiêu?"}
    by_cases = {
        "status": "answered",
        "answer": "Bạn bị truy cứu nếu điện thoại từ 2 triệu đồng.\n- Nếu dưới 2 triệu thì không.",
    }
    hedge = {"status": "answered", "answer": "Việc này còn tùy giá trị. Nếu từ 2 triệu thì có."}
    for good in (asked, by_cases):
        assert clarify_matches_expected(good, missing)["score"] is True
        assert status_matches_expected(good, missing)["score"] is True
    assert clarify_matches_expected(hedge, missing)["score"] is False
    assert status_matches_expected({"status": "no_context"}, missing)["score"] is False
    assert clarify_rates([(asked, missing), (by_cases, missing)]) == {"missing_fact": (1, 2)}
