"""evals/run_eval.py --local: the same evaluators LangSmith runs, called
the same way (by parameter name), without LangSmith."""

from evals.run_eval import EVALUATORS, run_evaluators, summarize


def test_every_evaluator_runs_on_a_case_and_none_means_not_graded():
    inputs = {"question": "Điều 2 quy định gì?", "repeat": 1, "history": []}
    reference = {
        "expected_status": "answered",
        "expected_article": "Điều 2",
        "expected_source": "internal",
        "expected_clarify": False,
        "after_clarify": False,
    }
    outputs = {
        "answer": "Điều 2 quy định cơ sở của trách nhiệm hình sự.[[1]]",
        "answers": ["Điều 2 quy định cơ sở của trách nhiệm hình sự.[[1]]"],
        "citations": [{"index": 1, "article": "Điều 2"}],
        "status": "answered",
    }

    scores = run_evaluators(inputs, outputs, reference)

    assert {e.__name__ for e in EVALUATORS} <= set(scores)
    assert scores["status_matches_expected"] is True
    assert scores["citations_are_grounded"] is True
    assert scores["clarify_matches_expected"] is True
    # No expected summary, one reply, not a web or refusal case.
    assert scores["answer_addresses_question"] is None
    assert scores["repeated_replies_differ"] is None
    assert scores["web_answer_is_labeled"] is None

    wrong = run_evaluators(inputs, {**outputs, "citations": []}, reference)
    summary = summarize([{"scores": scores}, {"scores": wrong}])
    assert summary["citations_are_grounded"] == (1, 2)
    assert summary["answer_addresses_question"] == (0, 0)


def test_the_langsmith_package_is_only_needed_without_local(monkeypatch):
    import builtins
    import importlib
    import sys

    real_import = builtins.__import__

    def no_langsmith(name, *args, **kwargs):
        if name == "langsmith" or name.startswith("langsmith."):
            raise ImportError("langsmith not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_langsmith)
    monkeypatch.delitem(sys.modules, "evals.run_eval", raising=False)
    module = importlib.import_module("evals.run_eval")
    assert callable(module.run_evaluators)
