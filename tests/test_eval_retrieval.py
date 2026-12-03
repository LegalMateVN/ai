from evals.retrieval_cases import RETRIEVAL_CASES
from evals.run_retrieval_eval import has_article


def test_cases_name_articles():
    assert len(RETRIEVAL_CASES) >= 24
    assert all(articles and q.strip().endswith("?") for q, articles in RETRIEVAL_CASES)


def test_the_original_or_an_amendment_of_it_counts():
    original = {"article": "Điều 134", "document_title": "Bộ luật Hình sự 2015"}
    amending = {
        "article": "Điều 1",
        "document_title": "Luật sửa đổi Bộ luật Hình sự 2017",
        "amends_articles": ["Điều 134"],
    }
    other = {"article": "Điều 134", "document_title": "Luật Thi hành án hình sự"}

    assert has_article(original, "134") and has_article(amending, "134")
    assert not has_article(original, "135")
    assert not has_article(other, "134")
