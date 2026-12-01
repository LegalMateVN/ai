"""Which text goes to retrieval and web search for a question — see
AskService._resolve_retrieval_query (the only caller in the app) and
evals/run_search_query_eval.py (which checks the same choice against the
real model).
"""

# A first question of at most this many words (no conversation, no image)
# is searched exactly as written. guard.md asks the model to leave such a
# question verbatim, but the lite model sometimes still rephrases it a
# little ("với" -> "đối với", a topic appended), which only blurs keyword
# search. Longer questions are the stories guard.md condenses.
SHORT_QUESTION_MAX_WORDS = 20


def pick_search_query(
    question_vi: str,
    retrieval_query_vi: str,
    has_conversation: bool,
    has_image_attachment: bool = False,
) -> str:
    """retrieval_query_vi is intent_guard's standalone search query (same
    Gemini call as the classification, see guard.md): the topic filled in
    for a follow-up, legal keywords added for an image question, a long
    story condensed to one legal search query. It is used whenever one of
    those can apply — a conversation, an image, or a long question — and
    question_vi otherwise, or when it is empty. Only the searches use this;
    the answer still reads the user's own question.
    """
    guard_query = retrieval_query_vi.strip()
    if not guard_query:
        return question_vi
    is_short = len(question_vi.split()) <= SHORT_QUESTION_MAX_WORDS
    if is_short and not has_conversation and not has_image_attachment:
        return question_vi
    return guard_query
