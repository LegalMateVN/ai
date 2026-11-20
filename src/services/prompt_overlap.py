"""How much of an answer was copied word for word from the instructions.

Once (20/11/2026) an answer opened with a condition of the clarify rules
copied verbatim, then carried on with the model's own reasoning in English
(ai-upgrade-plan.md Phần 4, F2/F3). The cause was removed — the answer
prompt no longer asks the model to weigh whether to clarify — so this is
only a SENSOR: GenerationService logs the longest run every answer shares
with its system prompt, and evals/run_clarify_eval.py reports it. Nothing
is held back, retried or cut because of it: some answers are meant to copy
a sentence from the prompt (rule 1's "no documents" reply, the rule 3a
validity warning), so blocking on it hurt correct answers.
"""

# Runs at least this long are worth a look in the logs. Measured on real
# answers (20/11/2026): ordinary answers share 10-18 characters with the
# prompt, the validity warnings rules 3a/3b dictate 61-99, the leak 110.
NOTABLE_RUN_CHARS = 60
# The longest run measured; anything longer is reported at this length.
MAX_RUN_CHARS = 400


def normalize(text: str) -> str:
    """Case-folded, whitespace collapsed: the model re-capitalises and
    re-wraps what it copies."""
    return " ".join(text.split()).casefold()


def longest_shared_run(answer: str, prompt: str) -> str:
    """The longest stretch of normalized `answer` that also appears in
    normalized `prompt` ("" when they share nothing).

    Binary search on the length: if a run of n characters is shared, so is
    one of n - 1, so the longest length is the last n that still matches.
    Each probe is one set of the prompt's n-character windows.
    """
    text, haystack = normalize(answer), normalize(prompt)
    if not text or not haystack:
        return ""

    def shared_of_length(size: int) -> str:
        windows = {haystack[i : i + size] for i in range(len(haystack) - size + 1)}
        for i in range(len(text) - size + 1):
            if text[i : i + size] in windows:
                return text[i : i + size]
        return ""

    # Capped: past a few hundred characters the exact length tells nothing
    # more, and big windows make each probe slow.
    low, high, best = 1, min(len(text), len(haystack), MAX_RUN_CHARS), ""
    while low <= high:
        middle = (low + high) // 2
        found = shared_of_length(middle)
        if found:
            best, low = found, middle + 1
        else:
            high = middle - 1
    return best
