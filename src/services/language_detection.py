from langdetect import LangDetectException, detect


def detect_language_offline(text: str) -> str:
    """Guesses the language using local n-gram statistics (the langdetect
    library), with NO network/LLM call — used exactly when Gemini CANNOT
    be called for translation (Gemini itself is erroring/out of quota,
    calling it again would just fail too), only to PICK one of the
    pre-written static translations by ISO 639-1 code (see
    AskService._security_fallback_node,
    AskService._service_unavailable_fallback_node,
    GenerationService._pick_fixed_error_answer) — not used for business
    classification/reasoning, so it doesn't break the "LLM-independent"
    guarantee of the branches that call it, and it doesn't default to
    English for people asking in another language (this system serves
    multiple languages). Returns "en" when it can't guess (text too short,
    all digits/symbols).
    """
    try:
        return detect(text)
    except LangDetectException:
        return "en"


# langdetect codes -> the language names the rest of the pipeline uses
# (what intent_guard reports and NestJS stores with the answer).
_LANGUAGE_NAMES = {
    "vi": "Vietnamese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "ru": "Russian",
    "th": "Thai",
}


def detect_language_name_offline(text: str) -> str:
    """detect_language_offline as a language name ("Vietnamese"), for the
    branches that answer without intent_guard (which is what normally
    names the language) — so the stored answer isn't labelled English
    just because the guard was skipped. Falls back to English.
    """
    return _LANGUAGE_NAMES.get(detect_language_offline(text), "English")
