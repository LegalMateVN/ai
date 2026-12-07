import json
import time
import unicodedata
from enum import StrEnum
from typing import Iterator, NamedTuple

from google.genai import types

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider
from src.core.genai_client import build_genai_client
from src.prompts import load_prompt, load_prompt_dir
from src.schemas.token_usage import TokenUsage, usage_from_response
from src.services.asker_context import asker_block
from src.services.document_validity import today_in_vietnam
from src.services.attachment_service import (
    ResolvedAttachment,
    build_multimodal_contents,
)
from src.services.language_detection import detect_language_offline
from src.services.prompt_overlap import NOTABLE_RUN_CHARS, longest_shared_run

FALLBACK_ANSWER = load_prompt("messages/fallback_answer.md")

# Happens exactly when a Gemini call fails (network/quota/timeout...), so
# we CANNOT call Gemini again to translate this error message (it would
# just fail again) — pre-written static translations keyed by ISO 639-1
# code + guessing the question's language locally via langdetect (see
# _pick_generation_error_answer), same mechanism as
# AskService._service_unavailable_fallback_node/_security_fallback_node.
GENERATION_ERROR_ANSWER_TRANSLATIONS: dict[str, str] = load_prompt_dir(
    "messages/generation_error_translations"
)
# Original constant — kept so AskService._is_generation_error can recognize
# this sentinel in old conversation history (saved before multilingual
# translations existed) and as the fallback value when the language can't
# be guessed.
GENERATION_ERROR_ANSWER = GENERATION_ERROR_ANSWER_TRANSLATIONS["en"]

# The model always opens with exactly this marker (untranslated, nothing
# added before it) when it hits the "no relevant data" case — the code only
# needs to check for this prefix, it doesn't care what language the
# sentence after it is written in. Previously the code matched the WHOLE
# fixed Vietnamese sentence VERBATIM, so it broke as soon as the answer
# needed to be written in another language (the model would translate that
# whole sentence too) — using one fixed marker that survives any language
# fixes this at the root, and is also safe for streaming (detected right
# away, before any text is shown to the user — see AskService.ask_stream).
NO_CONTEXT_MARKER = "<<NO_CONTEXT>>"

class ClarifyMode(StrEnum):
    # A clarifying question may be asked this turn. The DECISION is a
    # separate call (decide_clarify), never the answer model's: with the
    # (a)(b)(c) conditions in the answer prompt, the model once weighed
    # them out loud in the answer itself, quoting condition (c) word for
    # word (ai-upgrade-plan.md Phần 4, F2/F3). So the answer prompt says
    # nothing about clarifying.
    ALLOW = "allow"
    # The previous turn was a clarifying question: answer now, stating any
    # assumption — never two clarifications in a row (clarify_answer_now.md,
    # added to the USER turn so the system prompt stays the same on every
    # turn and Gemini can cache its prefix).
    ANSWER_NOW = "answer_now"
    # Feature switched off: no clarifying question (the answer still
    # answers by cases, answer_with_cases.md).
    OFF = "off"


CLARIFY_ANSWER_NOW_PROMPT = load_prompt("generation/clarify_answer_now.md")
# Every other turn: when the conclusion for the user's own situation still
# depends on a fact they didn't give, answer anyway — the usual case first,
# then each case that changes the conclusion — instead of asking back
# (decide_clarify now only asks when that would be too tangled, condition
# (d) of clarify_decision.md). Also in the user turn, for the same cache
# reason, and never in the system prompt: rules about missing facts there
# once made the model weigh them out loud in the answer (step 4.8).
ANSWER_WITH_CASES_PROMPT = load_prompt("generation/answer_with_cases.md")


def _with_clarify_note(prompt: str, mode: str) -> str:
    """The answer's user turn, plus the "answer now" instruction on the
    turn right after a clarifying question, or the "answer by cases" one
    on any other turn."""
    if mode == ClarifyMode.ANSWER_NOW:
        return f"{prompt}\n\n{CLARIFY_ANSWER_NOW_PROMPT}"
    return f"{prompt}\n\n{ANSWER_WITH_CASES_PROMPT}"


# Decides whether to ask a clarifying question before answering — run by
# AskService alongside the answer call, see decide_clarify.
CLARIFY_DECISION_PROMPT = load_prompt("generation/clarify_decision.md")
CLARIFY_DECISION_INPUT_TEMPLATE = load_prompt("generation/clarify_decision_input.md")
# One boolean per condition of clarify_decision.md, and the code asks only
# when all three hold (CLARIFY_CONDITIONS). A single "clarify" flag was
# often inconsistent with the model's own reasoning on the lite model (its
# reason said "a general rule, answer now" and the flag said ask) — see
# ai-upgrade-plan.md F4.
CLARIFY_CONDITIONS = (
    "sources_relevant",
    "own_case_missing_fact",
    "flips_yes_no",
    # (d): answering by cases (answer_with_cases.md) would be too tangled
    # — two or more missing facts that each flip it, or a fact with more
    # than three outcomes. One missing fact with 2-3 cases is answered.
    "cases_too_many",
)
CLARIFY_DECISION_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        # First, so the model reasons before it decides. Never shown: the
        # reasoning has a field of its own instead of leaking into text the
        # user reads (the 4.8 incident).
        "reason": types.Schema(type=types.Type.STRING),
        **{name: types.Schema(type=types.Type.BOOLEAN) for name in CLARIFY_CONDITIONS},
        "question": types.Schema(type=types.Type.STRING),
    },
    required=["reason", *CLARIFY_CONDITIONS, "question"],
    property_ordering=["reason", *CLARIFY_CONDITIONS, "question"],
)


class ClarifyDecision(NamedTuple):
    # The question to ask instead of answering; "" = answer now.
    question: str = ""
    # The model's own reasoning (logged, never shown to the user).
    reason: str = ""
    usage: TokenUsage = TokenUsage()
    elapsed_ms: float = 0.0
    # The sources the decision was judged from (citation labels: document,
    # article / web page), for logs and evals.
    sources: tuple[str, ...] = ()
    # Why there is no decision: "" = there is one, "json" = the reply was
    # not the JSON object asked for (truncated, malformed), "call" = the
    # call itself failed.
    error: str = ""


# Restores the diacritics of a Vietnamese clarifying question the decision
# wrote without them (decide_clarify, _restored_question).
RESTORE_DIACRITICS_PROMPT = load_prompt("generation/restore_diacritics.md")
# A Vietnamese question with at least this many words and not one
# diacritic was written without them: real Vietnamese text that long
# always has some (a two-word reply might not).
UNACCENTED_MIN_WORDS = 4
# Below this much time left in the decision's budget, a question without
# diacritics is dropped (answer now) instead of restored.
RESTORE_DIACRITICS_MIN_SECONDS = 2.0


def _today_text() -> str:
    """Today in Vietnam time (dd/mm/yyyy), the [NGÀY HIỆN TẠI] block of the
    answer and clarify decision inputs."""
    return today_in_vietnam().strftime("%d/%m/%Y")


def _is_vietnamese(language: str) -> bool:
    return (language or "").strip().casefold().startswith("vietnam")


def _without_diacritics(text: str) -> str:
    """text's letters and digits, lower-case, with every diacritic removed
    (đ -> d): two texts that differ only in diacritics give the same."""
    decomposed = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(
        ch for ch in decomposed if ch.isalnum() and not unicodedata.combining(ch)
    )


def _lacks_diacritics(text: str) -> bool:
    """True for Vietnamese written without any diacritic ("Ban da dong bao
    hiem bao lau?"). Never true for a few words, which may simply have
    none."""
    words = [word for word in text.split() if any(ch.isalpha() for ch in word)]
    if len(words) < UNACCENTED_MIN_WORDS:
        return False
    folded = text.casefold()
    return "đ" not in folded and not any(
        unicodedata.combining(ch) for ch in unicodedata.normalize("NFD", folded)
    )


# The decision's log line keeps the reason short: it retells the user's own
# situation (ages, money, family), which the service doesn't log anywhere
# else. The full reason is on ClarifyDecision (evals keep it).
CLARIFY_LOG_REASON_CHARS = 200
# Source labels are law articles or web page titles, not user data, but a
# web title can be long: each is cut to this many characters.
CLARIFY_LOG_SOURCE_CHARS = 80


def _clipped(text: str, limit: int = CLARIFY_LOG_REASON_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _logged_sources(sources: tuple[str, ...]) -> str:
    return repr([_clipped(label, CLARIFY_LOG_SOURCE_CHARS) for label in sources])


def _usable_clarify_question(data: dict) -> str:
    """The question from a decision, or "" when a condition doesn't hold
    or the question isn't a question. Its length is the model's call: it
    asks as many things as the YES/NO conclusion needs
    (clarify_decision.md), so there is no cap."""
    if not all(data.get(name) is True for name in CLARIFY_CONDITIONS):
        return ""
    question = " ".join(str(data.get("question") or "").split())
    if (
        not question
        or "[[" in question
        or not any(mark in question for mark in "?？؟")
    ):
        return ""
    return question

# This USED TO derive a value back from (max_output_tokens -
# thinking_budget) — dropped once we switched to thinking_budget=-1
# (AUTOMATIC, letting Gemini decide how much to think on its own, no
# separate thinking cap enforced anymore — see generate_answer). Why: real
# benchmarking showed thinking_budget=-1 can let the model use 95%+ of
# max_output_tokens on thinking for a hard question, making that
# subtraction formula produce negative/meaningless numbers. NestJS now
# sends `target_words` directly (hardcoded per the admin-chosen length
# preset — see ThinkingLevel.targetWords on the backend), so there's no
# more need to derive it from tokens.
#
# Also benchmarked: a SPECIFIC word-count instruction (as opposed to a
# qualitative one like "be brief") really does control the final answer's
# length, even when thinking isn't capped — the model tracks the target
# closely (~20-30% over, always complete, never truncated) AS LONG AS
# max_output_tokens is generous enough (see ThinkingLevel.maxOutputTokens,
# whose floor was raised to >= 4096 for every level).
def _depth_guidance_for_words(target_words: int) -> str:
    """The ANALYSIS-DEPTH guidance sentence, chosen automatically from
    target_words — the content is identical to the promptGuidance devs had
    already hand-written well for low/medium/high before (see the
    ThinkingLevels migration history), just now derived AUTOMATICALLY from
    a single integer (targetWords) instead of typed by an admin — avoids
    reopening the prompt-injection risk of free text. Serves the same
    purpose as STYLE_PROMPT_FRAGMENTS (a fixed enum) but on a different
    axis: style is TONE, this is ANALYSIS DEPTH — the two axes stack, they
    don't replace each other.

    The 200/600 thresholds are UNCHANGED from the original (matching the 3
    old seeded presets exactly: 150/300/1200 words) — the first two
    branches are untouched since they were already real-benchmarked before.
    Only one new threshold, 900, was added (see the "In-depth" preset —
    frontend/app/admin/(protected)/thinking-levels/page.tsx) to split it off
    from the last branch (>600, previously shared by both 900 and 1200) —
    the goal is to ask for less "comprehensive cross-referencing" at 900
    words than at 1200, which in turn lowers how much automatic thinking
    Gemini spends (real benchmark: a 1200-word question was once observed
    with thinking eating 15728/16384 tokens — 96% of the old cap, causing a
    truncated "High"/1200 answer — see finish_reason=MAX_TOKENS in the real
    logs). Any level an admin adds beyond the 5 standard presets still
    falls into exactly one of these 4 groups based on its own target_words,
    no extra configuration needed.
    """
    if target_words <= 200:
        return (
            "Suy nghĩ đơn giản, đi thẳng vào trọng tâm — nêu ngay quy định "
            "pháp luật áp dụng và kết luận, không cần liệt kê ngoại lệ hiếm "
            "gặp hay phân tích nhiều tình huống phụ."
        )
    if target_words <= 600:
        return (
            "Cân bằng giữa ngắn gọn và đầy đủ căn cứ — giải thích rõ điều "
            "khoản áp dụng và lý do, có thể nêu thêm 1-2 ngoại lệ quan trọng "
            "nếu liên quan trực tiếp đến câu hỏi, không cần đi sâu mọi "
            "trường hợp hiếm gặp."
        )
    if target_words <= 900:
        return (
            "Phân tích khá đầy đủ, tập trung vào các điều khoản áp dụng "
            "trực tiếp — có thể đối chiếu thêm 1-2 điều khoản liên quan "
            "hoặc ngoại lệ quan trọng nếu thực sự cần thiết cho câu hỏi, "
            "giải thích ngắn gọn lập luận dẫn tới kết luận, KHÔNG cần rà "
            "soát toàn diện mọi điều khoản liên quan hay mọi trường hợp đặc "
            "biệt hiếm gặp."
        )
    return (
        "Phân tích sâu, đầy đủ nhiều khía cạnh — đối chiếu các điều khoản "
        "liên quan nếu có, nêu rõ ngoại lệ hoặc trường hợp đặc biệt, giải "
        "thích lập luận pháp lý dẫn tới kết luận thay vì chỉ nêu kết quả."
    )


def _build_length_guidance(target_words: int, style_key: str | None) -> str:
    """Builds the length + analysis-depth + answer-style guidance sentence,
    inserted into GENERATION_SYSTEM_PROMPT. Always includes a quantitative
    part (target_words, set by dev/admin per length preset) and a depth
    part (auto-derived from that same target_words, see
    _depth_guidance_for_words) — neither can be turned off. `style_key` (a
    fixed enum, NOT free text — see STYLE_PROMPT_FRAGMENTS) only ADDS ON
    TOP, it never replaces the two parts above.
    """
    words_low = max(round(target_words * 0.8), 1)
    words_high = max(round(target_words * 1.3), words_low + 1)

    guidance = (
        f"Trả lời trong khoảng {words_low}-{words_high} từ, đủ ý, ưu tiên kết "
        f"thúc trọn vẹn thay vì kể lan man. {_depth_guidance_for_words(target_words)}"
    )
    style_fragment = STYLE_PROMPT_FRAGMENTS.get(style_key or "neutral", "")
    if style_fragment:
        guidance = f"{guidance} {style_fragment}"
    return guidance


# Answer style — a FIXED enum written by devs (not free text from an
# admin) to avoid the prompt-injection risk of this field (see the
# discussion on switching promptGuidance from free text to an enum).
# "neutral" is deliberately left empty — adds nothing beyond the
# quantitative part above.
STYLE_PROMPT_FRAGMENTS: dict[str, str] = {
    "neutral": "",
    "formal": (
        "Dùng văn phong trang trọng, chuẩn mực, đúng thuật ngữ pháp lý — "
        "phù hợp văn bản hành chính."
    ),
    "friendly": (
        "Dùng văn phong gần gũi, dễ hiểu — giải thích thuật ngữ pháp lý bằng "
        "ngôn ngữ đời thường khi có thể, vẫn giữ chính xác về nội dung."
    ),
}


GENERATION_SYSTEM_PROMPT = load_prompt("generation/system.md")

# Generated replies for the turns that used to get one fixed sentence
# (unsafe / out of scope / greeting / prompt injection / no data) — see
# compose_response_stream. One shared system prompt plus one task prompt
# per kind; the old fixed sentence is still passed in as the fallback when
# Gemini fails.
RESPONSE_SYSTEM_PROMPT = load_prompt("responses/system.md")
# Who is asking, when it isn't a client (AskRequest.persona): appended to
# RESPONSE_SYSTEM_PROMPT so greetings, refusals and "no data" replies fit
# them — a lawyer is never told to go and find a lawyer, an admin is talked
# to as the platform's operator.
RESPONSE_AUDIENCE: dict[str, str] = {
    "lawyer": "\n\n" + load_prompt("responses/audience_lawyer.md"),
    "admin": "\n\n" + load_prompt("responses/audience_admin.md"),
}
RESPONSE_PROMPT_TEMPLATES: dict[str, str] = {
    kind: load_prompt(f"responses/{kind}.md")
    for kind in (
        "unsafe",
        "out_of_scope",
        "greeting",
        "security",
        "no_context",
        "event_name",
        "event_too_vague",
    )
}

REWRITE_PROMPT_TEMPLATE = load_prompt("generation/rewrite_query.md")

ANSWER_PROMPT_TEMPLATE = load_prompt("generation/answer.md")

# Used instead of GENERATION_SYSTEM_PROMPT / ANSWER_PROMPT_TEMPLATE when the
# answer is grounded on WEB search results (the document store had nothing
# — see AskService._web_search_node): the answer must open with a line
# saying the information comes from the web, and cites "NGUỒN WEB n".
GENERATION_WEB_SYSTEM_PROMPT = load_prompt("generation/system_web.md")
ANSWER_WEB_PROMPT_TEMPLATE = load_prompt("generation/answer_web.md")

TITLE_PROMPT_TEMPLATE = load_prompt("generation/title.md")

# Rolling summary of a session's older turns — internal memory the backend
# stores per chat session and sends back as AskRequest.history_summary
# (see summarize_history). Not the user-facing recap
# (summarize_conversation.md).
SUMMARIZE_HISTORY_PROMPT_TEMPLATE = load_prompt("generation/summarize_history.md")

# Used when the user just asks to re-present the IMMEDIATELY PRECEDING
# legal answer (change length/language/style/whether sources are cited) —
# no new document lookup, just transforming the content already in
# history.
REFORMAT_PROMPT_TEMPLATE = load_prompt("generation/reformat.md")

# Used when the user asks to summarize the WHOLE conversation so far (not
# just the last answer) — see AskService._build_full_history_reference /
# is_full_history_summary. Unlike REFORMAT_PROMPT_TEMPLATE, this reads the
# full transcript plus a freshly re-indexed reference list spanning every
# turn's citations, since a single turn's citation numbering isn't unique
# across the whole session.
SUMMARIZE_CONVERSATION_PROMPT_TEMPLATE = load_prompt(
    "generation/summarize_conversation.md"
)


class ThoughtSummary(str):
    """A piece of the answer model's thought summary (include_thoughts),
    yielded by generate_answer_stream alongside the answer text. Never part
    of the answer: AskService turns it into a "status" event so the wait
    shows what the model is working on instead of a bare spinner."""


GEMINI_THINKING_LEVELS = ("minimal", "low", "medium", "high")
# Gemini stops thinking at 96% of max_output_tokens (measured: 1,966 of
# 2,048, 7,863 of 8,192, 31,455 of 32,768) and answers with what is left,
# mid-thought: the answer is cut short, or now and then is the rest of the
# thought itself.
THINKING_CUT_SHARE = 0.95


def answer_thinking_config(
    model: str, thinking_level: str | None, include_thoughts: bool = False
) -> types.ThinkingConfig:
    """The answer model's thinking: Gemini's own thinking_level when the
    request names one (the ThinkingLevel row's geminiThinkingLevel on the
    backend), else automatic (thinking_budget=-1, the old behaviour).
    thinking_level only exists from Gemini 3 on (an older model rejects
    it), so a gemini-2.x model keeps the automatic budget either way."""
    if thinking_level in GEMINI_THINKING_LEVELS and not model.startswith("gemini-2"):
        return types.ThinkingConfig(
            thinking_level=thinking_level.upper(), include_thoughts=include_thoughts
        )
    return types.ThinkingConfig(thinking_budget=-1, include_thoughts=include_thoughts)


def _split_thought_parts(chunk) -> tuple[list[str], str]:
    """(thought summary pieces, answer text) of one streamed chunk —
    chunk.text alone skips thought parts, so they are read part by part."""
    candidates = getattr(chunk, "candidates", None) or []
    content = getattr(candidates[0], "content", None) if candidates else None
    parts = getattr(content, "parts", None) if content is not None else None
    if not parts:
        return [], getattr(chunk, "text", None) or ""
    thoughts: list[str] = []
    text = ""
    for part in parts:
        if not part.text:
            continue
        if getattr(part, "thought", None):
            thoughts.append(part.text)
        else:
            text += part.text
    return thoughts, text


def _model_selection_config_for(model: str) -> types.ModelSelectionConfig | None:
    """See GenerationService._model_selection_config: required when `model`
    is a Vertex AI Model Optimizer, None for every fixed model."""
    if not model.startswith("model-optimizer"):
        return None
    return types.ModelSelectionConfig(
        feature_selection_preference=types.FeatureSelectionPreference.BALANCED
    )


class GenerationService:
    def __init__(
        self,
        provider: GeminiProvider | None = None,
        model: str | None = None,
    ) -> None:
        self.settings = get_settings()
        self.client = build_genai_client(
            provider or self.settings.default_gemini_provider
        )
        # Model used for EVERY Gemini call on this instance (generate_answer,
        # rewrite_query, generate_title...) — chosen separately per provider
        # by the admin (see GeminiProviderSettings.aiStudioModel/vertexAiModel
        # on the NestJS side), sent with every request, no redeploy needed
        # to change the model.
        self.model = model or self.settings.default_gemini_model
        # Usage from the most recent Gemini call on this instance — the
        # caller reads it right after calling the matching method
        # (single-threaded, no race).
        self.last_usage = TokenUsage()
        # finish_reason and implicitly cached prompt tokens of the most
        # recent generate_answer[_stream] call, read by AskService for
        # node_metrics (see _record_generation_metrics there).
        self.last_finish_reason: str | None = None
        self.last_cached_tokens = 0
        # Longest run of the last answer copied verbatim from its system
        # prompt (see _note_prompt_overlap) — logged only, never acted on.
        self.last_prompt_overlap = 0
        # The last answer's thinking (nearly) used up max_output_tokens, or
        # the answer ran out of them (see _note_thinking_cut).
        self.last_thinking_cut = False

    def _note_thinking_cut(self, usage_metadata, max_output_tokens: int) -> None:
        """Records (and logs) an answer whose thinking was cut off by
        max_output_tokens, or that ran out of them — THINKING_CUT_SHARE.
        Never changes the answer."""
        thoughts = getattr(usage_metadata, "thoughts_token_count", None) or 0
        self.last_thinking_cut = bool(max_output_tokens) and (
            thoughts >= THINKING_CUT_SHARE * max_output_tokens
            or self.last_finish_reason == "MAX_TOKENS"
        )
        if self.last_thinking_cut:
            print(
                f"[generate_answer] thinking cut: {thoughts} thinking tokens of "
                f"max_output_tokens={max_output_tokens}, "
                f"finish_reason={self.last_finish_reason}"
            )

    def _note_prompt_overlap(self, answer: str, system_prompt: str) -> None:
        """Records (and, when long, logs) how much of the answer was copied
        word for word from its instructions — the sensor that replaced the
        4.8 leak guard, see prompt_overlap.py. Never changes the answer."""
        try:
            run = longest_shared_run(answer, system_prompt)
        except Exception as exc:  # a sensor must never break an answer
            print(f"[generate_answer] prompt overlap check failed: {exc}")
            return
        self.last_prompt_overlap = len(run)
        if len(run) >= NOTABLE_RUN_CHARS:
            print(
                f"[generate_answer] answer shares {len(run)} chars with the "
                f"system prompt: {run!r}"
            )

    def _log_finish_reason(self, node: str, candidates) -> str | None:
        """Logs why Gemini stopped generating text (finish_reason) for a
        node — OBSERVATION ONLY (print), doesn't change behavior/persist to
        DB. Used to tell apart an answer truncated by running out of
        max_output_tokens (finish_reason=MAX_TOKENS) from other reasons
        (SAFETY, RECITATION, the model stopping itself=STOP...) — the
        existing token_usage can't distinguish these cases (e.g. a real
        case seen: a "Low" preset answer got truncated even though
        answer_tokens was still well under the cap).
        """
        try:
            finish_reason = candidates[0].finish_reason
        except (IndexError, TypeError, AttributeError):
            finish_reason = None
        print(f"[{node}] finish_reason={finish_reason}")
        if finish_reason is None:
            return None
        return getattr(finish_reason, "name", None) or str(finish_reason)

    def _remember_answer_metrics(self, candidates, usage_metadata) -> None:
        """Keeps finish_reason and the implicitly cached prompt tokens of
        an answer call, for node_metrics. cached_content_token_count tells
        whether Gemini's implicit prefix cache already hits the system
        prompt (see ai-upgrade-plan.md, Phần 4 C).
        """
        self.last_finish_reason = self._log_finish_reason("generate_answer", candidates)
        self.last_cached_tokens = (
            getattr(usage_metadata, "cached_content_token_count", None) or 0
        )

    def _log_model_version(self, node: str, model_version: str | None) -> None:
        """Logs the model that ACTUALLY answered (response.model_version)
        — OBSERVATION ONLY (print). Normally identical to self.model (the
        fixed name the admin chose), but when self.model is a Vertex AI
        Model Optimizer (an endpoint that picks a model per question, see
        _model_selection_config), this is the ONLY WAY to know which model
        was actually used for that question.
        """
        print(f"[{node}] model={self.model} model_version={model_version}")

    def _model_selection_config(self) -> types.ModelSelectionConfig | None:
        """Only applies when self.model is a Vertex AI Model Optimizer — a
        special endpoint (model id starting with "model-optimizer", e.g.
        "model-optimizer-exp-04-09") that picks the best-fitting Gemini
        model (Pro/Flash...) for EACH question instead of using one fixed
        model — see the admin picking "Automatic" for Vertex AI on the AI
        Management page (GeminiProviderSettings.vertexAiModel). This
        parameter MUST be included on EVERY request that uses
        model-optimizer (missing it errors out the API) — None for every
        normal fixed model, harmless since this field already defaults to
        None in GenerateContentConfig.

        Google currently only supports Model Optimizer through Vertex AI,
        not on AI Studio — the FE only shows the "Automatic" option in the
        Vertex AI card's dropdown, not on AI Studio.
        """
        return _model_selection_config_for(self.model)

    def _clarify_decision_model(self) -> str:
        """clarify_decision_model: empty = intent_guard_model, "answer" =
        this instance's answer model (self.model), else that model name."""
        configured = self.settings.clarify_decision_model.strip()
        if not configured:
            return self.settings.intent_guard_model
        if configured == "answer":
            return self.model
        return configured

    def _pick_generation_error_answer(self, question: str) -> str:
        detected = detect_language_offline(question)
        return GENERATION_ERROR_ANSWER_TRANSLATIONS.get(
            detected, GENERATION_ERROR_ANSWER
        )

    def rewrite_query(self, question: str, history_text: str) -> str:
        self.last_usage = TokenUsage()
        prompt = REWRITE_PROMPT_TEMPLATE.format(
            history_text=history_text,
            question=question,
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    # Fully disables thinking (not just capping the
                    # budget) — the model has "thinking" ON BY DEFAULT if
                    # thinking_config is left unset, and those hidden
                    # reasoning tokens also count against
                    # max_output_tokens. Rewriting a question doesn't need
                    # multi-step reasoning; leaving it at default would eat
                    # up the cap set above before it gets a chance to
                    # produce visible text (this really caused a bug: a
                    # title got truncated to exactly 1 word, see
                    # generate_title).
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=self.settings.rewrite_max_output_tokens,
                ),
            )
            self.last_usage = usage_from_response(response.usage_metadata)
            rewritten = response.text.strip()
            return rewritten or question
        except Exception as exc:
            print(f"Lỗi rewrite câu hỏi: {exc}")
            return question

    def translate_status(self, text: str, language: str) -> str | None:
        """A thought-summary heading (Gemini writes them in English whatever
        the prompt's language) in `language`, for the "status" line shown
        while the answer model thinks — the lite model, no thinking, a few
        words in and out. None on any failure: the caller then shows
        nothing new rather than English or an error. Leaves self.last_*
        alone (its few tokens are not counted in the turn's usage)."""
        prompt = (
            f"Dịch dòng trạng thái sau sang {language}, ngắn gọn, giữ nguyên "
            "số hiệu điều luật, dạng một cụm động từ mô tả việc đang làm "
            "(vd: 'Đang xác định khung hình phạt'). Chỉ trả về bản dịch, "
            f"không thêm gì khác.\n\n{text}"
        )
        try:
            response = self.client.models.generate_content(
                model=self.settings.intent_guard_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=64,
                ),
            )
            translated = (response.text or "").strip().strip('"').strip()
            return translated or None
        except Exception as exc:
            print(f"Lỗi dịch trạng thái suy nghĩ: {exc}")
            return None

    def _build_generation_system_prompt(
        self,
        language: str,
        target_words: int,
        style_key: str | None,
        web: bool = False,
    ) -> str:
        template = GENERATION_WEB_SYSTEM_PROMPT if web else GENERATION_SYSTEM_PROMPT
        return template.format(
            language=language,
            no_context_marker=NO_CONTEXT_MARKER,
            length_guidance=_build_length_guidance(target_words, style_key),
        )

    def generate_answer(
        self,
        question: str,
        history_text: str,
        reference_text: str,
        language: str = "Vietnamese",
        target_words: int = 300,
        max_output_tokens: int = 2048,
        style_key: str | None = None,
        attachments: list[ResolvedAttachment] | None = None,
        web: bool = False,
        clarify_mode: str = ClarifyMode.OFF,
        thinking_level: str | None = None,
    ) -> str:
        self.last_usage = TokenUsage()
        self.last_finish_reason = None
        self.last_cached_tokens = 0
        self.last_prompt_overlap = 0
        self.last_thinking_cut = False
        prompt = (ANSWER_WEB_PROMPT_TEMPLATE if web else ANSWER_PROMPT_TEMPLATE).format(
            history_text=history_text,
            reference_text=reference_text,
            # Today (Vietnam time), like the clarify decision's input: an
            # age given as a birth date, "hôm qua", "năm nay" can only be
            # worked out with it. In the user turn, after the sources: the
            # system prompt stays byte-identical for Gemini's cache.
            today=_today_text(),
            question=question,
        )
        contents = build_multimodal_contents(
            _with_clarify_note(prompt, clarify_mode), attachments
        )
        system_prompt = self._build_generation_system_prompt(
            language, target_words, style_key, web
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    system_instruction=system_prompt,
                    temperature=self.settings.generation_temperature,
                    # AUTOMATIC — no separate thinking cap enforced
                    # anymore, see the comment on _build_length_guidance.
                    # max_output_tokens is still the only SAFETY cap, and
                    # must be generous enough (>= 4096, see ThinkingLevel
                    # on the backend) to avoid truncation. thinking_level
                    # (Gemini's own levels) replaces it when given.
                    thinking_config=answer_thinking_config(self.model, thinking_level),
                    max_output_tokens=max_output_tokens,
                ),
            )
            self._remember_answer_metrics(response.candidates, response.usage_metadata)
            self._note_thinking_cut(response.usage_metadata, max_output_tokens)
            self._log_model_version("generate_answer", response.model_version)
            self.last_usage = usage_from_response(response.usage_metadata)
            self._note_prompt_overlap(response.text or "", system_prompt)
            return response.text
        except Exception as exc:
            print(f"Lỗi generate answer: {exc}")
            return self._pick_generation_error_answer(question)

    def decide_clarify(
        self,
        question: str,
        history_text: str,
        reference_text: str,
        language: str = "Vietnamese",
        sources: tuple[str, ...] = (),
    ) -> ClarifyDecision:
        """Whether to ask the user a clarifying question instead of
        answering: the (a)-(d) conditions of clarify_decision.md, each
        answered on its own and all required (CLARIFY_CONDITIONS), judged
        with the sources (whether a missing fact flips the legal conclusion
        depends on them) in a call of its own, returning JSON. The model is
        clarify_decision_model (default the lite intent_guard_model, see
        _clarify_decision_model) with clarify_decision_thinking_budget.
        AskService runs it alongside the answer or before it
        (clarify_decision_mode).

        Thread-safe: may run on another thread while the answer streams, so
        it never touches self.last_* — its usage is returned instead. Any
        failure (network, truncated or malformed JSON, a question that
        isn't a question) means "answer now". sources: the labels of the
        sources in reference_text, only logged and returned.
        """
        started = time.perf_counter()
        prompt = CLARIFY_DECISION_INPUT_TEMPLATE.format(
            history_text=history_text.strip() or "(không có)",
            reference_text=reference_text,
            language=language or "Vietnamese",
            # Today (Vietnam time), so an age given as a birth date can be
            # worked out. In the user turn, after the sources: the system
            # instruction stays byte-identical for Gemini's cache.
            today=_today_text(),
            question=question,
        )
        model = self._clarify_decision_model()
        usage = TokenUsage()
        sources = tuple(sources)
        error = "call"
        try:
            response = self.client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=_model_selection_config_for(model),
                    system_instruction=CLARIFY_DECISION_PROMPT,
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=CLARIFY_DECISION_SCHEMA,
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=self.settings.clarify_decision_thinking_budget
                    ),
                    max_output_tokens=self.settings.clarify_decision_max_output_tokens,
                    # The turn stops waiting after this long and answers
                    # (AskService._settle_clarify_decision). Ending the call
                    # too frees its _CLARIFY_DECISIONS thread: with
                    # automatic thinking a slow call could otherwise hold it
                    # for minutes, and enough of them would queue every
                    # later turn's decision past its own deadline.
                    http_options=types.HttpOptions(
                        timeout=int(
                            self.settings.clarify_decision_timeout_seconds * 1000
                        )
                    ),
                ),
            )
            usage = usage_from_response(response.usage_metadata)
            error = "json"
            data = json.loads(response.text or "")
            if not isinstance(data, dict):
                raise ValueError(f"not a JSON object: {response.text!r}")
        except Exception as exc:
            print(
                f"[clarify_decision] no decision ({error}), answering: "
                f"{_clipped(str(exc))} sources={_logged_sources(sources)}"
            )
            return ClarifyDecision(
                usage=usage,
                elapsed_ms=(time.perf_counter() - started) * 1000,
                sources=sources,
                error=error,
            )
        question = _usable_clarify_question(data)
        if question and _is_vietnamese(language) and _lacks_diacritics(question):
            # Seen 2-3 times in ~200 clarifications (ai#36): the model
            # sometimes drops every diacritic although the prompt asks for
            # them. Sent as is it reads as broken; a cheap call restores
            # them, or the turn answers.
            question, restore_usage = self._restored_question(question, model, started)
            usage = usage + restore_usage
        decision = ClarifyDecision(
            question=question,
            reason=str(data.get("reason") or ""),
            usage=usage,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            sources=sources,
        )
        print(
            f"[clarify_decision] model={model} "
            f"conditions={[data.get(name) for name in CLARIFY_CONDITIONS]} "
            f"asked={bool(decision.question)} {decision.elapsed_ms:.0f}ms "
            f"sources={_logged_sources(sources)} reason={_clipped(decision.reason)!r}"
        )
        return decision

    def _restored_question(
        self, question: str, model: str, started: float
    ) -> tuple[str, TokenUsage]:
        """question (Vietnamese without diacritics) with its diacritics
        restored by `model`, no thinking, within what is left of the
        decision's timeout (from `started`, time.perf_counter()). The reply
        is used only if it is the same text with diacritics added: removing
        them again must give back exactly the same letters and digits, and
        it must still be a usable question. Otherwise "": answer now (the
        usual fallback for a decision that can't be used)."""
        remaining = self.settings.clarify_decision_timeout_seconds - (
            time.perf_counter() - started
        )
        if remaining < RESTORE_DIACRITICS_MIN_SECONDS:
            print("[clarify_decision] question without diacritics, no time to fix: answering")
            return "", TokenUsage()
        usage = TokenUsage()
        try:
            response = self.client.models.generate_content(
                model=model,
                contents=question,
                config=types.GenerateContentConfig(
                    model_selection_config=_model_selection_config_for(model),
                    system_instruction=RESTORE_DIACRITICS_PROMPT,
                    temperature=0,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=2048,
                    http_options=types.HttpOptions(timeout=int(remaining * 1000)),
                ),
            )
            usage = usage_from_response(response.usage_metadata)
            restored = " ".join((response.text or "").split())
        except Exception as exc:
            print(f"[clarify_decision] restoring diacritics failed, answering: {exc}")
            return "", usage
        if (
            _without_diacritics(restored) != _without_diacritics(question)
            or _lacks_diacritics(restored)
            or not _usable_clarify_question(
                {**dict.fromkeys(CLARIFY_CONDITIONS, True), "question": restored}
            )
        ):
            print("[clarify_decision] restored question changed more than diacritics: answering")
            return "", usage
        print("[clarify_decision] question had no diacritics: restored")
        return restored, usage

    def compose_response_stream(
        self,
        kind: str,
        question: str,
        history_text: str,
        language: str,
        repeat_count: int,
        fallback_text: str,
        practice_area_name: str | None = None,
        persona: str = "client",
        asker_name: str | None = None,
        scene: str = "",
        need: str = "",
    ) -> Iterator[str]:
        """Streams a freshly GENERATED reply for a turn that doesn't go
        through retrieval — kind is one of RESPONSE_PROMPT_TEMPLATES
        ("unsafe", "out_of_scope", "greeting", "security", "no_context",
        "event_name", the only one that uses scene; "event_too_vague", the
        only one that uses need: what is missing to search).
        Replaces the old "one fixed sentence, translated" fallbacks: the
        reply follows what the user actually said, and repeat_count (how
        many times this session already got this kind of reply, see
        AskService._count_previous_status) lets the prompt answer a
        repeated question more fully instead of repeating itself.

        Uses a fast model (response_composer_model, default the guard's
        lite model) — these replies are short and need no documents. If
        Gemini fails before writing anything, yields fallback_text (the old
        fixed sentence) so the user still gets an answer; if it fails
        mid-way, keeps what was already streamed.
        """
        self.last_usage = TokenUsage()
        model = (
            self.settings.response_composer_model
            or self.settings.intent_guard_model
        )
        practice_area_line = (
            "Lĩnh vực pháp lý liên quan (dùng khi gợi ý luật sư): "
            f"{practice_area_name}"
            if practice_area_name
            else ""
        )
        prompt = RESPONSE_PROMPT_TEMPLATES[kind].format(
            question=question,
            history_text=history_text.strip() or "(không có)",
            repeat_count=repeat_count,
            practice_area_line=practice_area_line,
            scene=scene or "(không rõ)",
            need=need or "(không rõ)",
        )
        model_selection_config = (
            types.ModelSelectionConfig(
                feature_selection_preference=types.FeatureSelectionPreference.BALANCED
            )
            if model.startswith("model-optimizer")
            else None
        )

        wrote_anything = False
        try:
            stream = self.client.models.generate_content_stream(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=model_selection_config,
                    system_instruction=RESPONSE_SYSTEM_PROMPT.format(
                        language=language or "Vietnamese"
                    )
                    + RESPONSE_AUDIENCE.get(persona, "")
                    + asker_block(asker_name, persona),
                    temperature=self.settings.response_composer_temperature,
                    # Small fixed budget, not 0: the lite model rejects 0
                    # (see response_composer_thinking_budget).
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=self.settings.response_composer_thinking_budget
                    ),
                    max_output_tokens=self.settings.response_composer_max_output_tokens,
                ),
            )
            last_usage_metadata = None
            last_candidates = None
            for chunk in stream:
                if chunk.usage_metadata is not None:
                    last_usage_metadata = chunk.usage_metadata
                if chunk.candidates:
                    last_candidates = chunk.candidates
                if chunk.text:
                    wrote_anything = True
                    yield chunk.text
            self._log_finish_reason(f"compose_response[{kind}]", last_candidates)
            self.last_usage = usage_from_response(last_usage_metadata)
        except Exception as exc:
            print(f"Lỗi compose_response[{kind}]: {exc}")
        if not wrote_anything:
            yield fallback_text

    def compose_response(self, *args, **kwargs) -> str:
        """Non-streaming compose_response_stream, for AskService.ask()."""
        return "".join(self.compose_response_stream(*args, **kwargs)).strip()

    def generate_title(
        self, question: str, answer: str, language: str = "Vietnamese"
    ) -> str:
        self.last_usage = TokenUsage()
        prompt = TITLE_PROMPT_TEMPLATE.format(
            question=question, answer=answer, language=language
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    temperature=0.3,
                    # Disable thinking — see the comment on rewrite_query.
                    # A 6-word title needs no reasoning; this is the exact
                    # node that once had a real bug: "Nhiệm" (truncated to
                    # 1 word) because thinking ate the whole 64-token cap
                    # before thinking was disabled.
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=self.settings.title_max_output_tokens,
                ),
            )
            self.last_usage = usage_from_response(response.usage_metadata)
            title = response.text.strip().strip('"').strip("'").strip()
            return title or question[:60]
        except Exception as exc:
            print(f"Lỗi generate title: {exc}")
            return question[:60]

    def generate_answer_stream(
        self,
        question: str,
        history_text: str,
        reference_text: str,
        language: str = "Vietnamese",
        target_words: int = 300,
        max_output_tokens: int = 2048,
        style_key: str | None = None,
        attachments: list[ResolvedAttachment] | None = None,
        web: bool = False,
        clarify_mode: str = ClarifyMode.OFF,
        thinking_level: str | None = None,
    ) -> Iterator[str]:
        """Yields the answer text, plus ThoughtSummary pieces (never part of
        the answer) when stream_thought_summaries is on."""
        self.last_usage = TokenUsage()
        self.last_finish_reason = None
        self.last_cached_tokens = 0
        self.last_prompt_overlap = 0
        self.last_thinking_cut = False
        prompt = (ANSWER_WEB_PROMPT_TEMPLATE if web else ANSWER_PROMPT_TEMPLATE).format(
            history_text=history_text,
            reference_text=reference_text,
            # Today (Vietnam time), like the clarify decision's input: an
            # age given as a birth date, "hôm qua", "năm nay" can only be
            # worked out with it. In the user turn, after the sources: the
            # system prompt stays byte-identical for Gemini's cache.
            today=_today_text(),
            question=question,
        )
        contents = build_multimodal_contents(
            _with_clarify_note(prompt, clarify_mode), attachments
        )
        system_prompt = self._build_generation_system_prompt(
            language, target_words, style_key, web
        )

        try:
            stream = self.client.models.generate_content_stream(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    system_instruction=system_prompt,
                    temperature=self.settings.generation_temperature,
                    # See the comment on generate_answer.
                    thinking_config=answer_thinking_config(
                        self.model,
                        thinking_level,
                        include_thoughts=self.settings.stream_thought_summaries,
                    ),
                    max_output_tokens=max_output_tokens,
                ),
            )
            # Gemini sends CUMULATIVE usage_metadata on every chunk (not a
            # delta) — the last chunk's usage_metadata holds the complete
            # figures. Same for finish_reason/model_version — only the last
            # chunk has a real value (model_version matters especially when
            # self.model is a Vertex AI Model Optimizer — see
            # _model_selection_config).
            last_usage_metadata = None
            last_candidates = None
            last_model_version = None
            answer = ""
            for chunk in stream:
                if chunk.usage_metadata is not None:
                    last_usage_metadata = chunk.usage_metadata
                if chunk.candidates:
                    last_candidates = chunk.candidates
                if chunk.model_version:
                    last_model_version = chunk.model_version
                thoughts, text = _split_thought_parts(chunk)
                for thought in thoughts:
                    yield ThoughtSummary(thought)
                if text:
                    answer += text
                    yield text
            self._remember_answer_metrics(last_candidates, last_usage_metadata)
            self._note_thinking_cut(last_usage_metadata, max_output_tokens)
            self._log_model_version("generate_answer_stream", last_model_version)
            self.last_usage = usage_from_response(last_usage_metadata)
            self._note_prompt_overlap(answer, system_prompt)
        except Exception as exc:
            print(f"Lỗi generate answer stream: {exc}")
            yield self._pick_generation_error_answer(question)

    def generate_title_stream(
        self, question: str, answer: str, language: str = "Vietnamese"
    ) -> Iterator[str]:
        self.last_usage = TokenUsage()
        prompt = TITLE_PROMPT_TEMPLATE.format(
            question=question, answer=answer, language=language
        )

        try:
            stream = self.client.models.generate_content_stream(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    temperature=0.3,
                    # Disable thinking — see the comment on
                    # rewrite_query/generate_title.
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=self.settings.title_max_output_tokens,
                ),
            )
            has_output = False
            last_usage_metadata = None
            for chunk in stream:
                if chunk.usage_metadata is not None:
                    last_usage_metadata = chunk.usage_metadata
                if chunk.text:
                    has_output = True
                    yield chunk.text
            self.last_usage = usage_from_response(last_usage_metadata)
            if not has_output:
                yield question[:60]
        except Exception as exc:
            print(f"Lỗi generate title stream: {exc}")
            yield question[:60]

    def reformat_answer(self, question: str, previous_answer: str) -> str:
        self.last_usage = TokenUsage()
        prompt = REFORMAT_PROMPT_TEMPLATE.format(
            question=question, previous_answer=previous_answer
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    temperature=self.settings.generation_temperature,
                    # Disable thinking — see the comment on rewrite_query.
                    # Reformatting only transforms an existing answer
                    # (length/language/style), it needs no new legal
                    # reasoning.
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=self.settings.reformat_max_output_tokens,
                ),
            )
            self.last_usage = usage_from_response(response.usage_metadata)
            return response.text
        except Exception as exc:
            print(f"Lỗi reformat answer: {exc}")
            return self._pick_generation_error_answer(question)

    def reformat_answer_stream(
        self, question: str, previous_answer: str
    ) -> Iterator[str]:
        self.last_usage = TokenUsage()
        prompt = REFORMAT_PROMPT_TEMPLATE.format(
            question=question, previous_answer=previous_answer
        )

        try:
            stream = self.client.models.generate_content_stream(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    temperature=self.settings.generation_temperature,
                    # Disable thinking — see the comment on reformat_answer.
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=self.settings.reformat_max_output_tokens,
                ),
            )
            last_usage_metadata = None
            for chunk in stream:
                if chunk.usage_metadata is not None:
                    last_usage_metadata = chunk.usage_metadata
                if chunk.text:
                    yield chunk.text
            self.last_usage = usage_from_response(last_usage_metadata)
        except Exception as exc:
            print(f"Lỗi reformat answer stream: {exc}")
            yield self._pick_generation_error_answer(question)

    def summarize_conversation(
        self, question: str, transcript: str, reference_text: str
    ) -> str:
        self.last_usage = TokenUsage()
        prompt = SUMMARIZE_CONVERSATION_PROMPT_TEMPLATE.format(
            question=question,
            transcript=transcript,
            reference_text=reference_text or "(không có)",
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    temperature=self.settings.generation_temperature,
                    # Disable thinking — see the comment on reformat_answer;
                    # same reasoning applies (no new legal research, just
                    # synthesizing text already in the conversation).
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=self.settings.summarize_conversation_max_output_tokens,
                ),
            )
            self.last_usage = usage_from_response(response.usage_metadata)
            return response.text
        except Exception as exc:
            print(f"Lỗi summarize conversation: {exc}")
            return self._pick_generation_error_answer(question)

    def summarize_conversation_stream(
        self, question: str, transcript: str, reference_text: str
    ) -> Iterator[str]:
        self.last_usage = TokenUsage()
        prompt = SUMMARIZE_CONVERSATION_PROMPT_TEMPLATE.format(
            question=question,
            transcript=transcript,
            reference_text=reference_text or "(không có)",
        )

        try:
            stream = self.client.models.generate_content_stream(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    temperature=self.settings.generation_temperature,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=self.settings.summarize_conversation_max_output_tokens,
                ),
            )
            last_usage_metadata = None
            for chunk in stream:
                if chunk.usage_metadata is not None:
                    last_usage_metadata = chunk.usage_metadata
                if chunk.text:
                    yield chunk.text
            self.last_usage = usage_from_response(last_usage_metadata)
        except Exception as exc:
            print(f"Lỗi summarize conversation stream: {exc}")
            yield self._pick_generation_error_answer(question)

    def summarize_history(
        self,
        old_summary: str | None,
        turns_text: str,
        language: str | None = None,
    ) -> str:
        """Folds turns that left the recent window into the session's
        rolling summary (see /summarize-history). Uses the lite model: it
        only condenses text already in the conversation. Raises on any
        Gemini failure or an empty reply, so the caller keeps the old
        summary instead of saving a broken one.
        """
        self.last_usage = TokenUsage()
        language_line = (
            f"Người dùng đang trao đổi bằng {language}: vẫn viết tóm tắt bằng "
            "tiếng Việt, giữ nguyên tên riêng và trích dẫn nguyên văn."
            if language and language.lower() not in ("vietnamese", "vi")
            else "Giữ nguyên tên riêng và cách người dùng gọi các bên."
        )
        prompt = SUMMARIZE_HISTORY_PROMPT_TEMPLATE.format(
            old_summary=(old_summary or "").strip() or "(chưa có)",
            turns_text=turns_text.strip() or "(không có)",
            max_words=self.settings.history_summary_max_words,
            language_line=language_line,
        )
        response = self.client.models.generate_content(
            model=self.settings.intent_guard_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                # The lite model rejects thinking_budget=0 — same small
                # budget as intent_guard.
                thinking_config=types.ThinkingConfig(
                    thinking_budget=self.settings.intent_guard_thinking_budget
                ),
                max_output_tokens=self.settings.history_summary_max_output_tokens,
            ),
        )
        self._log_finish_reason("summarize_history", response.candidates)
        self.last_usage = usage_from_response(response.usage_metadata)
        summary = (response.text or "").strip()
        if not summary:
            raise ValueError("summarize_history: empty reply")
        return summary
