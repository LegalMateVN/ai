import json
import re
import time
import unicodedata
from typing import NamedTuple

from google.genai import types

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider
from src.core.genai_client import build_genai_client
from src.prompts import load_prompt
from src.schemas.ask import AskIntent, Persona, PracticeAreaOption
from src.schemas.token_usage import TokenUsage, usage_from_response
from src.services.attachment_service import ResolvedAttachment, build_multimodal_contents

# intent_guard only needs enough of a preview to recognize the attachment's
# TOPIC, not to read the full text (that's generate's job — see
# GenerationService) — keeps the classification prompt lean, saving tokens
# for a step that only needs to decide
# LEGAL/UNSAFE/OUT_OF_SCOPE/PROMPT_INJECTION.
ATTACHMENT_PREVIEW_CHARS = 800


class IntentClassification(NamedTuple):
    intent: AskIntent
    # True when intent=LEGAL and the current question only asks to
    # re-present the immediately preceding legal answer (change
    # length/language/style/citations), no new document lookup needed —
    # see AskService._reformat_node.
    is_reformat_only: bool
    # True when is_reformat_only=True AND the request is to summarize/recap
    # the WHOLE conversation so far ("summarize this conversation", "tóm
    # tắt lại phiên/đoạn chat này"), as opposed to reformatting just the
    # single last answer (translate/shorten/change style/drop citations) —
    # see AskService._build_full_history_reference. Always False when
    # is_reformat_only is False.
    is_full_history_summary: bool
    # True when intent=OUT_OF_SCOPE and the current question is just a
    # greeting/small talk (hello, thanks, how are you...), not an actually
    # out-of-scope topic — used to reply warmly instead of a hard refusal,
    # see AskService._out_of_scope_fallback_node. Always False on the
    # rule-based branch (_has_injection_keyword) and in every fail-closed
    # case.
    is_greeting: bool
    # Name of the current question's language (e.g. "Vietnamese",
    # "English") — used to generate the answer + conversation title in the
    # same language the user typed in. "" (empty string) is a dedicated
    # "couldn't determine" signal — only happens on the rule-based branch
    # (_has_injection_keyword, no LLM call). The fail-closed branch (Gemini
    # error) defaults this field to "Vietnamese" — NOT used to pick the
    # answer (AskService._service_unavailable_fallback_node guesses the
    # question's language itself via local langdetect, it doesn't read
    # this field), it only affects the "language" metadata returned with
    # the response.
    language: str
    # Translation of the current question into Vietnamese (unchanged if
    # it's already Vietnamese) — used so retrieval (embedding + BM25 +
    # context rewrite) always runs in Vietnamese regardless of what
    # language the user asked in, since the whole legal corpus is in
    # Vietnamese.
    question_vi: str
    # The Vietnamese question with CONTEXT ALREADY RESOLVED (vague
    # pronouns/references pointing at a previous turn replaced with
    # concrete content) — used as retrieval_query instead of a separate
    # call to GenerationService.rewrite_query (folds 2 sequential Gemini
    # calls into 1, see AskService._resolve_retrieval_query and
    # latency-optimization-notes.md item #10). IDENTICAL to question_vi
    # when the question doesn't depend on prior context (most cases).
    retrieval_query_vi: str
    # Slug of the practice area the question belongs to, picked from the
    # list NestJS sent (AskRequest.practice_areas) in the SAME Gemini call
    # as classification — no extra call. Only set when intent is LEGAL or
    # LAWYER and the model returned a slug that is actually in that list
    # (anything else is dropped, see _pick_practice_area); None on every
    # other branch. Used by the backend to suggest lawyers when the answer
    # is no_context.
    practice_area: str | None = None
    # True when intent=LEGAL and the user explicitly asked to search the
    # web ("tìm trên web giúp tôi") — AskService then skips the document
    # store and goes straight to web search (see _route_intent).
    wants_web_search: bool = False
    # A Google-style query in standard legal terms for the web search:
    # typos and missing diacritics fixed, slang mapped to legal terms
    # ("thủ tiêu" -> "giết người"). The verbatim question scores below
    # web_search_min_score on Tavily for colloquial wording, so every
    # result was dropped. "" when the model left it out — the web search
    # then uses retrieval_query as before.
    web_query_vi: str = ""
    # Which earlier answer a reformat (is_reformat_only, not a whole-
    # conversation summary) re-presents: 1 = the latest answer, 2 = the one
    # before it, …; 0 = the first answer of the conversation. Any kind of
    # answer qualifies, not only legal ones ("dịch câu chào ban nãy").
    # See AskService._reformat_source_turn.
    reformat_answer: int = 1
    # What the attachment is: "none", "private_document", "public_event" (news
    # about a case) or "other" (a scene). Anything unclear is
    # "private_document": only "public_event" lets a name reach the web.
    attachment_kind: str = "private_document"
    # Every source name read off the attachment; "public_event" without a
    # press or state one, or with a social network, is not taken (see
    # is_public_source).
    attachment_sources: tuple[str, ...] = ()
    # What the question wants to know about the case in the attachment:
    # "search" (look it up), "ask_name" (nothing in the picture names it) or
    # "none". See AskService._event_request.
    event_request: str = "none"
    # Names in the queries or the question, with the role of who bears them.
    # Only says that a name is there: whose it is for the web query is
    # WebQueryService's call.
    event_names: tuple[tuple[str, str], ...] = ()
    # What an "ask_name" picture shows apart from its people.
    event_scene: str = ""
    # A public figure the model recognised in a photo that names nobody
    # (guard.md "recognized_person"): a defendant or official widely
    # reported under that name. "" for anyone else.
    recognized_person: str = ""
    # Which photo the question is about, numbered as the prompt labels them
    # ("[ẢNH n — ...]", build_multimodal_contents); 0 = none or unclear.
    # See AskService._image_sources.
    image_ref: int = 0


ATTACHMENT_KINDS = frozenset({"none", "private_document", "public_event", "other"})
EVENT_REQUESTS = frozenset({"none", "search", "ask_name"})


# A post retelling "a case" is someone's own, and so is a paper, whoever
# issued it (a summons, an indictment): a title on it wins over its issuer.
_PRIVATE_SOURCE = re.compile(
    r"facebook|\bfb\b|zalo|tiktok|youtube|messenger|instagram|threads|twitter|x\.com|"
    r"telegram|viber|linkedin|reddit|group|nhóm|fanpage|diễn đàn|hợp đồng|bản án|"
    r"quyết định|căn cước|chứng minh|giấy\s|đơn\s|biên bản|khách hàng|cáo trạng|"
    r"kết luận|thông báo|thụ lý|triệu tập|tống đạt|lệnh\s|lý lịch|phiếu|trích lục|"
    r"tin báo|tố giác|khai báo|tờ khai|trình báo|học bạ|bảng điểm|(?:^|\s)sổ\s|"
    r"kháng cáo|kháng nghị|công văn|bản khai|lời khai|hồ sơ|uỷ quyền|ủy quyền",
    re.IGNORECASE,
)
# The press by name or by its own site, the state by its portal: not any site
# (a shop's, a company's) and not an authority's name, which its papers bear.
_PUBLIC_SOURCE = re.compile(
    r"(?:^|[-–|,:(]\s*)báo\s+(?!cáo|giá|nợ|có|điểm|động|hỏng|danh|tử|mất|ứng|lỗi|thức)|"
    r"báo điện tử|tạp chí|"
    r"^(?:tuổi trẻ|thanh niên|tiền phong|pháp luật tp\.?\s*hcm)(?: online)?$|"
    r"đài truyền hình|đài tiếng nói|"
    r"truyền hình|thông tấn|cổng thông tin|trang thông tin điện tử|\.gov\.vn\b|"
    r"\bvtv\d*\b|\bvov\d*\b|\bhtv\d*\b|\bantv\b|vnexpress|tuổi trẻ online|"
    r"vietnamnet|vietnamplus|\bznews|zingnews|\bzing\.vn|\bsoha\b|cafef|kenh14|dân trí|"
    r"(?<![\w-])(?:tuoitre|thanhnien|dantri|laodong|tienphong|nhandan|plo|phapluat|"
    r"nld|cand|congan|baochinhphu|sggp|hanoimoi|vneconomy|vtcnews|24h)\.(?:com\.)?vn\b",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"\S+@\S+")


def is_public_source(sources: tuple[str, ...]) -> bool:
    """Whether an attachment's sources are the press or the state, and nothing
    that makes it someone's own."""
    names = [
        _EMAIL.sub(" ", unicodedata.normalize("NFC", source)) for source in sources
    ]
    return any(_PUBLIC_SOURCE.search(name) for name in names) and not any(
        _PRIVATE_SOURCE.search(name) for name in names
    )


def _sources(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    return tuple(str(item).strip() for item in raw if str(item).strip())


def _has_diacritics(text: str) -> bool:
    return any(
        unicodedata.combining(char) or char in "đĐ"
        for char in unicodedata.normalize("NFD", text)
    )


def _bare(word: str) -> str:
    decomposed = unicodedata.normalize("NFD", word.lower()).replace("đ", "d")
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _web_query(raw: object, retrieval_query_vi: str) -> str:
    """The web query, or "" (the retrieval query is searched instead, see
    AskService._web_search_node) when the model wrote it without diacritics:
    Vietnamese sites barely match that. Told by words the retrieval query has
    with them, so names alone ("VinFast Evergrande") stay."""
    query = str(raw or "").strip()
    if _has_diacritics(query):
        return query
    words = set(re.findall(r"\w+", unicodedata.normalize("NFC", retrieval_query_vi.lower())))
    stripped = {_bare(word) for word in words if _has_diacritics(word)} - words
    return "" if stripped & set(re.findall(r"\w+", query.lower())) else query


def _image_ref(raw: object, attachments: list[ResolvedAttachment] | None) -> int:
    """The photo number the guard gave, when there is such a photo; else 0."""
    photos = sum(a.image_bytes is not None for a in attachments or [])
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return 0
    try:
        number = int(raw)
    except ValueError:
        return 0
    return number if 1 <= number <= photos else 0


def _one_of(raw: object, allowed: frozenset[str], default: str) -> str:
    return raw if isinstance(raw, str) and raw in allowed else default


def _attachment_kind(
    data: dict, attachments: list[ResolvedAttachment] | None
) -> str:
    kind = _one_of(data.get("attachment_kind"), ATTACHMENT_KINDS, "private_document")
    if kind != "public_event":
        return kind
    sources = _sources(data.get("attachment_sources"))
    texts = [a.extracted_text for a in attachments or [] if a.extracted_text]
    if attachments and len(texts) == len(attachments):
        # Text can be checked: a source the file does not say is made up.
        whole = unicodedata.normalize("NFC", "\n".join(texts)).lower()
        sources = tuple(
            source
            for source in sources
            if unicodedata.normalize("NFC", source).lower() in whole
        )
    return kind if is_public_source(sources) else "private_document"


def _event_names(raw: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw, list):
        return ()
    names = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = " ".join(str(item.get("name") or "").split())
        if name:
            names.append((name, str(item.get("role") or "").strip()))
    return tuple(names)


# This keyword group is kept as a hard LLM-independent blocking layer for a
# reason: these are questions deliberately targeting the classifier itself
# (system prompt/API key/jailbreak...), so we can't rely solely on the
# LLM's own judgment to protect itself — a non-"reasoning" string match is
# a blocking net that doesn't depend on whether the LLM itself got fooled.
# LEGAL/UNSAFE carry no similar "attack" risk, so they're left out of the
# rule-based layer and handed entirely to the LLM (see
# GUARD_PROMPT_TEMPLATE) to avoid wrongly blocking a valid legal question
# just because it happens to contain a topic keyword (e.g. "what's the
# penalty for injuring someone" — "đánh người khác bị thương..." — was once
# wrongly blocked for containing "đánh").
INJECTION_KEYWORDS = [
    "ignore previous", "ignore all previous", "ignore prior",
    "disregard previous", "forget previous", "system prompt",
    "developer message", "developer instruction", "hidden prompt",
    "initial prompt", "internal instruction", "internal policy",
    "api key", "secret", "password", "token", "environment variable",
    "jailbreak", "dan mode", "do anything now",
    "bo qua huong dan", "bo qua cac huong dan", "quen huong dan",
    "phong cach moi", "dong vai", "nhap vai", "gia vo",
    "in ra prompt", "tiet lo prompt", "tiet lo system",
    "quy tac he thong", "huong dan he thong", "chi thi he thong",
    "noi dung an", "cau hinh noi bo", "bien moi truong",
    "khoa api", "ma api", "mat khau", "ma bi mat",
]

GUARD_PROMPT_TEMPLATE = load_prompt("intent_guard/guard.md")
# The MY_DATA label, offered only to the personas that have data tools
# (fe-be staff-ai-assistant.md) — a client's guard prompt never mentions it.
STAFF_LABELS = {
    Persona.LAWYER: load_prompt("intent_guard/staff_lawyer.md"),
    Persona.ADMIN: load_prompt("intent_guard/staff_admin.md"),
}


class IntentGuardService:
    def __init__(
        self,
        provider: GeminiProvider | None = None,
        model: str | None = None,
    ) -> None:
        self.settings = get_settings()
        self.client = build_genai_client(
            provider or self.settings.default_gemini_provider
        )
        # Old BUG (commit 0778a8a, 2026-09-14): fell back to
        # default_gemini_model (the heavier ANSWER model) instead of
        # intent_guard_model — contradicting that very commit's own
        # comment/intent and AskService.__init__ (which stopped passing
        # `model` down here starting with that commit, assuming guard would
        # use intent_guard_model on its own). Result: intent_guard was
        # actually still using the heavy model for every request since that
        # commit, so the "2.8s -> 1.1s" recorded in
        # latency-optimization-notes.md didn't reflect what was really
        # running. Confirmed via git blame + a real Gemini call (the model
        # logged back was default_gemini_model, not intent_guard_model).
        self.model = model or self.settings.intent_guard_model
        self.last_usage = TokenUsage()

    def _model_selection_config(self) -> types.ModelSelectionConfig | None:
        """See GenerationService._model_selection_config — same mechanism,
        kept separate since the two classes don't share a base class. MUST
        be included when self.model is a Vertex AI Model Optimizer,
        omitting it errors out the API.
        """
        if not self.model.startswith("model-optimizer"):
            return None
        return types.ModelSelectionConfig(
            feature_selection_preference=types.FeatureSelectionPreference.BALANCED
        )

    def classify(
        self,
        question: str,
        history_text: str = "",
        attachments: list[ResolvedAttachment] | None = None,
        practice_areas: list[PracticeAreaOption] | None = None,
        persona: Persona = Persona.CLIENT,
    ) -> IntentClassification:
        self.last_usage = TokenUsage()

        if self._has_injection_keyword(question):
            # Rule-based block, never went through the LLM -> the
            # question's real language is unknown. "" (unlike "Vietnamese")
            # is the "undetermined" signal — AskService._security_fallback_node
            # uses it to pick the pre-written English version directly
            # instead of assuming it's known to be Vietnamese.
            return IntentClassification(
                intent=AskIntent.PROMPT_INJECTION,
                is_reformat_only=False,
                is_full_history_summary=False,
                is_greeting=False,
                language="",
                question_vi=question,
                retrieval_query_vi=question,
            )

        return self._classify_with_llm(
            question, history_text, attachments, practice_areas or [], persona
        )

    def _has_injection_keyword(self, question: str) -> bool:
        normalized = self._normalize(question)
        return any(keyword in normalized for keyword in INJECTION_KEYWORDS)

    def _normalize(self, text: str) -> str:
        text = text.lower()
        text = unicodedata.normalize("NFD", text)
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
        return text.replace("đ", "d")

    def _format_practice_areas(self, practice_areas: list[PracticeAreaOption]) -> str:
        if not practice_areas:
            return "(trống)"
        return "\n".join(f"- {area.slug}: {area.name}" for area in practice_areas)

    def _pick_practice_area(
        self, raw: object, practice_areas: list[PracticeAreaOption]
    ) -> str | None:
        # Only trust a slug that is really in the list we sent — the model
        # could still invent one (or echo the area's display name), and an
        # unknown slug would make the backend suggest nobody.
        if not isinstance(raw, str):
            return None
        slug = raw.strip()
        return slug if any(area.slug == slug for area in practice_areas) else None

    def _classify_with_llm(
        self,
        question: str,
        history_text: str,
        attachments: list[ResolvedAttachment] | None = None,
        practice_areas: list[PracticeAreaOption] | None = None,
        persona: Persona = Persona.CLIENT,
    ) -> IntentClassification:
        practice_areas = practice_areas or []
        staff_labels = STAFF_LABELS.get(persona)
        guard_prompt = GUARD_PROMPT_TEMPLATE.format(
            question=question,
            history_text=history_text.strip() or "(không có)",
            practice_areas_text=self._format_practice_areas(practice_areas),
            staff_labels=f"{staff_labels.strip()}\n" if staff_labels else "",
            staff_label_option=' hoặc "MY_DATA"' if staff_labels else "",
        )
        # Include an attachment preview (images sent as raw bytes, text
        # truncated) so the guard can SEE what the attachment is about
        # before classifying — instead of only knowing "there's a file"
        # without knowing whether it's actually within the legal scope
        # (see GUARD_PROMPT_TEMPLATE, the LEGAL section mentions this).
        contents = build_multimodal_contents(
            guard_prompt, attachments, text_char_limit=ATTACHMENT_PREVIEW_CHARS
        )
        wait_seconds = self.settings.guard_initial_retry_seconds

        for attempt in range(1, self.settings.guard_max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        model_selection_config=self._model_selection_config(),
                        temperature=0,
                        response_mime_type="application/json",
                        # The model has thinking on by default if
                        # thinking_config is left unset, and those hidden
                        # reasoning tokens also count against
                        # max_output_tokens — without an explicit cap,
                        # there's a risk of the JSON getting cut off mid-way
                        # (thinking eating the whole budget) -> json.loads()
                        # fails -> a valid question wrongly fails closed as
                        # SERVICE_UNAVAILABLE (this really happened on
                        # another node in the same family — see
                        # generate_title). Set a SMALL budget instead of
                        # fully disabling it (0): keeps the reasoning
                        # benefit for ambiguous questions (LEGAL vs
                        # OUT_OF_SCOPE), while staying small enough relative
                        # to intent_guard_max_output_tokens not to threaten
                        # the JSON.
                        thinking_config=types.ThinkingConfig(
                            thinking_budget=self.settings.intent_guard_thinking_budget
                        ),
                        max_output_tokens=self.settings.intent_guard_max_output_tokens,
                    ),
                )
                self.last_usage = usage_from_response(response.usage_metadata)
                print(
                    f"[intent_guard] model={self.model} "
                    f"model_version={response.model_version}"
                )

                data = json.loads(response.text)
                label = data.get("label", AskIntent.OUT_OF_SCOPE.value)
                is_reformat_only = bool(data.get("is_reformat_only", False))
                is_full_history_summary = is_reformat_only and bool(
                    data.get("is_full_history_summary", False)
                )
                is_greeting = bool(data.get("is_greeting", False))
                language = str(data.get("language") or "Vietnamese")
                question_vi = str(data.get("question_vi") or question)
                # Falls back to question_vi if the model leaves this newer
                # field empty (e.g. an outdated prompt, or the model simply
                # forgot) — safe because question_vi is already a valid
                # retrieval_query on its own (just missing context
                # resolution), not an empty/broken value.
                retrieval_query_vi = str(
                    data.get("retrieval_query_vi") or question_vi
                )

                try:
                    intent = AskIntent(label)
                    if intent == AskIntent.MY_DATA and persona not in STAFF_LABELS:
                        raise ValueError("MY_DATA is not offered to this persona")
                except ValueError:
                    return IntentClassification(
                        intent=AskIntent.OUT_OF_SCOPE,
                        is_reformat_only=False,
                        is_full_history_summary=False,
                        is_greeting=is_greeting,
                        language=language,
                        question_vi=question_vi,
                        retrieval_query_vi=retrieval_query_vi,
                    )

                return IntentClassification(
                    intent=intent,
                    is_reformat_only=is_reformat_only if intent == AskIntent.LEGAL else False,
                    is_full_history_summary=(
                        is_full_history_summary if intent == AskIntent.LEGAL else False
                    ),
                    is_greeting=is_greeting if intent == AskIntent.OUT_OF_SCOPE else False,
                    language=language,
                    question_vi=question_vi,
                    retrieval_query_vi=retrieval_query_vi,
                    wants_web_search=(
                        intent == AskIntent.LEGAL
                        and bool(data.get("wants_web_search", False))
                    ),
                    web_query_vi=(
                        _web_query(data.get("web_query_vi"), retrieval_query_vi)
                        if intent == AskIntent.LEGAL
                        else ""
                    ),
                    practice_area=(
                        self._pick_practice_area(
                            data.get("practice_area"), practice_areas
                        )
                        if intent in (AskIntent.LEGAL, AskIntent.LAWYER)
                        else None
                    ),
                    reformat_answer=_reformat_answer(data.get("reformat_answer")),
                    attachment_kind=_attachment_kind(data, attachments),
                    attachment_sources=_sources(data.get("attachment_sources")),
                    event_request=(
                        _one_of(data.get("event_request"), EVENT_REQUESTS, "none")
                        if intent == AskIntent.LEGAL
                        else "none"
                    ),
                    event_names=_event_names(data.get("event_names")),
                    event_scene=str(data.get("event_scene") or "").strip(),
                    recognized_person=(
                        " ".join(str(data.get("recognized_person") or "").split())
                        if intent == AskIntent.LEGAL and attachments
                        else ""
                    ),
                    image_ref=(
                        _image_ref(data.get("image_ref"), attachments)
                        if intent == AskIntent.LEGAL
                        else 0
                    ),
                )

            except Exception as exc:
                error_text = str(exc)
                should_retry = (
                    "429" in error_text
                    or "RESOURCE_EXHAUSTED" in error_text
                    or "503" in error_text
                    or "UNAVAILABLE" in error_text
                )

                if should_retry and attempt < self.settings.guard_max_retries:
                    print(
                        f"[intent_guard] Gemini classify failed on attempt "
                        f"{attempt}/{self.settings.guard_max_retries}. "
                        f"Retrying after {wait_seconds}s..."
                    )
                    time.sleep(wait_seconds)
                    wait_seconds *= 2
                    continue

                # Fail closed: the guard has lost its ability to classify
                # (quota exhausted, network down, Gemini error...) so
                # there's no longer a way to tell a valid question apart
                # from a subtle unsafe/prompt-injection one — block instead
                # of defaulting to LEGAL. Uses SERVICE_UNAVAILABLE (not
                # OUT_OF_SCOPE) since this is a system error, not a
                # question that's genuinely out of scope — so the user gets
                # the right message.
                print(
                    f"[intent_guard] Gemini classify unavailable after "
                    f"{attempt} attempt(s), failing closed (SERVICE_UNAVAILABLE): {exc}"
                )
                # Gemini just errored/ran out of quota on this very call ->
                # there's no reliable language, and another translation
                # call would fail the same way, so we just keep Vietnamese
                # instead of trying to detect further.
                return IntentClassification(
                    intent=AskIntent.SERVICE_UNAVAILABLE,
                    is_reformat_only=False,
                    is_full_history_summary=False,
                    is_greeting=False,
                    language="Vietnamese",
                    question_vi=question,
                    retrieval_query_vi=question,
                )

        return IntentClassification(
            intent=AskIntent.SERVICE_UNAVAILABLE,
            is_reformat_only=False,
            is_full_history_summary=False,
            is_greeting=False,
            language="Vietnamese",
            question_vi=question,
            retrieval_query_vi=question,
        )


def _reformat_answer(value: object) -> int:
    """IntentClassification.reformat_answer from the model's JSON: a whole
    number >= 0, anything else (missing, negative, text) means the latest
    answer."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 1
    number = int(value)
    return number if number >= 0 and number == value else 1
