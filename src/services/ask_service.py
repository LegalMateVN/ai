import queue
import random
import re
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Iterator, TypedDict

from langgraph.graph import END, START, StateGraph

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider
from src.prompts import load_prompt, load_prompt_dir
from src.schemas.ask import (
    UNSET_THINKING_LEVEL,
    AskIntent,
    AskLink,
    AskResponse,
    AskStatus,
    AttachmentInput,
    BookingDraft,
    ChatRole,
    ChatTurn,
    Citation,
    Persona,
    PracticeAreaOption,
)
from src.schemas.token_usage import TokenUsage
from src.services.amendment_resolver import resolve_amendments
from src.services.attachment_service import AttachmentService, ResolvedAttachment
from src.services.chat_history import (
    CITATION_MARKER_RE,
    SUMMARY_HEADER,
    build_history_text,
    format_turns,
    recent_pairs,
)
from src.services.citation_formatter import CitationFormatter
from src.services.conditions_query_service import ConditionsQueryService
from src.services.image_source_service import ImageSource, ImageSourceService
from src.services.web_query_service import WebQuery, WebQueryService
from src.services.elasticsearch_chunk_store import ElasticsearchChunkStore
from src.services.embedding_service import EmbeddingService
from src.services.generation_service import (
    FALLBACK_ANSWER,
    GENERATION_ERROR_ANSWER_TRANSLATIONS,
    NO_CONTEXT_MARKER,
    ClarifyDecision,
    ClarifyMode,
    GenerationService,
    ThoughtSummary,
)
from src.services.intent_guard_service import IntentClassification, IntentGuardService
from src.services.language_detection import (
    detect_language_name_offline,
    detect_language_offline,
)
from src.services.lawyer_assistant_service import AskingLawyer, LawyerAssistantService
from src.services.platform_guide_service import PlatformGuideService
from src.services.staff_assistant_service import StaffAssistantService
from src.services.staff_data_client import StaffDataClient
from src.services.node_metrics_service import NodeMetricsRecorder
from src.services.reranker_service import RerankerService
from src.services.document_validity import (
    VALIDITY_METADATA_KEYS,
    apply_validity_weights,
    effective_status,
    today_in_vietnam,
    validity_lines,
)
from src.services.search_query import pick_search_query
from src.services.web_search_service import WebResult, WebSearchService

# The fixed sentences below are no longer what the user normally sees:
# each of these turns now gets a GENERATED reply (see
# GenerationService.compose_response_stream / AskService._compose_stream).
# They stay as the reply's fallback when Gemini fails before writing
# anything.
UNSAFE_ANSWER = load_prompt("messages/unsafe_answer.md")

OUT_OF_SCOPE_ANSWER = load_prompt("messages/out_of_scope_answer.md")
# Used instead of OUT_OF_SCOPE_ANSWER when intent_guard flags is_greeting=true
# — the question is just a greeting/small talk, not an actually out-of-scope
# topic, so we reply warmly instead of a hard refusal (see
# AskService._out_of_scope_fallback_node and GUARD_PROMPT_TEMPLATE).
GREETING_ANSWER = load_prompt("messages/greeting_answer.md")
EVENT_NAME_ANSWER = load_prompt("messages/event_name_answer.md")

# Pre-written static translations (hand-written once, NEVER call Gemini at
# runtime) — so the hardcoded-keyword blocking branch in intent_guard
# (_has_injection_keyword) stays fully LLM-independent at every step, while
# still not defaulting to English for every non-Vietnamese language (this
# system serves multiple languages, see GUARD_PROMPT_TEMPLATE). Key is the
# language code langdetect returns (ISO 639-1); any language not in this map
# falls back to the English variants.
#
# A language file may hold several variants separated by a "---" line; the
# keyword-blocked branch picks one at random so a repeated attempt doesn't
# get the exact same sentence (it still never calls an LLM).
def _load_variants(relative_dir: str) -> dict[str, list[str]]:
    return {
        lang: [part.strip() for part in text.split("\n---\n") if part.strip()]
        for lang, text in load_prompt_dir(relative_dir).items()
    }


SECURITY_ANSWER_VARIANTS = _load_variants("messages/security_answer_translations")
SECURITY_ANSWER = SECURITY_ANSWER_VARIANTS["vi"][0]
# The same pre-written replies for staff (fe-be staff-ai-assistant.md): a
# lawyer or an admin isn't called "bạn" nor sent off to find a lawyer, and
# is told what the assistant does for them. Vietnamese and English only;
# any other language gets the English ones.
STAFF_SECURITY_ANSWER_VARIANTS: dict[str, dict[str, list[str]]] = {
    Persona.LAWYER.value: _load_variants("messages/security_answer_lawyer"),
    Persona.ADMIN.value: _load_variants("messages/security_answer_admin"),
}

# Happens exactly when Gemini errors/runs out of quota (guard fails closed),
# so we can't call Gemini again to translate this message (it would just
# fail again) — same static-translation + local langdetect mechanism as
# SECURITY_ANSWER_VARIANTS above (see
# _service_unavailable_fallback_node); no longer defaults to English for
# people asking in another language.
SERVICE_UNAVAILABLE_ANSWER_TRANSLATIONS: dict[str, str] = load_prompt_dir(
    "messages/service_unavailable_translations"
)
# Original English constant — still needed to recognize this sentinel in old
# conversation history (saved before multilingual translations existed) and
# as the fallback value when the language can't be guessed.
SERVICE_UNAVAILABLE_ANSWER = SERVICE_UNAVAILABLE_ANSWER_TRANSLATIONS["en"]

# AskStatus each generated reply kind ends with — also what
# _count_previous_status looks for in the history to know how many times
# the user already got this kind of reply.
# How much of each earlier user message a reformat sees, see
# AskService._reformat_request.
REFORMAT_EARLIER_REQUEST_CHARS = 200

COMPOSED_REPLY_STATUS: dict[str, str] = {
    "unsafe": AskStatus.UNSAFE.value,
    "out_of_scope": AskStatus.OUT_OF_SCOPE.value,
    "greeting": AskStatus.OUT_OF_SCOPE.value,
    "security": AskStatus.PROMPT_INJECTION.value,
    "no_context": AskStatus.NO_CONTEXT.value,
    # Not searched: the case asked about had nothing to find it by
    # (_web_search_node, event_too_vague) and the user is asked for more.
    "event_too_vague": AskStatus.NO_CONTEXT.value,
    # A question back: the next turn answers it (see _clarify_mode).
    "event_name": AskStatus.CLARIFY.value,
}

# Words that usually mean a question leans on an earlier turn. Only a cheap
# guess for _maybe_start_speculative_embed (skip embedding the raw question
# early when it will probably be rewritten) — whether the search query
# really needs the conversation's context is decided by intent_guard (see
# _resolve_retrieval_query).
CONTEXT_DEPENDENT_WORDS = [
    "nó", "điều đó", "vậy còn", "bao nhiêu", "mức phạt này",
    "trường hợp này", "khi đó", "thì sao", "như thế nào",
]

# CITATION_MARKER_RE (imported from chat_history) matches the "[[n]]"
# marker the model inlines right after a sentence/clause that uses
# DOCUMENT n (see rule #3 in GENERATION_SYSTEM_PROMPT). This marker IS
# shown to the user verbatim (unlike the old "Source:" text, it is not
# stripped from the answer) — the FE replaces it with a small clickable
# number that opens the matching document (see Citation.index in
# schemas/ask.py for how n maps to the right citation). It is only removed
# from PAST turns before they go back into a prompt.


# Runs GenerationService.decide_clarify alongside the answer call (see
# AskService._start_clarify_decision). Shared by every request: each
# decision is one short Gemini call.
_CLARIFY_DECISIONS = ThreadPoolExecutor(
    max_workers=16, thread_name_prefix="clarify-decision"
)
# Looks up the law a case in the news is about while the web is searched for
# the case (AskService._case_law).
_CASE_LAW = ThreadPoolExecutor(max_workers=8, thread_name_prefix="case-law")
# How many of the store's articles go with the web results of a case.
CASE_LAW_TOP_K = 2
# How long the answer waits for them once the web has answered.
CASE_LAW_TIMEOUT_SECONDS = 8

# Added to the question when an attachment is asked about and the web had
# nothing either (see _route_web_search): answered from the documents and the
# file, as when nothing else is searched.
ATTACHMENT_ONLY_NOTE = (
    "(Ghi chú cho bạn: đã tìm cả trên web nhưng không có quy định áp dụng được. Hãy trả "
    "lời phần dựa được vào tài liệu và file/ảnh đính kèm, và nói ngắn gọn phần "
    "nào chưa có căn cứ pháp luật, nên hỏi luật sư. Chỉ dùng mã không có dữ liệu "
    "khi file/ảnh đính kèm cũng hoàn toàn không liên quan tới câu hỏi.)"
)
# The same, for a public case in the attachment (_event_request): what the
# picture says may be made up. Told as the situation, in the answer's own
# words: a canned line ("Hệ thống...") reads like a machine.
EVENT_UNVERIFIED_NOTE = (
    "(Ghi chú cho bạn: đã tìm trên web nhưng không có nguồn nào nói về vụ việc "
    "này. Mở đầu bằng việc nói, bằng lời tự nhiên, rằng chưa thấy nguồn nào xác "
    "nhận, nên thông tin trong ảnh/tệp có thể sai hoặc cũ. Sau đó chỉ nêu ảnh/tệp "
    "VIẾT gì, mỗi ý đều gắn với \"ảnh ghi\", không viết như sự việc đã xảy ra "
    "(không viết \"đã bị khởi tố\", \"đã chiếm đoạt\"). Không nêu tên nạn nhân, "
    "người dưới 18 tuổi, nhân chứng, người thân. Khuyên đối chiếu báo chính thống "
    "hoặc cơ quan chức năng. Không nói về \"hệ thống\" hay cách tìm kiếm. Lịch sử "
    "đã tả ảnh hay đã có lời báo này thì không nhắc lại: chỉ nói điều mới.)"
)
# The same when the case was not looked up at all: a picture the guard took for
# a private paper, or web search being off.
EVENT_UNSEARCHED_NOTE = (
    "(Ghi chú cho bạn: lượt này không tra cứu vụ việc trên web. Nói, bằng lời tự "
    "nhiên, rằng thông tin trong ảnh/tệp chưa được kiểm chứng, có thể sai hoặc cũ. "
    "Chỉ nêu ảnh/tệp VIẾT gì, mỗi ý đều gắn với \"ảnh ghi\", không viết như sự việc "
    "đã xảy ra (không viết \"đã bị khởi tố\", \"đã chiếm đoạt\"). Không nêu tên nạn "
    "nhân, người dưới 18 tuổi, nhân chứng, người thân. Khuyên đối chiếu báo chính "
    "thống hoặc cơ quan chức năng. Không nói về \"hệ thống\" hay cách tìm kiếm. "
    "Lịch sử đã tả ảnh hay đã có lời báo này thì không nhắc lại: chỉ nói điều mới.)"
)

# Added to the question when the guard recognised a public figure in a photo
# that names nobody (recognized_person): said as recognised, so a wrong guess
# can be corrected, and never as read off a badge or a sign.
RECOGNIZED_NOTE = (
    "(Ghi chú cho bạn: ảnh không ghi tên, nhưng người trong ảnh được nhận ra là "
    "{name}, người đã được báo chí nêu tên trong một vụ việc công khai. Mở đầu "
    "bằng một câu tự nhiên kiểu \"Người trong ảnh có vẻ là {name}\" rồi trả lời "
    "về vụ việc. Không nói tên này đọc được từ chữ, thẻ hay biển trong ảnh, và "
    "không tả khuôn mặt. Không nêu tên người khác trong ảnh.)"
)

# Added to the question when the photo was found on news or state pages
# (_image_sources): the case comes from those papers, and the answer says so
# instead of claiming to know the face.
IMAGE_SOURCE_NOTE = (
    "(Ghi chú cho bạn: ảnh không ghi tên, nhưng ảnh này đã được đăng trên các "
    "trang sau (tên trang: tiêu đề bài):\n{sources}\nMở đầu bằng một câu tự "
    "nhiên rằng ảnh này từng được đăng trên báo nào, trong bài về vụ việc gì. "
    "Nếu nêu tên người trong ảnh thì chỉ theo tiêu đề bài báo và nói \"có vẻ "
    "là\", không nói là nhận ra khuôn mặt, không tả khuôn mặt. Không nêu tên "
    "nạn nhân, người bị hại, nhân chứng, người dưới 18 tuổi, người thân.)"
)


def _same_name(a: str, b: str) -> bool:
    from src.services.web_query_service import _plain

    a, b = _plain(a), _plain(b)
    return bool(a and b) and (a in b or b in a)


def _source_lines(sources) -> str:
    return "\n".join(f"- {s.site}: {s.title}" for s in sources)


# What is missing to search, by WebQuery.need: told to the answer
# (EVENT_TOO_VAGUE_NOTE) and to the event_too_vague reply.
WEB_NEED = {
    "ai": (
        "chưa rõ người được nhắc là ai: người đã được báo chí nêu tên trong một vụ "
        "việc, hay người nhà, người quen của người dùng"
    ),
    "chi_tiet": (
        "chưa đủ chi tiết để xác định đúng vụ việc (tên vụ hoặc tổ chức, nơi xảy "
        "ra, loại sự việc hay tội danh, năm)"
    ),
    "": (
        "chưa đủ chi tiết để xác định đúng vụ việc mà không gửi đi tên người (tên "
        "vụ hoặc tổ chức, nơi xảy ra, loại sự việc hay tội danh, năm)"
    ),
}
# Added to EVENT_UNSEARCHED_NOTE when nothing could be searched without what
# may not leave (WebQuery.sendable): the user is asked for what is missing.
EVENT_TOO_VAGUE_NOTE = (
    "(Chưa tìm vì {need}. Cuối câu trả lời, hỏi người dùng đúng điều đó một cách "
    "tự nhiên; không hỏi lại điều lịch sử cho thấy đã hỏi, và không hỏi điều người "
    "dùng đã nói là không biết.)"
)

# Translating thought-summary headings for the stream's status line (see
# ThoughtStatuses): off the answer's path, so a slow translation never
# holds back the answer's text.
_THOUGHT_TRANSLATIONS = ThreadPoolExecutor(
    max_workers=16, thread_name_prefix="thought-status"
)


def _article_key(source: dict) -> tuple:
    """Which article a search hit belongs to (a clause- or point-level
    chunk counts as its article): (document, article) when the metadata
    has them, else the chunk itself."""
    metadata = source.get("metadata") or {}
    article = metadata.get("parent_id") or metadata.get("article")
    if article:
        return (metadata.get("document_id"), str(article))
    return ("chunk", source.get("chunk_id") or source.get("content", "")[:200])


def _citation_label(citation: Citation) -> str:
    """A source's label for the clarify decision's log: Citation.text,
    the document and article (_build_reference) or the web page and site
    (_build_web_reference). state["citations"] only ever holds Citation."""
    return citation.text


# Fixed progress lines for /ask/stream's "status" events, in the asker's
# language (known once intent_guard ran): Vietnamese, else English.
STATUS_TEXTS = {
    "lawyers": ("Đang tìm luật sư...", "Looking for lawyers..."),
    "platform_data": ("Đang xem số liệu nền tảng...", "Checking platform figures..."),
    "my_data": ("Đang xem dữ liệu của bạn...", "Checking your data..."),
    "retrieve": ("Đang tra cứu văn bản pháp luật...", "Searching legal documents..."),
    "analyze": ("Đang phân tích tài liệu...", "Analyzing the documents..."),
    "web": ("Đang tìm kiếm trên web...", "Searching the web..."),
}


def status_text(key: str, language: str | None) -> str:
    vi, en = STATUS_TEXTS[key]
    return vi if (language or "Vietnamese") == "Vietnamese" else en


def thought_heading(thought: str, max_chars: int = 90) -> str:
    """The one line of a thought summary shown next to the spinner: its
    bold heading ("**Xem Điều 134**\n\n..."), else its first line, cut to
    max_chars."""
    text = thought.strip()
    match = re.match(r"\*\*(.+?)\*\*", text)
    line = match.group(1) if match else text.split("\n", 1)[0]
    line = line.strip().strip("*").strip()
    if len(line) > max_chars:
        line = line[: max_chars - 1].rstrip() + "…"
    return line


class ThoughtStatuses:
    """Turns the answer model's thought summaries into status lines in the
    answer's language without ever waiting on a translation: one runs at a
    time on _THOUGHT_TRANSLATIONS, and while it runs only the newest
    heading waits for the next turn (older ones are stale by then). A
    finished translation is handed out the next time the stream yields
    anything. English needs no translation."""

    def __init__(self, generator, language: str):
        self.generator = generator
        self.language = language
        self.running: Future | None = None
        self.waiting: str | None = None
        self.stopped = False

    def add(self, thought: str) -> None:
        heading = thought_heading(thought)
        if not heading or self.stopped:
            return
        if self.language == "English":
            self.waiting = heading
        elif self.running is None:
            self.running = _THOUGHT_TRANSLATIONS.submit(
                self.generator.translate_status, heading, self.language
            )
        else:
            self.waiting = heading

    def ready(self) -> str | None:
        if self.stopped:
            return None
        if self.language == "English":
            heading, self.waiting = self.waiting, None
            return heading
        if self.running is None or not self.running.done():
            return None
        try:
            translated = self.running.result()
        except Exception:
            translated = None
        self.running = None
        if self.waiting is not None:
            heading, self.waiting = self.waiting, None
            self.add(heading)
        return translated

    def stop(self) -> None:
        self.stopped = True
        self.waiting = None


class RAGState(TypedDict, total=False):
    # Internal id used to tie together metrics rows (see
    # NodeMetricsRecorder) belonging to the same question-answer turn —
    # NOT business data, unrelated to the chat session id at the API layer.
    request_id: str
    question: str
    history: list[ChatTurn]
    # Rolling summary of the older turns sent by the backend (see
    # AskRequest.history_summary) — None when there is none yet.
    history_summary: str | None
    # Summary + recent pairs, as most prompts see the conversation (see
    # AskService._format_history).
    history_text: str
    # The smaller view intent_guard gets (see _format_guard_history).
    guard_history_text: str
    # Target word count for the answer (set from the admin-chosen length
    # preset — see ThinkingLevel.targetWords on the backend) plus the SAFE
    # TOTAL token ceiling for one Gemini turn in _generate_node
    # (thinking_config is always AUTOMATIC — thinking_budget=-1, no separate
    # cap enforced anymore, see GenerationService.generate_answer). NestJS
    # resolves this itself from the ThinkingLevels table (admin CRUD) and
    # sends it straight down; the AI service no longer knows about any
    # "level" concept. Doesn't affect the other, smaller Gemini calls
    # (intent_guard, rewrite, title...).
    target_words: int
    max_output_tokens: int
    # Answer style — a FIXED enum (see
    # GenerationService.STYLE_PROMPT_FRAGMENTS), NOT free text.
    style_key: str | None
    # Gemini's own thinking level for the answer call (minimal/low/medium/
    # high), from the ThinkingLevel row; None = automatic thinking.
    thinking_level: str | None
    # File/image attachments for the CURRENT question, bytes already
    # downloaded from Minio and text already extracted (see
    # AttachmentService.resolve). Used directly by _generate_node (the
    # image itself, sent to Gemini). _intent_guard_node also sees it (to
    # classify LEGAL/UNSAFE/... and to fold image-derived legal keywords
    # into retrieval_query_vi, see guard.md) — but _retrieve_node itself
    # (the embedding/BM25 search) never looks at the raw attachment, only
    # at the text retrieval_query_vi that intent_guard already produced.
    attachments: list[ResolvedAttachment]
    intent_status: str
    is_reformat_only: bool
    # True when is_reformat_only=True and the request is to summarize the
    # WHOLE conversation rather than just reformat the last answer — see
    # IntentClassification.is_full_history_summary and
    # AskService._build_full_history_reference.
    is_full_history_summary: bool
    # Which earlier answer a single-answer reformat re-presents — see
    # IntentClassification.reformat_answer and _reformat_source_turn.
    reformat_answer: int
    # True when intent_status=OUT_OF_SCOPE and the question is just a
    # greeting/small talk — see IntentClassification.is_greeting and
    # AskService._out_of_scope_fallback_node.
    is_greeting: bool
    # Name of the question's language, detected in intent_guard — used to
    # generate the answer + title in the same language the user typed in.
    language: str
    # Vietnamese translation of the question — used for retrieval
    # (embedding/BM25/context rewrite) since the whole legal corpus is in
    # Vietnamese.
    question_vi: str
    # question_vi with context ALREADY RESOLVED, computed by intent_guard in
    # the SAME Gemini call as classification (see IntentGuardService,
    # guard.md) — used instead of the old separate generator.rewrite_query
    # call when the question depends on conversation context (see
    # _resolve_retrieval_query).
    retrieval_query_vi: str
    # Practice areas intent_guard may tag the question with (sent by
    # NestJS, see AskRequest.practice_areas) and the slug it picked — see
    # IntentClassification.practice_area. Returned with every response so
    # the backend can suggest lawyers on no_context.
    practice_areas: list[PracticeAreaOption]
    practice_area: str | None
    # Slugs of the lawyers a lawyer_lookup answer names and the booking it
    # pre-filled — see LawyerAnswer.lawyers / LawyerAnswer.booking.
    lawyers: list[str]
    booking: BookingDraft | None
    # See IntentClassification.wants_web_search / web_query_vi.
    wants_web_search: bool
    web_query_vi: str
    # See IntentClassification.event_* and _event_request: "search" looks the
    # case in the attachment up on the web, "ask_name" asks what it is called,
    # "unverified" does neither but tells nothing in it as fact.
    event_request: str
    event_names: tuple[tuple[str, str], ...]
    event_scene: str
    # A public figure the guard recognised in the photo (guard.md
    # "recognized_person"): searched by name, and named in the answer as
    # recognised, not as read off the picture.
    recognized_person: str
    # News and state pages that published the photo, when nothing in it
    # names anyone (_image_sources): what the case is, by the papers' own
    # titles, never by the face.
    image_sources: tuple[ImageSource, ...]
    # WebQueryService's reading, when the web is searched: "tra_tin" (news
    # of a case not the user's) or "xu_ly", and what to ask the user for
    # when nothing could be searched ("ai", "chi_tiet" or "").
    query_purpose: str
    web_need: str
    # Nothing was searched: nothing to find the case by that may leave.
    event_too_vague: bool
    # Who asks and, for a lawyer, the data token their own data is read
    # with (AskRequest.persona / data_token), and the pages a staff_data
    # answer links to — see StaffAssistantService.
    persona: str
    data_token: str | None
    # AskRequest.asker_name — see asker_context.asker_block.
    asker_name: str | None
    links: list[AskLink]
    retrieval_query: str
    # True once _web_search_node ran for this turn — the citations and
    # reference_text then hold web results, and a NO_CONTEXT answer from
    # generate_web ends the turn instead of searching again.
    web_searched: bool
    # The web search found something (attachments keep their citations
    # when it did not).
    web_found: bool
    reference_text: str
    citations: list[Citation]
    answer: str
    status: str
    token_usage: TokenUsage


class AskService:
    """LangGraph RAG workflow for legal Q&A.

    START -> intent_guard -> (retrieve | lawyer_lookup | platform_guide
    | safety_fallback | out_of_scope_fallback | security_fallback) -> retrieve branches further
    into (generate | fallback) -> END.
    """

    def __init__(
        self,
        provider: GeminiProvider | None = None,
        model: str | None = None,
    ) -> None:
        self.settings = get_settings()
        # Do NOT pass `model` down to guard anymore — guard uses its own
        # model (settings.intent_guard_model, faster than the main answer
        # model) unless there's a clear need to override later. Still pass
        # `provider` (ai_studio/vertex_ai) — that's an
        # infrastructure/auth choice, not a QUALITY choice like model, so we
        # keep it in sync with the rest of the request. See
        # latency-optimization-notes.md.
        self.guard = IntentGuardService(provider)
        # EmbeddingService doesn't take a model — it always uses its own
        # dedicated embedding model (settings.embedding_model, e.g.
        # "gemini-embedding-001"), unrelated to the ANSWER model the admin
        # picks for AI Studio/Vertex AI.
        self.embedder = EmbeddingService(provider)
        # The conditions search (_maybe_start_conditions_search) runs on
        # its own thread with its own embedder.
        self.conditions_query = ConditionsQueryService(provider)
        # Writes the web query when the turn has a file or a person's name
        # (_web_search_node).
        self.web_query = WebQueryService(provider)
        # Where a news photo was published (_image_sources).
        self.image_sources = ImageSourceService()
        self.conditions_embedder = EmbeddingService(provider)
        self._conditions_search = None
        self.generator = GenerationService(provider, model)
        # Questions about the platform's lawyers (AskIntent.LAWYER) — same
        # admin-chosen model as the legal answers.
        self.lawyer_assistant = LawyerAssistantService(provider, model)
        # How to use LegalMateVN (AskIntent.GUIDE) — answered from the
        # hand-written guide, same model.
        self.platform_guide = PlatformGuideService(provider, model)
        # A lawyer's question about their own data (AskIntent.MY_DATA) —
        # same model, tools over fe-be's /assistant-data routes.
        self.staff_assistant = StaffAssistantService(provider, model)
        self.attachment_service = AttachmentService()
        self.es_store = ElasticsearchChunkStore()
        # Fallback source when the document store has nothing that answers
        # a LEGAL question — see _web_search_node.
        self.web_search = WebSearchService()
        self.reranker = RerankerService()
        self.citation_formatter = CitationFormatter()
        self.metrics = NodeMetricsRecorder(
            self.settings.node_metrics_log_path,
            enabled=self.settings.node_metrics_enabled,
            max_bytes=self.settings.node_metrics_max_bytes,
            backup_count=self.settings.node_metrics_backup_count,
        )
        # "Speculative" embed result, run in parallel with intent_guard —
        # see _maybe_start_speculative_embed/_consume_speculative_embed.
        # AskService is created FRESH per request (see src/api/ask.py), so
        # using self to hold one in-flight result is safe, no cross-request
        # bleed.
        self._speculative_embed: dict | None = None
        self.app = self._build_graph()

    def _answer_limits(
        self, thinking_level: str | None, max_output_tokens: int
    ) -> tuple[str | None, int]:
        """The turn's thinking level (None = automatic, the admin's choice)
        and token cap. A request that names no level gets the default one,
        with room for it; one that does is taken as it is."""
        if thinking_level != UNSET_THINKING_LEVEL:
            return thinking_level, max_output_tokens
        level = self.settings.answer_default_thinking_level or None
        if level is None:
            return None, max_output_tokens
        return level, max(
            max_output_tokens, self.settings.answer_default_min_output_tokens
        )

    def ask(
        self,
        question: str,
        history: list[ChatTurn],
        target_words: int = 300,
        max_output_tokens: int = 2048,
        style_key: str | None = None,
        attachments: list[AttachmentInput] | None = None,
        practice_areas: list[PracticeAreaOption] | None = None,
        history_summary: str | None = None,
        persona: Persona = Persona.CLIENT,
        data_token: str | None = None,
        thinking_level: str | None = UNSET_THINKING_LEVEL,
        asker_name: str | None = None,
    ) -> AskResponse:
        thinking_level, max_output_tokens = self._answer_limits(
            thinking_level, max_output_tokens
        )
        request_id = uuid.uuid4().hex
        history_text = self._format_history(history, history_summary)
        # Start embedding early, BEFORE resolving attachments — runs in the
        # background in parallel with intent_guard_node (which runs right
        # after, inside self.app.invoke) and with reading/OCR-ing
        # attachments if any. See _maybe_start_speculative_embed.
        self._maybe_start_speculative_embed(question, history_text)
        self._maybe_start_conditions_search(question, history_text)

        initial_state: RAGState = {
            "request_id": request_id,
            "question": question,
            "history": history,
            "history_summary": history_summary,
            "history_text": history_text,
            "guard_history_text": self._format_guard_history(
                history, history_summary
            ),
            "target_words": target_words,
            "max_output_tokens": max_output_tokens,
            "style_key": style_key,
            "practice_areas": practice_areas or [],
            "persona": persona.value,
            "data_token": data_token,
            "asker_name": asker_name,
            "thinking_level": thinking_level,
            # Resolve ONCE here (download bytes from Minio + parse), not as
            # a separate node in the graph — it only ever runs once per
            # request, so there's no need for an extra node/edge just for
            # this. Merged with attachments carried over from earlier turns
            # in this session — see _resolve_attachments.
            "attachments": self._resolve_attachments(
                self._merge_attachments(attachments, history), attachments
            ),
        }

        final_state = self.app.invoke(initial_state)

        return AskResponse(
            answer=final_state["answer"],
            citations=final_state.get("citations", []),
            status=AskStatus(final_state["status"]),
            token_usage=final_state.get("token_usage", TokenUsage()),
            language=final_state.get("language") or "English",
            practice_area=final_state.get("practice_area"),
            lawyers=final_state.get("lawyers", []),
            booking=final_state.get("booking"),
            links=final_state.get("links", []),
            request_id=request_id,
        )

    def ask_stream(
        self,
        question: str,
        history: list[ChatTurn],
        target_words: int = 300,
        max_output_tokens: int = 2048,
        style_key: str | None = None,
        attachments: list[AttachmentInput] | None = None,
        practice_areas: list[PracticeAreaOption] | None = None,
        history_summary: str | None = None,
        persona: Persona = Persona.CLIENT,
        data_token: str | None = None,
        thinking_level: str | None = UNSET_THINKING_LEVEL,
        asker_name: str | None = None,
    ) -> Iterator[dict]:
        """Streaming variant of ask() — see _ask_stream_events for the
        events. Adds this turn's request_id to the "done" event, whichever
        branch produced it, so the backend can store it with the answer
        (looked up later in node_metrics.jsonl from a 👍/👎).
        """
        request_id = uuid.uuid4().hex
        for event in self._ask_stream_events(
            request_id,
            question,
            history,
            target_words,
            max_output_tokens,
            style_key,
            attachments,
            practice_areas,
            history_summary,
            persona,
            data_token,
            thinking_level,
            asker_name,
        ):
            if event.get("type") == "done":
                event = {**event, "request_id": request_id}
            yield event

    def _ask_stream_events(
        self,
        request_id: str,
        question: str,
        history: list[ChatTurn],
        target_words: int = 300,
        max_output_tokens: int = 2048,
        style_key: str | None = None,
        attachments: list[AttachmentInput] | None = None,
        practice_areas: list[PracticeAreaOption] | None = None,
        history_summary: str | None = None,
        persona: Persona = Persona.CLIENT,
        data_token: str | None = None,
        thinking_level: str | None = UNSET_THINKING_LEVEL,
        asker_name: str | None = None,
    ) -> Iterator[dict]:
        """Streaming variant of ask(): reuses the exact same graph node
        methods (instead of going through StateGraph.invoke, which blocks
        until the whole graph finishes) so it can yield answer tokens as
        soon as Gemini produces them.

        Yields event dicts:
        - {"type": "chunk", "text": "..."}: each piece of answer text
          (already includes any "[[n]]" markers the model inlined verbatim).
        - {"type": "citations", "citations": [...]}: sent once, AFTER the
          answer has finished streaming — only then do we know exactly
          which citation(s) the model actually used via the "[[n]]"
          marker(s) that appear in the answer.
        - {"type": "status", "text": "..."}: a processing-progress update,
          currently only fired once BEFORE reading attachments (if any) —
          that step can be slow (OCR-ing a scanned PDF), so we signal ahead
          of time to keep the FE from showing a blank screen while it
          waits; no other business meaning.
        - {"type": "done", "status": "..."}: last event, with the status
          (plus token_usage, language and practice_area — see
          IntentClassification.practice_area — and, after a lawyer_lookup,
          the named lawyers' slugs in "lawyers" and the pre-filled booking,
          if any, in "booking").
        """
        thinking_level, max_output_tokens = self._answer_limits(
            thinking_level, max_output_tokens
        )
        history_text = self._format_history(history, history_summary)
        # See the matching comment in ask() — same reason, start embedding
        # early before the attachment read/resolve step below.
        self._maybe_start_speculative_embed(question, history_text)
        self._maybe_start_conditions_search(question, history_text)

        state: RAGState = {
            "request_id": request_id,
            "question": question,
            "history": history,
            "history_summary": history_summary,
            "history_text": history_text,
            "guard_history_text": self._format_guard_history(
                history, history_summary
            ),
            "target_words": target_words,
            "max_output_tokens": max_output_tokens,
            "style_key": style_key,
            "practice_areas": practice_areas or [],
            "persona": persona.value,
            "data_token": data_token,
            "asker_name": asker_name,
            "thinking_level": thinking_level,
        }

        # Merged with attachments carried over from earlier turns in this
        # session — see _merge_attachments.
        merged_attachments = self._merge_attachments(attachments, history)
        # Only show "reading attachment" when resolve() below will actually
        # do slow work (download from Minio + parse/OCR) — a text/PDF/DOCX
        # attachment carried over from an earlier turn already has
        # resolved_text cached (see AttachmentInput.resolved_text /
        # AttachmentService.resolve_one's early-return) and resolves near
        # instantly, so showing this status for it would be misleading (a
        # spinner promising work that isn't happening). Images always need
        # a fresh download — resolved_text never applies to them.
        needs_slow_read = any(
            attachment.mime_type.startswith("image/")
            or attachment.resolved_text is None
            for attachment in merged_attachments
        )
        if needs_slow_read:
            yield {"type": "status", "text": "Đang đọc tệp đính kèm..."}
        state["attachments"] = self._resolve_attachments(
            merged_attachments, attachments
        )

        state.update(self._intent_guard_node(state))
        intent_route = self._route_intent(state)

        if intent_route == "tim_tren_web":
            yield from self._stream_web_path(state)
            return

        if intent_route not in ("hop_le", "dinh_dang_lai"):
            if intent_route == "luat_su":
                # The tool round trips take a few seconds before any text
                # exists — same placeholder idea as reading attachments.
                yield {
                    "type": "status",
                    "text": status_text("lawyers", state.get("language")),
                }
            if intent_route == "du_lieu_cua_toi":
                yield {
                    "type": "status",
                    "text": status_text(
                        "platform_data"
                        if state.get("persona") == Persona.ADMIN.value
                        else "my_data",
                        state.get("language"),
                    ),
                }
            plan = self._composed_reply_plan(state, intent_route)
            if plan is not None:
                yield from self._stream_composed_reply(state, intent_route, *plan)
                return

            fallback_node = {
                "luat_su": self._lawyer_lookup_node,
                "huong_dan": self._platform_guide_node,
                "du_lieu_cua_toi": self._staff_data_node,
                "khong_an_toan": self._safety_fallback_node,
                "ngoai_pham_vi": self._out_of_scope_fallback_node,
                "tan_cong_he_thong": self._security_fallback_node,
                "loi_he_thong": self._service_unavailable_fallback_node,
            }[intent_route]
            result = fallback_node(state)

            yield {"type": "citations", "citations": []}
            yield {"type": "chunk", "text": result["answer"]}
            yield {
                "type": "done",
                "status": result["status"],
                "token_usage": result["token_usage"].model_dump(),
                "language": state.get("language") or "English",
                "practice_area": state.get("practice_area"),
                "lawyers": result.get("lawyers", []),
                "booking": (
                    result["booking"].model_dump() if result.get("booking") else None
                ),
                "links": [link.model_dump() for link in result.get("links", [])],
            }
            return

        if intent_route == "dinh_dang_lai":
            # The streaming path doesn't call _reformat_node directly (it
            # needs to yield each chunk as soon as Gemini produces it), so
            # we log it separately here to match the node name used by the
            # non-streaming ask() path (which does go through the real
            # graph).
            with self._timed_node(state, "reformat"):
                self._log_node("reformat")
                history = state.get("history", [])

                if state.get("is_full_history_summary"):
                    # See the matching branch in _reformat_node (the
                    # non-streaming path) for why this needs its own
                    # transcript/reference building instead of just
                    # reformatting the single last answer.
                    transcript = self._format_full_transcript(
                        history, state.get("history_summary")
                    )
                    reference_text, reference_citations = (
                        self._build_full_history_reference(history)
                    )
                    stream = self.generator.summarize_conversation_stream(
                        state["question"], transcript, reference_text
                    )
                else:
                    source = self._reformat_source_turn(
                        history, state.get("reformat_answer", 1)
                    )
                    reference_citations = source.citations if source else []
                    stream = self.generator.reformat_answer_stream(
                        self._reformat_request(state),
                        source.content if source else "",
                    )

                full_answer = ""
                for text_chunk in stream:
                    full_answer += text_chunk
                    yield {"type": "chunk", "text": text_chunk}

                status = (
                    AskStatus.ERROR.value
                    if self._is_generation_error(full_answer)
                    else AskStatus.ANSWERED.value
                )
                total_usage = (
                    state.get("token_usage", TokenUsage()) + self.generator.last_usage
                )
                # No new document lookup on this turn, but the answer still
                # carries "[[n]]" markers pointing at reference_citations —
                # filter down to whichever markers actually survived.
                # Without this, the FE showed those markers as plain grey
                # numbers, not clickable (no citation for the FE to open).
                used_citations = self._filter_used_citations(
                    full_answer, reference_citations
                )
                yield {
                    "type": "citations",
                    "citations": [c.model_dump() for c in used_citations],
                }
                yield {
                    "type": "done",
                    "status": status,
                    "token_usage": total_usage.model_dump(),
                    "language": state.get("language") or "English",
                    "practice_area": state.get("practice_area"),
                }
            return

        yield {"type": "status", "text": status_text("retrieve", state.get("language"))}
        state.update(self._retrieve_node(state))
        retrieval_route = self._route_retrieval(state)

        if retrieval_route != "co_du_lieu":
            yield from self._stream_web_path(state)
            return

        yield from self._stream_generate(state)

    def _stream_generate(self, state: RAGState, web: bool = False) -> Iterator[dict]:
        """Streams the main answer from state["reference_text"] — the
        document store's chunks, or web results when web=True (see
        _stream_web_path). Doesn't call _generate_node directly since it
        needs to yield each chunk as it's produced, so it's logged
        separately here (same idea as the "reformat" branch in ask_stream).
        """
        # Same idea as the "reformat" branch above: doesn't call
        # _generate_node directly since it needs to yield each chunk as
        # it's produced, so it's logged separately here.
        decision = self._start_clarify_decision(state)
        # Filled by _hold_for_clarify_decision: the decision once known, and
        # the question when the turn asks it instead of answering.
        clarify_outcome: dict = {}
        node_name = "generate_web" if web else "generate"
        switch_to_web = False
        with self._timed_node(state, node_name) as metrics:
            self._log_node(node_name)
            language = state.get("language", "Vietnamese")
            stream_started = time.perf_counter()
            yield {"type": "status", "text": status_text("analyze", language)}

            full_answer = ""  # the ORIGINAL text the model wrote, markers
            # "[[n]]" included as-is — used to filter citations at the end.
            # The marker does NOT need to be hidden from the client (unlike
            # the old "Source:" text) since the FE replaces it with a
            # clickable number while rendering, so there's only one thing
            # left to buffer for: "peeking" at least len(NO_CONTEXT_MARKER)
            # characters ahead before forwarding to the client — if we
            # forwarded every raw chunk immediately, a "no data" answer
            # would flash the marker on screen before we get a chance to
            # notice and strip it.
            checked_marker = False
            is_no_context = False
            # True if the model already wrote a real answer and THEN still
            # appended "{NO_CONTEXT_MARKER}" somewhere afterward (violates
            # rule #1 — the marker is only valid as the ENTIRE answer, see
            # _strip_stray_no_context_marker) — this really happened with a
            # question summarizing an attachment when the looked-up
            # documents were unrelated. Once detected, we stop forwarding
            # chunks to the client (the rest is just a boilerplate apology,
            # nothing worth keeping).
            stray_marker_cut = False
            display_buffer = ""

            answer_stream = self._hold_for_clarify_decision(
                self.generator.generate_answer_stream(
                    self._question_for_answer(state, web),
                    state["history_text"],
                    state["reference_text"],
                    language,
                    state["target_words"],
                    state["max_output_tokens"],
                    state.get("style_key"),
                    state.get("attachments"),
                    web=web,
                    clarify_mode=self._clarify_mode(state),
                    thinking_level=state.get("thinking_level"),
                ),
                decision,
                clarify_outcome,
            )
            thought_statuses = ThoughtStatuses(self.generator, language)
            for text_chunk in answer_stream:
                if isinstance(text_chunk, ThoughtSummary):
                    thought_statuses.add(text_chunk)
                    status = thought_statuses.ready()
                    if status:
                        yield {"type": "status", "text": status}
                    continue
                # The answer has started: its text replaces the status
                # line, so translations still on the way are dropped.
                thought_statuses.stop()
                if "first_chunk_ms" not in metrics:
                    # Time from the call to the first text shown: almost
                    # all of it is the model thinking (the clarify decision
                    # runs meanwhile, and only adds to this when it takes
                    # longer than that).
                    metrics["first_chunk_ms"] = (
                        time.perf_counter() - stream_started
                    ) * 1000
                full_answer += text_chunk
                display_buffer += text_chunk

                if not checked_marker:
                    if len(display_buffer) < len(NO_CONTEXT_MARKER):
                        continue
                    checked_marker = True
                    if display_buffer.startswith(NO_CONTEXT_MARKER):
                        is_no_context = True
                        if not web and not state.get("web_searched"):
                            # The documents found don't answer the
                            # question — nothing has been shown yet, so
                            # stop here and answer from the web instead,
                            # or (web search off / nothing found) give
                            # the generated "no data" reply, see
                            # _route_after_generate.
                            switch_to_web = True
                            close = getattr(answer_stream, "close", None)
                            if close is not None:
                                close()
                            break
                        display_buffer = display_buffer[
                            len(NO_CONTEXT_MARKER) :
                        ].lstrip()

                if checked_marker and not is_no_context:
                    if stray_marker_cut:
                        display_buffer = ""
                        continue
                    marker_idx = display_buffer.find(NO_CONTEXT_MARKER)
                    if marker_idx != -1:
                        safe_part = display_buffer[:marker_idx].rstrip()
                        if safe_part:
                            yield {"type": "chunk", "text": safe_part}
                        stray_marker_cut = True
                        display_buffer = ""
                        continue
                    # Hold back a tail that COULD be the start of a marker
                    # split across two consecutive chunks from Gemini —
                    # only forward the part that's definitely safe, not the
                    # whole display_buffer.
                    holdback = len(NO_CONTEXT_MARKER) - 1
                    if len(display_buffer) > holdback:
                        yield {"type": "chunk", "text": display_buffer[:-holdback]}
                        display_buffer = display_buffer[-holdback:]
                    continue

                if display_buffer:
                    yield {"type": "chunk", "text": display_buffer}
                    display_buffer = ""

            if "answer_first_chunk_ms" in clarify_outcome:
                metrics["answer_first_chunk_ms"] = clarify_outcome["answer_first_chunk_ms"]
            settled = clarify_outcome.get("decision")
            if settled is not None:
                metrics["clarify_decision_ms"] = round(settled.elapsed_ms)
                state["token_usage"] = (
                    state.get("token_usage", TokenUsage()) + settled.usage
                )
            if clarify_outcome.get("question"):
                # Asked instead of answering: the answer call was dropped
                # before any of it was shown.
                metrics["clarified"] = True
                self._log_node("clarify")
                yield {"type": "chunk", "text": clarify_outcome["question"]}
                yield {"type": "citations", "citations": []}
                yield {
                    "type": "done",
                    "status": AskStatus.CLARIFY.value,
                    "token_usage": state.get("token_usage", TokenUsage()).model_dump(),
                    "language": state.get("language") or "English",
                    "practice_area": state.get("practice_area"),
                }
                return
            if not switch_to_web:
                # The stream was read to the end, so usage and
                # finish_reason are final (a closed stream has neither).
                metrics.update(self._generation_metrics())
            if switch_to_web:
                state["token_usage"] = (
                    state.get("token_usage", TokenUsage()) + self.generator.last_usage
                )
            else:
                yield from self._finish_streamed_answer(
                    state,
                    full_answer,
                    display_buffer,
                    stray_marker_cut,
                )
        if switch_to_web:
            yield from self._stream_web_path(state)

    def _finish_streamed_answer(
        self,
        state: RAGState,
        full_answer: str,
        display_buffer: str,
        stray_marker_cut: bool,
    ) -> Iterator[dict]:
        # Flush whatever's left in the buffer (case: an answer shorter
        # than len(NO_CONTEXT_MARKER) that never went through the
        # forwarding branch above, or a held-back tail that, in the
        # end, wasn't actually a marker) — skipped if already cut due
        # to a stray marker.
        if display_buffer and not stray_marker_cut:
            yield {"type": "chunk", "text": display_buffer}

        # Only know exactly which citations were used once we have
        # full_answer — send the "citations" event exactly once here
        # (not sent early with the top-K before generating, since at
        # that point we don't yet know which document(s) the model
        # actually relied on via the "[[n]]" marker(s)).
        if self._extract_no_context_text(full_answer) is not None:
            status = AskStatus.NO_CONTEXT.value
            used_citations: list[Citation] = []
        elif self._is_generation_error(full_answer):
            status = AskStatus.ERROR.value
            used_citations = []
        else:
            status = AskStatus.ANSWERED.value
            used_citations = self._filter_used_citations(
                full_answer,
                state.get("citations", []),
                bool(state.get("attachments")),
            )
        total_usage = (
            state.get("token_usage", TokenUsage()) + self.generator.last_usage
        )
        yield {
            "type": "citations",
            "citations": [c.model_dump() for c in used_citations],
        }
        yield {
            "type": "done",
            "status": status,
            "token_usage": total_usage.model_dump(),
            "language": state.get("language") or "English",
            "practice_area": state.get("practice_area"),
        }

    def _stream_web_path(self, state: RAGState) -> Iterator[dict]:
        """The stream's side of _web_search_node -> generate_web / fallback:
        search the web, answer from the results, or give the generated
        "no data" reply when the web has nothing either.
        """
        if self.web_search.enabled:
            yield {"type": "status", "text": status_text("web", state.get("language"))}
        state.update(self._web_search_node(state))
        route = self._route_web_search(state)
        if route == "co_ket_qua":
            yield from self._stream_generate(state, web=True)
            return
        if route == "chi_co_tep":
            yield from self._stream_generate(state)
            return
        yield from self._stream_composed_reply(
            state, "khong_co_du_lieu", self._no_result_kind(state), FALLBACK_ANSWER
        )

    def _stream_composed_reply(
        self, state: RAGState, route: str, kind: str, fallback_text: str
    ) -> Iterator[dict]:
        """ask_stream's side of _composed_reply: yields each piece of the
        generated reply as soon as Gemini writes it (the old fixed
        sentences went out as one chunk). Timed under the same node name
        the graph uses for this route.
        """
        node_name = {
            "khong_an_toan": "safety_fallback",
            "ngoai_pham_vi": "out_of_scope_fallback",
            "tan_cong_he_thong": "security_fallback",
            "khong_co_du_lieu": "fallback",
            "hoi_ten_vu_an": "ask_event_name",
        }[route]
        yield {"type": "citations", "citations": []}
        with self._timed_node(state, node_name):
            self._log_node(node_name, kind)
            for text in self._compose_stream(state, kind, fallback_text):
                yield {"type": "chunk", "text": text}
        yield {
            "type": "done",
            "status": COMPOSED_REPLY_STATUS[kind],
            "token_usage": (
                state.get("token_usage", TokenUsage()) + self.generator.last_usage
            ).model_dump(),
            "language": state.get("language") or "English",
            "practice_area": state.get("practice_area"),
            "lawyers": [],
            "booking": None,
            "links": [],
        }

    # --- Graph construction ---------------------------------------------------

    def _build_graph(self):
        workflow = StateGraph(RAGState)

        workflow.add_node("intent_guard", self._intent_guard_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("web_search", self._web_search_node)
        workflow.add_node("generate_web", self._generate_web_node)
        workflow.add_node("reformat", self._reformat_node)
        workflow.add_node("fallback", self._fallback_node)
        workflow.add_node("ask_event_name", self._ask_event_name_node)
        workflow.add_node("lawyer_lookup", self._lawyer_lookup_node)
        workflow.add_node("platform_guide", self._platform_guide_node)
        workflow.add_node("staff_data", self._staff_data_node)
        workflow.add_node("safety_fallback", self._safety_fallback_node)
        workflow.add_node("out_of_scope_fallback", self._out_of_scope_fallback_node)
        workflow.add_node("security_fallback", self._security_fallback_node)
        workflow.add_node(
            "service_unavailable_fallback", self._service_unavailable_fallback_node
        )

        workflow.add_edge(START, "intent_guard")

        workflow.add_conditional_edges(
            "intent_guard",
            self._route_intent,
            {
                "hop_le": "retrieve",
                "dinh_dang_lai": "reformat",
                "tim_tren_web": "web_search",
                "hoi_ten_vu_an": "ask_event_name",
                "luat_su": "lawyer_lookup",
                "huong_dan": "platform_guide",
                "du_lieu_cua_toi": "staff_data",
                "khong_an_toan": "safety_fallback",
                "ngoai_pham_vi": "out_of_scope_fallback",
                "tan_cong_he_thong": "security_fallback",
                "loi_he_thong": "service_unavailable_fallback",
            },
        )

        workflow.add_conditional_edges(
            "retrieve",
            self._route_retrieval,
            {
                "co_du_lieu": "generate",
                "khong_co_du_lieu": "web_search",
            },
        )

        # The documents were found but the model judged they don't answer
        # the question (NO_CONTEXT) -> try the web before giving up.
        workflow.add_conditional_edges(
            "generate",
            self._route_after_generate,
            {"tim_tren_web": "web_search", "xong": END},
        )
        workflow.add_conditional_edges(
            "web_search",
            self._route_web_search,
            {
                "co_ket_qua": "generate_web",
                "chi_co_tep": "generate",
                "khong_co_ket_qua": "fallback",
            },
        )
        workflow.add_edge("generate_web", END)
        workflow.add_edge("reformat", END)
        workflow.add_edge("fallback", END)
        workflow.add_edge("ask_event_name", END)
        workflow.add_edge("lawyer_lookup", END)
        workflow.add_edge("platform_guide", END)
        workflow.add_edge("staff_data", END)
        workflow.add_edge("safety_fallback", END)
        workflow.add_edge("out_of_scope_fallback", END)
        workflow.add_edge("security_fallback", END)
        workflow.add_edge("service_unavailable_fallback", END)

        return workflow.compile()

    # --- Nodes --------------------------------------------------------------

    def _intent_guard_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "intent_guard"):
            classification = self.guard.classify(
                state["question"],
                state.get("guard_history_text", ""),
                state.get("attachments"),
                state.get("practice_areas"),
                persona=Persona(state.get("persona") or Persona.CLIENT.value),
            )
            self._log_node(
                "intent_guard",
                f"intent={classification.intent.value} "
                f"is_reformat_only={classification.is_reformat_only} "
                f"is_full_history_summary={classification.is_full_history_summary} "
                f"reformat_answer={classification.reformat_answer} "
                f"is_greeting={classification.is_greeting} "
                f"wants_web_search={classification.wants_web_search} "
                f"attachment_kind={classification.attachment_kind} "
                f"event_request={classification.event_request} "
                f"language={classification.language} "
                f"practice_area={classification.practice_area}",
            )
            usage = state.get("token_usage", TokenUsage()) + self.guard.last_usage
            event_request = self._event_request(state, classification)
            sources = self._image_sources(state, classification)
            if sources:
                # The papers that published the photo say which case it is:
                # looked up like a case named in the photo.
                event_request = "search"
            return {
                "intent_status": classification.intent.value,
                "is_reformat_only": classification.is_reformat_only,
                "is_full_history_summary": classification.is_full_history_summary,
                "reformat_answer": classification.reformat_answer,
                "is_greeting": classification.is_greeting,
                "language": classification.language,
                "question_vi": classification.question_vi,
                "retrieval_query_vi": classification.retrieval_query_vi,
                "wants_web_search": classification.wants_web_search,
                "event_request": event_request,
                "image_sources": sources,
                **self._event_names(state, classification),
                "event_scene": classification.event_scene,
                "recognized_person": (
                    classification.recognized_person
                    if classification.attachment_kind in ("public_event", "other")
                    else ""
                ),
                "practice_area": classification.practice_area,
                "token_usage": usage,
            }

    def _retrieve_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "retrieve"):
            self._log_node("retrieve")
            # Always search on the Vietnamese version (question_vi),
            # regardless of what language the original question was in —
            # the whole legal corpus is in Vietnamese, and the BM25
            # (keyword matching) half of hybrid_search is nearly useless if
            # the search query is in a different language than the
            # documents.
            question = state.get("question_vi") or state["question"]
            # Record each "retrieve" sub-step (rewrite/embed/search/rerank)
            # separately in node_metrics instead of just one lump total —
            # previously this only printed to stdout (the "[latency]
            # hybrid_search=..." line), so it couldn't be aggregated via
            # scripts/print_node_metrics.py and we had to guess which step
            # was taking most of the time. See latency-optimization-notes.md.
            request_id = state.get("request_id", "")

            rewrite_started = time.perf_counter()
            has_image_attachment = any(
                attachment.mime_type.startswith("image/")
                for attachment in state.get("attachments") or []
            )
            retrieval_query = self._resolve_retrieval_query(
                question,
                state.get("retrieval_query_vi", ""),
                bool(state.get("history_text", "").strip()),
                has_image_attachment,
            )
            self.metrics.record(
                request_id,
                "retrieve.rewrite",
                (time.perf_counter() - rewrite_started) * 1000,
            )

            embed_started = time.perf_counter()
            # If _maybe_start_speculative_embed already guessed correctly
            # (retrieval_query matches), this is just waiting on an embed
            # call that ALREADY ran in parallel with intent_guard, not a
            # fresh call — see latency-optimization-notes.md items #7/#14.
            query_vector = self._consume_speculative_embed(retrieval_query)
            speculative_hit = query_vector is not None
            if not speculative_hit:
                query_vector = self.embedder.embed_text(retrieval_query)
            self.metrics.record(
                request_id, "retrieve.embed", (time.perf_counter() - embed_started) * 1000
            )
            embed_usage = self.embedder.last_usage
            print(
                f"[retrieve] speculative_embed={'hit' if speculative_hit else 'miss'}"
            )

            # Rerank off: fetch exactly retrieval_top_k as before, no
            # behavior change. Rerank on: fetch a wider pool and let Cohere
            # score it with real semantic relevance, then cut back down to
            # exactly retrieval_top_k before it goes into the prompt — the
            # prompt's context size stays the same whether rerank is on or
            # off.
            # Either way a few more than retrieval_top_k are fetched, so the
            # validity down-weighting below (expired documents rank lower)
            # can let an in-force document ranked just below take an
            # expired one's place; the list is cut back to exactly
            # retrieval_top_k after it.
            rerank_enabled = self.settings.rerank_enabled
            pool_size = (
                self.settings.rerank_candidate_pool_size
                if rerank_enabled
                else max(
                    self.settings.retrieval_candidate_pool_size,
                    self.settings.retrieval_top_k,
                )
            )

            search_started = time.perf_counter()
            try:
                hits = self.es_store.hybrid_search(
                    query_vector, retrieval_query, pool_size=pool_size
                )
            except Exception as exc:
                # e.g. the index doesn't exist yet on a fresh machine, or
                # Elasticsearch is down — treat as "no documents" so the
                # question still gets answered from the web (see
                # _web_search_node) instead of failing the whole request.
                print(f"[retrieve] hybrid_search failed, treating as no hits: {exc}")
                hits = []
            search_elapsed_ms = (time.perf_counter() - search_started) * 1000
            self.metrics.record(request_id, "retrieve.search", search_elapsed_ms)

            rerank_elapsed_ms = 0.0
            if rerank_enabled:
                rerank_started = time.perf_counter()
                hits = self.reranker.rerank(retrieval_query, hits, top_n=len(hits))
                rerank_elapsed_ms = (time.perf_counter() - rerank_started) * 1000
                self.metrics.record(
                    request_id,
                    "retrieve.rerank",
                    rerank_elapsed_ms,
                    fallback=self.reranker.last_failed,
                )

                # Filter by COHERE's relevance_score (0-1 scale, different
                # from the raw RRF scale already filtered in
                # hybrid_search) — must filter before _build_reference so
                # the "DOCUMENT n" numbering doesn't drift away from the
                # index in citations.
                min_score = self.settings.rerank_min_relevance_score
                # After a failed call the scores are RRF's (at most ~0.03):
                # the threshold would drop every source.
                if min_score > 0 and not self.reranker.last_failed:
                    hits = [
                        (doc, score) for doc, score in hits if score >= min_score
                    ]

            # After the relevance threshold (which uses the raw score), so
            # the down-weighting only reorders and never filters an
            # expired document out.
            hits = apply_validity_weights(
                hits, self.settings.retrieval_expired_score_factor
            )[: self.settings.retrieval_top_k]

            print(
                f"[latency] hybrid_search={search_elapsed_ms:.0f}ms "
                f"rerank={rerank_elapsed_ms:.0f}ms (enabled={rerank_enabled})"
            )

            # Time spent here only (waiting for the background search):
            # ~0 when it finished during the guard.
            conditions_started = time.perf_counter()
            extra_hits, conditions_usage = self._conditions_hits(hits)
            self.metrics.record(
                request_id,
                "retrieve.conditions",
                (time.perf_counter() - conditions_started) * 1000,
            )
            hits = hits + extra_hits

            amendments_started = time.perf_counter()
            hits = self._with_amendments(hits)
            self.metrics.record(
                request_id,
                "retrieve.amendments",
                (time.perf_counter() - amendments_started) * 1000,
            )

            expand_started = time.perf_counter()
            hits = self._expand_hits_to_full_articles(hits)
            self.metrics.record(
                request_id,
                "retrieve.expand",
                (time.perf_counter() - expand_started) * 1000,
            )

            reference_text, citations = self._build_reference(hits)

            # No more separate rewrite_usage — the rewrite cost (when
            # needed) is now already counted in self.guard.last_usage in
            # _intent_guard_node (folded into a single Gemini call, see
            # _resolve_retrieval_query).
            usage = state.get("token_usage", TokenUsage()) + embed_usage + conditions_usage

            return {
                "retrieval_query": retrieval_query,
                "reference_text": reference_text,
                "citations": citations,
                "token_usage": usage,
            }

    def _generate_node(self, state: RAGState) -> dict:
        return self._generate(state, web=False)

    def _generate_web_node(self, state: RAGState) -> dict:
        return self._generate(state, web=True)

    def _generate(self, state: RAGState, web: bool) -> dict:
        decision = self._start_clarify_decision(state)
        decision_started = time.monotonic()
        node_name = "generate_web" if web else "generate"
        with self._timed_node(state, node_name) as metrics:
            self._log_node(node_name)
            settled = None
            if self.settings.clarify_decision_mode == "before":
                # Decide first; the answer call only runs if it says answer.
                settled = self._settle_clarify_decision(decision, decision_started)
                decision = None
                if settled is not None and settled.question:
                    return self._clarified_reply(
                        metrics, settled, state.get("token_usage", TokenUsage())
                    )
            answer = self.generator.generate_answer(
                self._question_for_answer(state, web),
                state["history_text"],
                state["reference_text"],
                state.get("language", "Vietnamese"),
                state["target_words"],
                state["max_output_tokens"],
                state.get("style_key"),
                state.get("attachments"),
                web=web,
                clarify_mode=self._clarify_mode(state),
                thinking_level=state.get("thinking_level"),
            )
            metrics.update(self._generation_metrics())
            usage = state.get("token_usage", TokenUsage()) + self.generator.last_usage

            if decision is not None:
                settled = self._settle_clarify_decision(decision, decision_started)
            if settled is not None:
                if settled.question:
                    # The answer was written alongside but is dropped: the
                    # turn asks instead (ask() has no stream to cut short).
                    return self._clarified_reply(metrics, settled, usage)
                metrics["clarify_decision_ms"] = round(settled.elapsed_ms)
                usage = usage + settled.usage

            # Even when retrieval found documents above the RRF threshold,
            # the model can still judge for itself that they don't actually
            # answer the question (see rule #1 in
            # GENERATION_SYSTEM_PROMPT) — in that case it must be treated
            # as no_context, without attaching the unrelated citations to
            # an "answered" response. The model writes this sentence itself
            # in whatever language was requested (right after the marker),
            # so we just need to strip the marker, no need to translate it
            # again.
            no_context_text = self._extract_no_context_text(answer)
            if no_context_text is not None:
                return {
                    "answer": no_context_text,
                    "citations": [],
                    "status": AskStatus.NO_CONTEXT.value,
                    "token_usage": usage,
                }

            answer = self._strip_stray_no_context_marker(answer)

            if self._is_generation_error(answer):
                return {
                    "answer": answer,
                    "citations": [],
                    "status": AskStatus.ERROR.value,
                    "token_usage": usage,
                }

            # Always overwrite "citations" with the set filtered by the
            # "[[n]]" marker(s) the model actually used — this step must
            # not be skipped, otherwise the original top-K from
            # _retrieve_node stays untouched in state and slips through
            # silently.
            used_citations = self._filter_used_citations(
                answer, state.get("citations", []), bool(state.get("attachments"))
            )

            # The "[[n]]" marker stays as-is in the displayed answer
            # (unlike the old "Source:" text, which had to be stripped out
            # of the text) — the FE replaces it with a clickable number.
            return {
                "answer": answer,
                "citations": used_citations,
                "status": AskStatus.ANSWERED.value,
                "token_usage": usage,
            }

    def _reformat_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "reformat"):
            self._log_node("reformat")
            history = state.get("history", [])

            if state.get("is_full_history_summary"):
                # "Summarize this whole conversation" — synthesizes across
                # every turn, not just the last one, so it needs its own
                # transcript/reference-building (see
                # _format_full_transcript/_build_full_history_reference)
                # instead of the single-answer path below.
                transcript = self._format_full_transcript(
                    history, state.get("history_summary")
                )
                reference_text, reference_citations = (
                    self._build_full_history_reference(history)
                )
                answer = self.generator.summarize_conversation(
                    state["question"], transcript, reference_text
                )
            else:
                # A request to just re-present one earlier answer (the
                # latest by default) — no new document lookup, just
                # transforming the existing content. The router
                # (_route_intent) has already made sure the immediately
                # preceding turn is a real assistant answer before routing
                # into this node.
                source = self._reformat_source_turn(
                    history, state.get("reformat_answer", 1)
                )
                reference_citations = source.citations if source else []
                answer = self.generator.reformat_answer(
                    self._reformat_request(state), source.content if source else ""
                )

            usage = state.get("token_usage", TokenUsage()) + self.generator.last_usage

            if self._is_generation_error(answer):
                return {
                    "answer": answer,
                    "citations": [],
                    "status": AskStatus.ERROR.value,
                    "token_usage": usage,
                }

            # No new retrieval on this turn, but the answer still carries
            # "[[n]]" markers pointing at reference_citations (copied
            # verbatim from the source answer in the single-answer case,
            # or referencing the freshly-built list in the whole-
            # conversation case) — filter down to whichever markers
            # actually survived.
            used_citations = self._filter_used_citations(answer, reference_citations)
            return {
                "answer": answer,
                "citations": used_citations,
                "status": AskStatus.ANSWERED.value,
                "token_usage": usage,
            }

    def _compose_stream(
        self, state: RAGState, kind: str, fallback_text: str
    ) -> Iterator[str]:
        """Streams a GENERATED reply for a turn that doesn't go through
        retrieval (unsafe / out of scope / greeting / prompt injection /
        no data) — replaces the old fixed sentence + translation. The
        prompt sees the recent history and how many times this session
        already got this same kind of reply (see _count_previous_status),
        so a repeated question gets a different, fuller answer.
        fallback_text (the old fixed sentence) is only used if Gemini fails
        before writing anything.
        """
        yield from self.generator.compose_response_stream(
            kind,
            state.get("question", ""),
            self._format_history_brief(state.get("history", [])),
            state.get("language") or "Vietnamese",
            self._count_previous_status(
                state.get("history", []), COMPOSED_REPLY_STATUS[kind]
            ),
            fallback_text,
            self._practice_area_name(state),
            persona=state.get("persona") or Persona.CLIENT.value,
            asker_name=state.get("asker_name"),
            **(
                {"scene": state.get("event_scene") or ""}
                if kind == "event_name"
                else {}
            ),
            **(
                {"need": self._web_need(state)}
                if kind == "event_too_vague"
                else {}
            ),
        )

    def _composed_reply(
        self, state: RAGState, kind: str, fallback_text: str
    ) -> dict:
        """Non-streaming _compose_stream, shaped as a node result."""
        answer = "".join(self._compose_stream(state, kind, fallback_text)).strip()
        return {
            "answer": answer,
            "citations": [],
            "status": COMPOSED_REPLY_STATUS[kind],
            "token_usage": state.get("token_usage", TokenUsage())
            + self.generator.last_usage,
        }

    def _composed_reply_plan(
        self, state: RAGState, route: str
    ) -> tuple[str, str] | None:
        """Which generated reply (kind, fallback sentence) a route gets, or
        None for a route that must stay static/LLM-free (keyword-blocked
        prompt injection, service unavailable) or isn't a composed reply.
        Shared by the graph nodes and ask_stream so both pick the same.
        """
        if route == "khong_an_toan":
            return "unsafe", UNSAFE_ANSWER
        if route == "ngoai_pham_vi":
            if state.get("is_greeting"):
                return "greeting", GREETING_ANSWER
            return "out_of_scope", OUT_OF_SCOPE_ANSWER
        if route == "tan_cong_he_thong" and state.get("language"):
            # language == "" means the keyword layer blocked it without an
            # LLM — that branch stays LLM-free, see _security_fallback_node.
            return "security", SECURITY_ANSWER
        if route == "khong_co_du_lieu":
            return "no_context", FALLBACK_ANSWER
        if route == "hoi_ten_vu_an":
            return "event_name", EVENT_NAME_ANSWER
        return None

    def _web_search_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "web_search"):
            # web_query_vi (legal terms, typos fixed) first; the query the
            # document store used is the fallback when it is missing or
            # finds nothing.
            fallback_query = (
                state.get("retrieval_query")
                or state.get("retrieval_query_vi")
                or state.get("question_vi")
                or state.get("question", "")
            )
            asker = " ".join((state.get("asker_name") or "").split())
            # The query is written by a model that reads the whole
            # conversation, the file and the asker's name and says whose
            # each name is (WebQueryService): any turn may carry a name the
            # guard did not list.
            written, usage = self.web_query.write(
                state.get("question", ""),
                state.get("guard_history_text", ""),
                state.get("attachments"),
                asker,
                recognized=state.get("recognized_person") or "",
                image_sources=state.get("image_sources") or (),
            )
            self._log_node(
                "web_query",
                f"{written.purpose} need={written.need or '-'} failed={written.failed}",
            )
            purpose_state = {
                "query_purpose": written.purpose,
                "web_need": written.need,
                "token_usage": state.get("token_usage", TokenUsage()) + usage,
            }
            # A name only the reader cleared as typed by the user, or one the
            # guard calls protected, is held back (WebQuery.agreed_with).
            guard_names = tuple(state.get("event_names") or ())
            if (
                disputed := written.disputed(guard_names)
            ) and self.settings.web_query_tiebreak_model:
                # The guard (a lite model) did not agree that a name the user
                # typed is one of a case in the news: a stronger model reads
                # the turn again, and its agreement stands for the guard's.
                second, second_usage = self.web_query.write(
                    state.get("question", ""),
                    state.get("guard_history_text", ""),
                    state.get("attachments"),
                    asker,
                    recognized=state.get("recognized_person") or "",
                    image_sources=state.get("image_sources") or (),
                    model=self.settings.web_query_tiebreak_model,
                )
                purpose_state["token_usage"] = purpose_state["token_usage"] + second_usage
                confirmed = {
                    name for name, who, sure in second.names
                    if who == "nguoi_dung_neu" and sure
                }
                self._log_node(
                    "web_query_tiebreak",
                    f"disputed={len(disputed)} confirmed={len(confirmed)} failed={second.failed}",
                )
                if not second.failed:
                    guard_names += tuple(
                        (name, "nguoi_dung_neu") for name in disputed
                        if any(_same_name(name, other) for other in confirmed)
                    )
            written = written.agreed_with(guard_names)
            queries = [query] if (query := written.sendable(asker)) else []
            guard_saw_nothing = not (
                state.get("attachments")
                or state.get("event_names")
                or state.get("history_summary")
            )
            if guard_saw_nothing and not (
                written.failed or written.names or written.private
            ):
                # A law question: neither the guard nor the reader saw a
                # name or anything private. The guard's query (legal terms,
                # typos fixed) goes first, as before the reader; the
                # reader's and the store's are tried when it finds nothing.
                queries = [
                    query
                    for q in (state.get("web_query_vi"),)
                    if q and (query := WebQuery(query=q).sendable(asker))
                ] + queries
                queries += [
                    query
                    for q in (state.get("web_query_vi"), fallback_query)
                    if q and (query := WebQuery(query=q).sendable(asker))
                ]
                queries = list(dict.fromkeys(" ".join(q.split()) for q in queries))
            if written.failed and guard_saw_nothing:
                # The call failed on a turn with no file, no name the guard
                # saw and no summary: the guard's query (legal terms, typos
                # fixed), then the one the document store used.
                written = None
                queries = [
                    query
                    for q in dict.fromkeys(
                        " ".join(str(q).split())
                        for q in (state.get("web_query_vi"), fallback_query)
                    )
                    if q and (query := WebQuery(query=q).sendable(asker))
                ]
            unsearched: dict = {}
            if not queries and state.get("event_request") == "search":
                unsearched = {"event_request": "unverified", "event_too_vague": True}
            elif not queries and written is not None and (
                written.purpose == "tra_tin" or written.need
            ):
                # News of a case, or a person nobody can place: nothing is
                # searched, and the reply asks what is needed (web_need).
                unsearched = {"event_too_vague": True}
            # News of a case: the store's articles on its offence go with the
            # web results, looked up meanwhile (_case_law).
            case_law = (
                _CASE_LAW.submit(self._case_law, dict(state))
                if queries and state.get("event_request") == "search"
                else None
            )
            results = []
            for query in queries:
                self._log_node("web_search", query[:80])
                results = self.web_search.search(query)
                if results:
                    break
            if not results and state.get("attachments"):
                # Keep the documents found: the file is answered with them.
                # (Asked to search the web straight away, there are none.)
                return {
                    **purpose_state,
                    "web_searched": True,
                    "web_found": False,
                    "reference_text": state.get("reference_text") or "",
                    "citations": state.get("citations") or [],
                    **unsearched,
                }
            reference_text, citations = self._build_web_reference(results)
            if results and case_law is not None:
                try:
                    law = case_law.result(timeout=CASE_LAW_TIMEOUT_SECONDS)
                except Exception as exc:  # noqa: BLE001
                    print(f"[case_law] left out: {exc!r}")
                    law = []
                reference_text, citations = self._with_case_law(
                    reference_text, citations, law
                )
            return {
                **purpose_state,
                **unsearched,
                "web_searched": True,
                "web_found": bool(results),
                "reference_text": reference_text,
                "citations": citations,
            }

    def _question_for_answer(self, state: RAGState, web: bool) -> str:
        """The user's own question, except when it was only a request to
        search the web ("tìm trên web giúp tôi"): the legal question it
        points back to (retrieval_query_vi) is added so the answer covers
        that question instead of the request itself."""
        question = state["question"]
        if recognized := (state.get("recognized_person") or "").strip():
            question = f"{question}\n{RECOGNIZED_NOTE.format(name=recognized)}"
        elif sources := state.get("image_sources"):
            question = f"{question}\n{IMAGE_SOURCE_NOTE.format(sources=_source_lines(sources))}"
        if self._clarify_mode(state) == ClarifyMode.ANSWER_NOW:
            # The user is answering our clarifying question: point the
            # answer at the legal question it completes.
            target = (state.get("retrieval_query_vi") or "").strip()
            note = "(Đây là câu người dùng trả lời câu hỏi làm rõ của bạn ở lượt trước"
            if target and target != (state.get("question_vi") or question).strip():
                note += f". Câu hỏi pháp lý cần trả lời: {target}"
            note += ")"
            if not web and (event_note := self._event_note(state)):
                note += f"\n{event_note}"
            return f"{question}\n{note}"
        if not web and (event_note := self._event_note(state)):
            return f"{question}\n{event_note}"
        if not web and state.get("web_searched"):
            return f"{question}\n{ATTACHMENT_ONLY_NOTE}"
        if not (web and state.get("wants_web_search")):
            return question
        target = (state.get("retrieval_query_vi") or "").strip()
        if not target or target == (state.get("question_vi") or question).strip():
            return question
        return f"{question}\n(Câu hỏi pháp lý cần trả lời: {target})"

    def _build_web_reference(
        self, results: list[WebResult]
    ) -> tuple[str, list[Citation]]:
        """Same shape as _build_reference, for web results: numbered
        "NGUỒN WEB n" blocks for the prompt (see system_web.md) and
        matching citations carrying the url/site instead of a document_id.
        """
        blocks: list[str] = []
        citations: list[Citation] = []
        for index, result in enumerate(results, start=1):
            kind = "chính thống" if result.official else "khác"
            blocks.append(
                f"--- NGUỒN WEB {index} ---\n"
                f"Tiêu đề: {result.title}\n"
                f"Trang: {result.site} (Loại: {kind})\n"
                f"Nội dung: {result.content}\n"
            )
            citations.append(
                Citation(
                    index=index,
                    text=f"{result.title} ({result.site})",
                    content=result.content,
                    document_title=result.title,
                    score=result.score,
                    source_type="web",
                    url=result.url,
                    site=result.site,
                )
            )
        return "\n".join(blocks), citations

    def _case_law(self, state: RAGState) -> list[Citation]:
        """The store's articles for a case in the news (event_request
        "search"), searched the usual way (_retrieve_node: the guard's
        retrieval query is the offence, never sent outside): at most
        CASE_LAW_TOP_K, none that has expired."""
        found = self._retrieve_node(state).get("citations") or []
        return [
            citation
            for citation in found
            if citation.validity_status != "expired"
        ][:CASE_LAW_TOP_K]

    @staticmethod
    def _with_case_law(
        reference_text: str, citations: list[Citation], law: list[Citation]
    ) -> tuple[str, list[Citation]]:
        """The web results of a case, then the store's articles as more
        numbered sources of the same list (system_web.md tells them apart by
        their "Loại")."""
        blocks = [reference_text] if reference_text else []
        merged = list(citations)
        for citation in law:
            index = len(merged) + 1
            blocks.append(
                f"--- NGUỒN WEB {index} ---\n"
                f"Tiêu đề: {citation.text}\n"
                f"Trang: Cơ sở dữ liệu LegalMateVN (Loại: văn bản luật trong kho)\n"
                f"Nội dung: {citation.content}\n"
            )
            merged.append(citation.model_copy(update={"index": index}))
        return "\n".join(blocks), merged

    def _fallback_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "fallback"):
            self._log_node("fallback")
            return self._composed_reply(
                state, self._no_result_kind(state), FALLBACK_ANSWER
            )

    @staticmethod
    def _no_result_kind(state: RAGState) -> str:
        """The generated reply when nothing was found: asking for the case's
        name, place, offence and year when its query was too vague to be
        searched at all (_web_search_node), or for a name typed alone when
        one came inside a sentence."""
        return "event_too_vague" if state.get("event_too_vague") else "no_context"

    def _lawyer_lookup_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "lawyer_lookup"):
            self._log_node("lawyer_lookup")
            result = self.lawyer_assistant.answer(
                state["question"],
                state.get("history_text", ""),
                state.get("language") or "Vietnamese",
                state.get("practice_areas", []),
                state.get("max_output_tokens", 2048),
                # Only clients book; a lawyer asking about other lawyers
                # gets the directory without the booking tool, as a
                # colleague, and without themselves in it; an admin gets it
                # without the booking tool, as the platform's operator.
                asker=self._asking_lawyer(state),
                persona=state.get("persona") or Persona.CLIENT.value,
            )
            return {
                "answer": result.answer,
                "citations": [],
                "status": result.status,
                "lawyers": result.lawyers,
                "booking": result.booking,
                "token_usage": state.get("token_usage", TokenUsage())
                + result.token_usage,
            }

    def _asking_lawyer(self, state: RAGState) -> AskingLawyer | None:
        """Who is asking, for _lawyer_lookup_node: None for a client; for a
        lawyer, their name and slug from /assistant-data/lawyer/me (read
        with the question's data token) — empty when that fails, which
        still keeps the booking tool away and the colleague tone."""
        if state.get("persona", Persona.CLIENT.value) != Persona.LAWYER.value:
            return None
        token = state.get("data_token")
        if token:
            try:
                me = StaffDataClient(token).get("/me")
                return AskingLawyer(name=me.get("name"), slug=me.get("slug"))
            except Exception as exc:
                print(f"[lawyer_lookup] asking lawyer unavailable: {exc}")
        return AskingLawyer(name=None, slug=None)

    def _staff_data_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "staff_data"):
            persona = state.get("persona") or Persona.LAWYER.value
            self._log_node("staff_data", f"persona={persona}")
            result = self.staff_assistant.answer(
                state["question"],
                state.get("history_text", ""),
                state.get("language") or "Vietnamese",
                state.get("max_output_tokens", 2048),
                StaffDataClient(state["data_token"] or "", persona=persona),
                persona=persona,
            )
            return {
                "answer": result.answer,
                "citations": [],
                "status": result.status,
                "links": result.links,
                "token_usage": state.get("token_usage", TokenUsage())
                + result.token_usage,
            }

    def _platform_guide_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "platform_guide"):
            self._log_node("platform_guide")
            result = self.platform_guide.answer(
                state["question"],
                state.get("history_text", ""),
                state.get("language") or "Vietnamese",
                state.get("max_output_tokens", 2048),
                persona=state.get("persona") or Persona.CLIENT.value,
                asker_name=state.get("asker_name"),
            )
            return {
                "answer": result.answer,
                "citations": [],
                "status": result.status,
                "token_usage": state.get("token_usage", TokenUsage())
                + result.token_usage,
            }

    def _ask_event_name_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "ask_event_name"):
            self._log_node("ask_event_name")
            return self._composed_reply(state, "event_name", EVENT_NAME_ANSWER)

    def _safety_fallback_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "safety_fallback"):
            self._log_node("safety_fallback")
            return self._composed_reply(state, "unsafe", UNSAFE_ANSWER)

    def _out_of_scope_fallback_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "out_of_scope_fallback"):
            self._log_node("out_of_scope_fallback")
            kind, fallback_text = self._composed_reply_plan(state, "ngoai_pham_vi")
            return self._composed_reply(state, kind, fallback_text)

    def _security_fallback_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "security_fallback"):
            self._log_node("security_fallback")

            if not state.get("language", "Vietnamese"):
                return self._keyword_blocked_security_reply(state)

            return self._composed_reply(state, "security", SECURITY_ANSWER)

    def _keyword_blocked_security_reply(self, state: RAGState) -> dict:
        # Blocked by the hardcoded-keyword layer
        # (intent_guard._has_injection_keyword) -> never went through the
        # LLM, and this layer must stay fully LLM-independent (it guards
        # against attacks on the model itself), so no generated reply here.
        # Use langdetect (a local, statistical n-gram library, no
        # network/LLM call) ONLY to PICK one of the pre-written static
        # translations, then one of its variants at random so a repeated
        # attempt doesn't get the exact same sentence.
        detected = detect_language_offline(state.get("question", ""))
        by_language = STAFF_SECURITY_ANSWER_VARIANTS.get(
            state.get("persona") or Persona.CLIENT.value, SECURITY_ANSWER_VARIANTS
        )
        variants = by_language.get(detected, by_language["en"])
        return {
            "answer": random.choice(variants),
            "citations": [],
            "language": state.get("language")
            or detect_language_name_offline(state.get("question", "")),
            "status": AskStatus.PROMPT_INJECTION.value,
            "token_usage": state.get("token_usage", TokenUsage()),
        }

    def _service_unavailable_fallback_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "service_unavailable_fallback"):
            self._log_node("service_unavailable_fallback")
            # Guard just failed closed because Gemini errored/ran out of
            # quota -> we CANNOT call Gemini again to translate this error
            # message (it would just fail again) -> use local langdetect
            # (no network/LLM call) to pick one of the pre-written static
            # translations, same mechanism as _security_fallback_node —
            # people asking in Vietnamese/Japanese/... no longer get
            # answered in English.
            detected = detect_language_offline(state.get("question", ""))
            answer = SERVICE_UNAVAILABLE_ANSWER_TRANSLATIONS.get(
                detected, SERVICE_UNAVAILABLE_ANSWER
            )
            return {
                "answer": answer,
                "citations": [],
                "language": state.get("language")
                or detect_language_name_offline(state.get("question", "")),
                "status": AskStatus.SERVICE_UNAVAILABLE.value,
                "token_usage": state.get("token_usage", TokenUsage()),
            }

    # --- Routers (branching conditions) ---------------------------------------

    def _route_intent(self, state: RAGState) -> str:
        intent_status = state.get("intent_status", AskIntent.OUT_OF_SCOPE.value)

        if intent_status == AskIntent.UNSAFE.value:
            return "khong_an_toan"

        if intent_status == AskIntent.PROMPT_INJECTION.value:
            return "tan_cong_he_thong"

        if intent_status == AskIntent.OUT_OF_SCOPE.value:
            return "ngoai_pham_vi"

        if intent_status == AskIntent.SERVICE_UNAVAILABLE.value:
            return "loi_he_thong"

        if intent_status == AskIntent.LAWYER.value:
            return "luat_su"

        if intent_status == AskIntent.GUIDE.value:
            return "huong_dan"

        if intent_status == AskIntent.MY_DATA.value:
            # Only a lawyer's or an admin's question carries a data token;
            # the guard is never offered MY_DATA for a client, but a
            # client's question must not reach the data tools even if it
            # said so.
            if state.get("persona") != Persona.CLIENT.value and state.get(
                "data_token"
            ):
                return "du_lieu_cua_toi"
            return "ngoai_pham_vi"

        if state.get("is_reformat_only") and self._last_assistant_answer(
            state.get("history", [])
        ):
            return "dinh_dang_lai"

        event_request = state.get("event_request")
        if (
            state.get("wants_web_search") or event_request == "search"
        ) and self.web_search.enabled:
            return "tim_tren_web"

        # Asking for a name is only worth it when it can be looked up.
        if event_request == "ask_name" and self.web_search.enabled:
            return "hoi_ten_vu_an"

        return "hop_le"

    def _route_after_generate(self, state: RAGState) -> str:
        # Like a retrieval with no hits: web_search finds nothing when it is
        # off, and the "no data" reply is then the generated one (it knows
        # who is asking — a lawyer isn't told to find a lawyer), not the
        # model's fixed NO_CONTEXT sentence.
        if (
            state.get("status") == AskStatus.NO_CONTEXT.value
            and not state.get("web_searched")
        ):
            return "tim_tren_web"
        return "xong"

    def _route_web_search(self, state: RAGState) -> str:
        # web_found, not citations: an attachment keeps the documents found
        # when the web has nothing.
        if state.get("web_found"):
            return "co_ket_qua"
        return "chi_co_tep" if state.get("attachments") else "khong_co_ket_qua"

    def _route_retrieval(self, state: RAGState) -> str:
        # A file/image attachment is also enough to go to generate even if
        # retrieval from the general legal corpus returned nothing — the
        # user attached a SEPARATE document (a contract, an application
        # form...) to ask about that document's own content, which doesn't
        # necessarily match any already-ingested legal text. Only when
        # NEITHER is present is it truly "no data".
        return (
            "co_du_lieu"
            if state.get("citations") or state.get("attachments")
            else "khong_co_du_lieu"
        )

    # --- Helpers --------------------------------------------------------------

    @staticmethod
    def _web_need(state: RAGState) -> str:
        return WEB_NEED.get(state.get("web_need") or "", WEB_NEED[""])

    def _event_note(self, state: RAGState) -> str:
        """What the answer is told when the case in the attachment has no
        source: what the picture says is not told as fact."""
        request = state.get("event_request")
        if request == "search" and state.get("web_searched"):
            return EVENT_UNVERIFIED_NOTE
        if state.get("event_too_vague"):
            too_vague = EVENT_TOO_VAGUE_NOTE.format(need=self._web_need(state))
            return f"{EVENT_UNSEARCHED_NOTE}\n{too_vague}"
        return EVENT_UNSEARCHED_NOTE if request in ("search", "unverified") else ""

    def _event_request(
        self, state: RAGState, classification: IntentClassification
    ) -> str:
        """What the turn does about the case in its attachment: "search"
        (straight to the web), "ask_name", "unverified" (asked about like a
        case, but not one that may be looked up: the usual path, and nothing in
        it is told as fact) or "none". The guard proposes; a
        private paper never qualifies; a picture without a source only does
        when the user names the case, in the question or as the answer to
        our asking for it."""
        request = classification.event_request
        if not state.get("attachments") or classification.attachment_kind not in (
            "public_event",
            "other",
        ):
            return (
                "unverified"
                if state.get("attachments") and request == "search"
                else "none"
            )
        if request == "search":
            # The guard says the case is named, in the attachment or by the
            # user (guard.md); whose names may be searched is
            # WebQueryService's call.
            return request
        # Never asked twice in a row, whatever the first question was.
        history = state.get("history", [])
        last = self._last_assistant_index(history)
        clarified = (
            last is not None and history[last].status == AskStatus.CLARIFY.value
        )
        return request if request == "ask_name" and not clarified else "none"

    def _image_sources(
        self, state: RAGState, classification: IntentClassification
    ) -> tuple[ImageSource, ...]:
        """News and state pages that published the attached photo, or ().

        The photo leaves for Google Cloud Vision only when all hold: a LEGAL
        question about a case in the news ("ask_name", or "search" with no
        name found); the attachment is a photo of people or a scene
        ("public_event"/"other": never what the guard calls
        "private_document", a paper, a chat or a social media post); nobody was recognised; and web search
        is on. What comes back is only the papers' pages (ImageSourceService).

        Earlier messages' photos ride along with every question
        (_merge_attachments), so the photo is the one the guard says the
        question is about (image_ref, numbered as build_multimodal_contents
        labels them), else the one sent with this question, else the only
        one there is. Several and none pointed at: not looked up."""
        if not (self.image_sources.enabled and self.web_search.enabled):
            return ()
        if classification.intent != AskIntent.LEGAL:
            return ()
        if classification.attachment_kind not in ("public_event", "other"):
            return ()
        if classification.recognized_person:
            return ()
        request = classification.event_request
        if not (
            request == "ask_name"
            or (request == "search" and not classification.event_names)
        ):
            return ()
        photo = self._asked_photo(state, classification)
        return tuple(self.image_sources.find(photo)) if photo else ()

    @staticmethod
    def _asked_photo(
        state: RAGState, classification: IntentClassification
    ) -> bytes | None:
        """The photo the question asks about, or None (see _image_sources)."""
        photos = [a for a in state.get("attachments") or [] if a.image_bytes]
        if 1 <= classification.image_ref <= len(photos):
            return photos[classification.image_ref - 1].image_bytes
        new = [a for a in photos if not a.earlier]
        if len(new) == 1:
            return new[0].image_bytes
        if not new and len(photos) == 1:
            return photos[0].image_bytes
        return None

    def _event_names(self, state: RAGState, classification: IntentClassification) -> dict:
        """event_names, web_query_vi and retrieval_query_vi as the guard
        wrote them. Whose a name is and whether it may be searched is
        WebQueryService's call, made with the whole conversation."""
        return {
            "event_names": tuple(classification.event_names),
            "web_query_vi": classification.web_query_vi,
            "retrieval_query_vi": classification.retrieval_query_vi,
        }

    def _last_assistant_index(self, history: list[ChatTurn]) -> int | None:
        return next(
            (
                index
                for index in range(len(history) - 1, -1, -1)
                if history[index].role == ChatRole.ASSISTANT
            ),
            None,
        )

    def _log_node(self, name: str, detail: str = "") -> None:
        suffix = f" ({detail})" if detail else ""
        print(f"[graph] node = {name}{suffix}")

    @contextmanager
    def _timed_node(self, state: RAGState, name: str):
        """Measures a node's actual running time and records it into
        NodeMetricsRecorder — kept separate from _log_node (which only
        prints immediately, no timing) because many nodes only know the
        "detail" they want to log partway through the function body,
        whereas the running time must wrap the ENTIRE function body to be
        correct.
        """
        start = time.perf_counter()
        # Extra fields the node body may fill in (see
        # _generation_metrics), written on the same metrics row.
        extra: dict = {}
        try:
            yield extra
        finally:
            duration_ms = (time.perf_counter() - start) * 1000
            self.metrics.record(state.get("request_id", ""), name, duration_ms, **extra)

    def _generation_metrics(self) -> dict:
        """Token counts and finish_reason of the answer call that just
        finished, for the generate/generate_web metrics row. Thinking
        tokens show how much of the wait is the model thinking, and
        cached_tokens whether Gemini's implicit cache hits the system
        prompt.
        """
        usage = self.generator.last_usage
        return {
            "prompt_tokens": usage.prompt_tokens,
            "cached_tokens": getattr(self.generator, "last_cached_tokens", 0),
            "thinking_tokens": usage.thinking_tokens,
            "answer_tokens": usage.answer_tokens,
            "finish_reason": getattr(self.generator, "last_finish_reason", None),
            # Longest run copied verbatim from the system prompt (logged
            # only, see prompt_overlap.py).
            "prompt_overlap": getattr(self.generator, "last_prompt_overlap", 0),
            "thinking_cut": getattr(self.generator, "last_thinking_cut", False),
        }

    def _format_history(
        self, history: list[ChatTurn], summary: str | None = None
    ) -> str:
        """The conversation as generate, rewrite, the lawyer assistant and
        the platform guide see it: the rolling summary of older turns (if
        the backend sent one), then the recent question/answer pairs
        verbatim, citation markers removed — see chat_history.py.

        Keeps chat_history_window_pairs pairs, plus chat_history_pending_pairs
        more when a summary is given: the backend then sends only the
        turns the summary doesn't cover yet, and the summary is updated in
        batches, so one older pair can still be waiting for it.
        """
        pairs = self.settings.chat_history_window_pairs
        if summary and summary.strip():
            pairs += self.settings.chat_history_pending_pairs
        return build_history_text(summary, format_turns(recent_pairs(history, pairs)))

    def _format_guard_history(
        self, history: list[ChatTurn], summary: str | None = None
    ) -> str:
        """intent_guard's smaller view (it runs on every question): the
        summary plus the last intent_guard_history_pairs pairs, each answer
        cut to intent_guard_history_answer_chars.
        """
        turns = recent_pairs(history, self.settings.intent_guard_history_pairs)
        return build_history_text(
            summary,
            format_turns(
                turns,
                answer_char_limit=self.settings.intent_guard_history_answer_chars,
            ),
        )

    def _format_history_brief(self, history: list[ChatTurn]) -> str:
        """A short view of the latest messages for _compose_stream: enough
        to notice "I already answered this" and to follow the thread,
        without paying for whole legal answers. Drops the "[[n]]" citation
        markers (they mean nothing without the documents).
        """
        limit = self.settings.response_composer_history_chars
        lines = []
        for turn in history[-self.settings.response_composer_history_messages :]:
            content = CITATION_MARKER_RE.sub("", turn.content).strip()
            if len(content) > limit:
                content = content[:limit].rstrip() + "…"
            lines.append(f"{turn.role.value}: {content}")
        return "\n".join(lines)

    def _count_previous_status(self, history: list[ChatTurn], status: str) -> int:
        """How many past assistant answers in the history NestJS sent ended
        with this status — e.g. how many times the user was already refused
        as unsafe. Turns saved before the backend sent a status count as 0.
        """
        return sum(
            1
            for turn in history
            if turn.role == ChatRole.ASSISTANT and turn.status == status
        )

    def _practice_area_name(self, state: RAGState) -> str | None:
        slug = state.get("practice_area")
        if not slug:
            return None
        for area in state.get("practice_areas", []):
            if area.slug == slug:
                return area.name
        return None

    def _format_full_transcript(
        self, history: list[ChatTurn], summary: str | None = None
    ) -> str:
        """Like _format_history, but for AskService._reformat_node's
        "summarize the whole conversation" branch — deliberately NOT capped
        to chat_history_window_pairs (that cap exists to keep the cost of
        EVERY ordinary question small, but a full-conversation summary
        needs to actually see the whole thing). Still capped to
        full_history_summary_max_turns as a hard ceiling so a
        pathologically long session can't blow up the prompt.

        When the backend sent a rolling summary, it only sends the recent
        turns, so the summary goes first and stands for everything older.
        The turns keep their "[[n]]" markers here: the recap re-cites them
        through _build_full_history_reference.
        """
        recent_turns = history[-self.settings.full_history_summary_max_turns :]
        lines = [f"{turn.role.value}: {turn.content}" for turn in recent_turns]
        transcript = "\n".join(lines)
        if summary and summary.strip():
            return f"{SUMMARY_HEADER}\n{summary.strip()}\n\n{transcript}".rstrip()
        return transcript

    def _build_full_history_reference(
        self, history: list[ChatTurn]
    ) -> tuple[str, list[Citation]]:
        """Aggregates every citation used across ALL assistant turns in
        history into ONE fresh, collision-free reference list — needed
        because each turn numbers its own citations from 1 independently
        (see Citation.index), so simply concatenating raw index numbers
        across turns would be ambiguous (turn A's citation 1 and turn B's
        citation 1 are unrelated documents). Deduped by
        (document_id, article, clause, point) so a source cited in several
        turns only appears once. Bounded to the same
        full_history_summary_max_turns window as _format_full_transcript,
        so the reference list only ever covers what the transcript itself
        shows the model.
        """
        recent_turns = history[-self.settings.full_history_summary_max_turns :]

        seen: set[tuple] = set()
        deduped: list[Citation] = []
        for turn in recent_turns:
            for citation in turn.citations:
                key = (
                    citation.document_id,
                    citation.article,
                    citation.clause,
                    citation.point,
                    # Web citations have no document_id — tell them apart
                    # by their page.
                    citation.url,
                )
                if key not in seen:
                    seen.add(key)
                    deduped.append(citation)

        reference_blocks: list[str] = []
        reindexed: list[Citation] = []
        for new_index, citation in enumerate(deduped, start=1):
            reference_blocks.append(
                f"--- TÀI LIỆU {new_index} ---\n"
                f"Nguồn: {citation.text}\n"
                f"Nội dung: {citation.content}\n"
            )
            reindexed.append(citation.model_copy(update={"index": new_index}))

        return "\n".join(reference_blocks), reindexed

    def _resolve_attachments(
        self,
        merged: list[AttachmentInput],
        current: list[AttachmentInput] | None,
    ) -> list[ResolvedAttachment]:
        """merged (_merge_attachments) resolved, each one marked whether it
        came with an earlier message (ResolvedAttachment.earlier)."""
        current_keys = {attachment.object_key for attachment in current or []}
        earlier = [attachment.object_key not in current_keys for attachment in merged]
        return [
            resolved._replace(earlier=index < len(earlier) and earlier[index])
            for index, resolved in enumerate(self.attachment_service.resolve(merged))
        ]

    def _merge_attachments(
        self,
        current: list[AttachmentInput] | None,
        history: list[ChatTurn],
    ) -> list[AttachmentInput]:
        """A file attached in an earlier turn of this session must still be
        usable when a later question doesn't re-attach it — this service
        keeps no memory of its own across requests (fresh graph per call,
        no checkpointer, see __init__), so NestJS resends each past turn's
        attachments as ChatTurn.attachments (see getRecentHistory on that
        side) and we fold them in here, oldest first, current-turn ones
        last (closest to the actual question). Deduped by object_key —
        harmless in practice (each upload gets a fresh random object_key)
        but keeps a resend from ever appearing twice.
        """
        seen: set[str] = set()
        merged: list[AttachmentInput] = []
        for turn in history:
            for attachment in turn.attachments:
                if attachment.object_key not in seen:
                    seen.add(attachment.object_key)
                    merged.append(attachment)
        for attachment in current or []:
            if attachment.object_key not in seen:
                seen.add(attachment.object_key)
                merged.append(attachment)
        return merged

    def _reformat_request(self, state: RAGState) -> str:
        """What a single-answer reformat is asked to do: the user's words,
        the guard's standalone version when it differs, and the user's two
        previous messages — "câu trả lời đầu tiên" alone doesn't say
        "translate it", the turn before did (and the guard's standalone
        version can miss that too)."""
        question = state["question"]
        lines = [question]
        full = (state.get("retrieval_query_vi") or "").strip()
        if full and full != (state.get("question_vi") or question).strip():
            lines.append(f"(Ý đầy đủ của yêu cầu: {full})")
        earlier = [
            turn.content.strip()[:REFORMAT_EARLIER_REQUEST_CHARS]
            for turn in state.get("history", [])
            if turn.role == ChatRole.USER and turn.content.strip()
        ][-2:]
        if earlier:
            quoted = " | ".join(f'"{text}"' for text in earlier)
            lines.append(f"(Tin nhắn trước đó của người dùng, cũ → mới: {quoted})")
        return "\n".join(lines)

    def _reformat_source_turn(
        self, history: list[ChatTurn], which: int
    ) -> ChatTurn | None:
        """The answer a reformat re-presents (IntentClassification.
        reformat_answer): `which` counts back from the latest real answer
        (1 = latest), 0 = the oldest one the backend sent — "the first
        answer" of the conversation, as far as the history window reaches.
        A count beyond the window stops at the oldest. System-error turns
        are skipped, as in _last_real_assistant_turn. Its citations go with
        it: a reformat always works on ONE answer, so their "[[n]]" numbers
        can't collide with another answer's.
        """
        if which == 1:
            return self._last_real_assistant_turn(history)
        answers = [
            turn
            for turn in history
            if turn.role == ChatRole.ASSISTANT and not self._is_system_error_turn(turn)
        ]
        if not answers:
            return None
        if which <= 0:
            return answers[0]
        return answers[-min(which, len(answers))]

    def _is_system_error_turn(self, turn: ChatTurn) -> bool:
        return turn.status in (
            AskStatus.SERVICE_UNAVAILABLE.value,
            AskStatus.ERROR.value,
        ) or any(
            self._matches_sentinel(turn.content, translation)
            for translations in (
                SERVICE_UNAVAILABLE_ANSWER_TRANSLATIONS,
                GENERATION_ERROR_ANSWER_TRANSLATIONS,
            )
            for translation in translations.values()
        )

    def _last_real_assistant_turn(self, history: list[ChatTurn]) -> ChatTurn | None:
        """Finds the most recent REAL assistant turn, used as input for a
        reformat request ("put it in a table", "make it shorter"...). If
        the last turn is a system-error sentinel (service-unavailable or
        generation-error, in ANY translation from
        SERVICE_UNAVAILABLE_ANSWER_TRANSLATIONS/GENERATION_ERROR_ANSWER_TRANSLATIONS)
        — skip that (question just asked, error returned) pair and step
        back further to the previous real answer. Without this, one
        transient Gemini error would make the next reformat request
        reformat the error message itself instead of the real legal answer
        (this really happened).
        """
        remaining = history
        while remaining:
            last = remaining[-1]
            if last.role != ChatRole.ASSISTANT:
                return None
            if self._is_system_error_turn(last):
                remaining = remaining[:-2]
                continue
            return last
        return None

    def _last_assistant_answer(self, history: list[ChatTurn]) -> str | None:
        turn = self._last_real_assistant_turn(history)
        return turn.content if turn else None

    def _resolve_retrieval_query(
        self,
        question: str,
        retrieval_query_vi: str,
        has_conversation: bool,
        has_image_attachment: bool = False,
    ) -> str:
        """The query used for retrieval and web search — see
        search_query.pick_search_query. `question` here is ALWAYS
        question_vi (see the call site in _retrieve_node).

        retrieval_query_vi used to be trusted only when the question held
        one of CONTEXT_DEPENDENT_WORDS, which missed follow-ups that just
        leave the topic out ("Công ty có bị phạt không?") and long first
        questions — both were searched word for word and found nothing.
        """
        return pick_search_query(
            question, retrieval_query_vi, has_conversation, has_image_attachment
        )

    def _maybe_start_speculative_embed(
        self, question: str, history_text: str
    ) -> None:
        """Starts embedding the ORIGINAL QUESTION immediately, running in
        the background in parallel with intent_guard (and with reading an
        attachment, if any) — instead of waiting for intent_guard to
        return question_vi and then embedding sequentially like before.
        See latency-optimization-notes.md items #7/#14.

        ONLY applies when both of the following are true — if either
        condition fails, this is skipped and _retrieve_node falls back to
        the exact same sequential path as before this optimization (no
        risk of a WRONG result, only losing the latency this was meant to
        save):
        1. The question is already in Vietnamese (guessed LOCALLY via
           langdetect, no LLM call) — guard.md guarantees question_vi
           stays VERBATIM when the question is already Vietnamese, so we
           can trust question_vi == question without waiting for
           intent_guard to confirm it.
        2. The question contains no context-dependent keyword
           (CONTEXT_DEPENDENT_WORDS) — a cheap guess that retrieval_query
           will == question. With a conversation, intent_guard may still
           fill a missing topic in (see _resolve_retrieval_query); the
           guess is then just discarded.

        _consume_speculative_embed cross-checks the REAL retrieval_query
        (once intent_guard's result is available) against the `question`
        used here before allowing the result to be used — a wrong guess
        (not LEGAL, needs a rewrite, or question_vi differs from question)
        is simply discarded, with no effect on the final answer.
        """
        self._speculative_embed = None

        if not question.strip():
            return
        if any(word in question.lower() for word in CONTEXT_DEPENDENT_WORDS):
            return
        if detect_language_offline(question) != "vi":
            return

        result: dict = {}

        def _run() -> None:
            try:
                result["vector"] = self.embedder.embed_text(question)
            except Exception as exc:  # noqa: BLE001 — see _consume_speculative_embed
                result["error"] = exc

        # A plain Thread (not ThreadPoolExecutor) + daemon=True: no need
        # for an explicit shutdown() — if the result is never consumed
        # (e.g. the question turns out to be UNSAFE/OUT_OF_SCOPE), the
        # thread just finishes on its own and exits, no resource leak.
        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        self._speculative_embed = {
            "question": question,
            "thread": thread,
            "result": result,
        }

    def _consume_speculative_embed(self, retrieval_query: str) -> list[float] | None:
        """None if there is no speculative result, or the guess was WRONG
        (the real retrieval_query doesn't match the question used to embed
        early) — in either case, _retrieve_node calls
        self.embedder.embed_text(retrieval_query) itself as before, no
        difference from before this optimization existed.
        """
        spec = self._speculative_embed
        self._speculative_embed = None

        if spec is None or spec["question"] != retrieval_query:
            return None

        spec["thread"].join()
        result = spec["result"]
        if "error" in result:
            # The speculative embed call failed (network/quota/...) — let
            # _retrieve_node retry normally through embedder.embed_text
            # (which has its own retry logic), don't raise here.
            return None

        return result.get("vector")

    def _matches_sentinel(self, answer: str, sentinel: str) -> bool:
        # Compares after normalizing whitespace (dropping extra
        # newlines/spaces the model may add) rather than an exact literal
        # comparison — but still compares the WHOLE answer (not
        # startswith), since an answer could open with exactly the
        # sentinel sentence and then go on to answer another,
        # well-grounded part of the question (a multi-part question where
        # the documents only cover one part).
        return " ".join(answer.strip().split()) == sentinel

    def _clarify_mode(self, state: RAGState) -> str:
        """ALLOW unless the feature is off or the last answer in history
        was already a clarifying question — then ANSWER_NOW, so the user is
        never asked twice in a row (the next turn must answer, stating its
        assumptions)."""
        if not self.settings.clarify_enabled:
            return ClarifyMode.OFF
        last = next(
            (
                turn
                for turn in reversed(state.get("history", []))
                if turn.role == ChatRole.ASSISTANT
            ),
            None,
        )
        if last is not None and last.status == AskStatus.CLARIFY.value:
            return ClarifyMode.ANSWER_NOW
        return ClarifyMode.ALLOW

    def _start_clarify_decision(self, state: RAGState) -> Future | None:
        """Starts GenerationService.decide_clarify on another thread, when
        this turn may ask a clarifying question — None otherwise:
        - clarifying is allowed (on, and never two in a row: _clarify_mode);
        - there are sources to judge from (documents or web results) — with
          none, the turn goes to the web or the "no data" reply, and asking
          for a detail first would only delay that;
        - the user didn't just ask to search the web ("tìm trên web giúp
          tôi" follows up a question already asked);
        - no attachments: the facts may be in the file, which only the
          answer call reads.
        """
        if self._clarify_mode(state) != ClarifyMode.ALLOW:
            return None
        if not state.get("citations") or not state.get("reference_text"):
            return None
        if state.get("wants_web_search") or state.get("attachments"):
            return None
        return _CLARIFY_DECISIONS.submit(
            self.generator.decide_clarify,
            state["question"],
            state.get("history_text", ""),
            state["reference_text"],
            state.get("language") or "Vietnamese",
            tuple(_citation_label(c) for c in state["citations"]),
        )

    def _clarified_reply(
        self, metrics: dict, settled: ClarifyDecision, usage: TokenUsage
    ) -> dict:
        """ask()'s result for a turn that asks settled.question instead of
        answering; usage = the turn's usage before the decision."""
        metrics["clarify_decision_ms"] = round(settled.elapsed_ms)
        metrics["clarified"] = True
        self._log_node("clarify")
        return {
            "answer": settled.question,
            "citations": [],
            "status": AskStatus.CLARIFY.value,
            "token_usage": usage + settled.usage,
        }

    def _settle_clarify_decision(
        self, decision: Future | None, started: float
    ) -> ClarifyDecision | None:
        """The decision, waiting for it until clarify_decision_timeout_seconds
        after `started` (time.monotonic()); None when there is none (not
        started, timed out, or failed)."""
        if decision is None:
            return None
        remaining = self.settings.clarify_decision_timeout_seconds - (
            time.monotonic() - started
        )
        try:
            return decision.result(timeout=max(remaining, 0))
        except Exception as exc:  # timeout, or decide_clarify raised
            print(f"[clarify_decision] no decision in time, answering: {exc!r}")
            return None

    def _hold_for_clarify_decision(
        self, answer_stream: Iterator[str], decision: Future | None, outcome: dict
    ) -> Iterator[str]:
        """The answer's chunks, released only once the clarify decision is
        known. If it says ask, nothing is released: outcome["question"] is
        set, the answer call is dropped, and the caller sends the question.
        outcome["decision"] holds the decision (for usage/metrics), and
        outcome["answer_first_chunk_ms"] when the answer model's first words
        came — to see in node_metrics whether waiting for the decision ever
        delays an answer.

        The answer is read on its own thread so a quick "ask" decision is
        sent at once, not after the answer model's first words (~20 s of
        thinking). Normally the decision arrives well before those, so an
        answered turn waits for nothing.

        clarify_decision_mode "before": the decision is awaited first and
        the answer stream (a generator, so its call hasn't started) is only
        read when it says answer — a clarified turn never calls the answer
        model.
        """
        if decision is None:
            yield from answer_stream
            return

        started = time.monotonic()
        if self.settings.clarify_decision_mode == "before":
            # The answer generator hasn't been advanced yet, so its Gemini
            # call hasn't started: wait for the decision first, and only
            # then start the answer — or never start it.
            settled = self._settle_clarify_decision(decision, started)
            outcome["decision"] = settled
            if settled is not None and settled.question:
                outcome["question"] = settled.question
                close = getattr(answer_stream, "close", None)
                if close is not None:
                    close()
                return
            yield from answer_stream
            return

        events: queue.Queue = queue.Queue()
        stop = threading.Event()

        def read_answer() -> None:
            # The answer generator is only ever advanced and closed on this
            # thread (a generator can't be closed from another thread while
            # it runs).
            try:
                for chunk in answer_stream:
                    if stop.is_set():
                        break
                    events.put(("chunk", chunk))
            except BaseException as exc:  # handed to the caller's thread
                events.put(("error", exc))
            finally:
                close = getattr(answer_stream, "close", None)
                if close is not None:
                    close()
                events.put(("end", None))

        threading.Thread(target=read_answer, daemon=True).start()
        decision.add_done_callback(lambda _: events.put(("decided", None)))

        held: list[str] = []
        answer_done = False
        try:
            while True:
                remaining = self.settings.clarify_decision_timeout_seconds - (
                    time.monotonic() - started
                )
                try:
                    kind, value = events.get(timeout=max(remaining, 0))
                except queue.Empty:
                    break  # out of time: answer without a decision
                if kind == "chunk" and isinstance(value, ThoughtSummary):
                    # Never part of the answer, so never held: shown while
                    # the decision is still being made.
                    yield value
                elif kind == "chunk":
                    if not held:
                        outcome["answer_first_chunk_ms"] = round(
                            (time.monotonic() - started) * 1000
                        )
                    held.append(value)
                elif kind == "end":
                    answer_done = True
                elif kind == "error":
                    raise value
                else:  # "decided"
                    break

            # Same deadline: after a timeout this doesn't wait again.
            settled = self._settle_clarify_decision(decision, started)
            outcome["decision"] = settled
            if settled is not None and settled.question:
                outcome["question"] = settled.question
                return

            yield from held
            while not answer_done:
                kind, value = events.get()
                if kind == "chunk":
                    yield value
                elif kind == "end":
                    answer_done = True
                elif kind == "error":
                    raise value
        finally:
            # Asked instead, or the caller stopped reading (e.g. the answer
            # turned out to be "no context"): let the reader drop the call.
            stop.set()

    def _extract_no_context_text(self, answer: str) -> str | None:
        """None if answer isn't the "no relevant data" case, otherwise
        returns the content after NO_CONTEXT_MARKER (already translated
        into the answer's language, written by the model itself — see rule
        #1 in GENERATION_SYSTEM_PROMPT). Replaces the old approach of
        matching a single fixed Vietnamese sentence VERBATIM — the old
        approach broke as soon as the answer needed to be written in
        another language, since the model would translate that whole
        sentence too.
        """
        stripped = answer.strip()
        if not stripped.startswith(NO_CONTEXT_MARKER):
            return None
        return stripped[len(NO_CONTEXT_MARKER) :].strip()

    def _strip_stray_no_context_marker(self, answer: str) -> str:
        """A code-level safety net for rule #1 in
        GENERATION_SYSTEM_PROMPT: the marker is only valid as the WHOLE
        answer (that case is already handled separately in
        _extract_no_context_text, this function doesn't touch it). If the
        model still slips in "{NO_CONTEXT_MARKER}" somewhere AFTER already
        writing a real answer (this really happened: the model correctly
        summarized an attachment and then appended
        "<<NO_CONTEXT>> I couldn't find..." at the end because the looked-up
        documents were unrelated, even though the attachment was already
        enough to answer) — cut off everything from that marker onward, so
        this meaningless apology never reaches the user.
        """
        idx = answer.find(NO_CONTEXT_MARKER)
        if idx <= 0:
            return answer
        return answer[:idx].rstrip()

    def _is_generation_error(self, answer: str) -> bool:
        # GenerationService catches its own exceptions (Gemini
        # errors/quota exhausted/network loss) and returns this sentence
        # instead of raising — we need to recognize it so we don't
        # mistakenly report "answered" status for a system error, and so
        # the FE can show a "Retry" button in the right place (see
        # AskStatus.ERROR). The answer could be ANY translation (see
        # GENERATION_ERROR_ANSWER_TRANSLATIONS), not just the default one.
        return any(
            self._matches_sentinel(answer, translation)
            for translation in GENERATION_ERROR_ANSWER_TRANSLATIONS.values()
        )

    def _extract_cited_indices(self, answer: str) -> list[int]:
        """Returns the n numbers from "[[n]]" markers appearing in answer,
        in first-appearance order, with no duplicates.
        """
        seen: set[int] = set()
        ordered: list[int] = []
        for match in CITATION_MARKER_RE.finditer(answer):
            n = int(match.group(1))
            if n not in seen:
                seen.add(n)
                ordered.append(n)
        return ordered

    def _filter_used_citations(
        self,
        answer: str,
        citations: list[Citation],
        has_attachments: bool = False,
    ) -> list[Citation]:
        cited_indices = self._extract_cited_indices(answer)

        if not cited_indices:
            if has_attachments:
                # Very different from the no-attachment branch below:
                # having an attachment means the answer could be based
                # ENTIRELY on the file/image, without using any looked-up
                # document — "no '[[n]]' marker" here is a REAL signal (per
                # the new rule in system.md: if it's not used, no marker is
                # inserted), not the model forgetting to add one. Keeping
                # the top-K here would show wrong citations (this really
                # happened — see history), so it must return empty.
                if citations:
                    print(
                        "[citation] Không có marker '[[n]]' và có đính kèm -> "
                        "coi như câu trả lời không dùng citation nào"
                    )
                return []
            if citations:
                print("[citation] Không tìm thấy marker '[[n]]' nào trong answer, giữ nguyên top-K citations")
            return citations

        by_index = {c.index: c for c in citations}
        used = [by_index[n] for n in cited_indices if n in by_index]

        if not used:
            # There's a marker but it doesn't match any known citation
            # (the model made up an n outside the DOCUMENT range provided)
            # — keep the top-K so citations aren't lost entirely; treat
            # this as a case worth monitoring/QA-ing further.
            print("[citation] Marker '[[n]]' không khớp citation nào, giữ nguyên top-K citations")
            return citations

        return used

    def _maybe_start_conditions_search(self, question: str, history_text: str) -> None:
        """Starts the conditions search in the background, alongside the
        intent guard (like _maybe_start_speculative_embed): a lite call
        writes a query for a condition about the person the question is
        about (ConditionsQueryService — e.g. "độ tuổi chịu trách nhiệm
        hình sự"), then that query is embedded and its closest chunks
        fetched by vector. _conditions_hits picks from them in
        _retrieve_node. Off when retrieval_conditions_top_k is 0. Never
        delays or fails a turn: a turn that isn't LEGAL just never reads
        it; a slow or failed one adds nothing."""
        self._conditions_search = None
        limit = self.settings.retrieval_conditions_top_k
        if limit <= 0 or not question.strip():
            return
        result: dict = {"query": "", "found": [], "usage": TokenUsage()}

        def _run() -> None:
            try:
                query, usage = self.conditions_query.write(question, history_text)
                result["query"], result["usage"] = query, usage
                if not query:
                    return
                # Its own EmbeddingService: last_usage is per instance,
                # and the main thread embeds at the same time.
                vector = self.conditions_embedder.embed_text(query)
                result["usage"] = usage + self.conditions_embedder.last_usage
                # A few more than `limit`: clauses of one article come apart.
                result["found"] = self.es_store.knn_search(vector, k=limit * 3)
            except Exception as exc:  # noqa: BLE001 — an extra, never fatal
                print(f"[retrieve] conditions search failed, skipped: {exc}")

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        self._conditions_search = {"thread": thread, "result": result}

    def _conditions_hits(
        self, hits: list[tuple[dict, float]]
    ) -> tuple[list[tuple[dict, float]], TokenUsage]:
        """The articles from the conditions search
        (_maybe_start_conditions_search) to add after the main results, so
        the decision and the answer see e.g. the age of criminal
        responsibility next to the article on the act — and its usage.

        Waits for it at most conditions_query_timeout_seconds (it normally
        finished during the guard). Only the retrieval_conditions_top_k
        closest articles are looked at (by vector: knn_search's score says
        how close a chunk is, unlike RRF), each kept only if close enough
        (retrieval_conditions_min_similarity — the corpus may not have the
        condition at all) and not already among `hits` (the main search
        found it: nothing to add, rather than the next, weaker one)."""
        search = getattr(self, "_conditions_search", None)
        self._conditions_search = None
        if search is None:
            return [], TokenUsage()
        search["thread"].join(timeout=self.settings.conditions_query_timeout_seconds)
        if search["thread"].is_alive():
            print("[retrieve] conditions search still running, skipped")
            return [], TokenUsage()
        result = search["result"]
        query, found = result["query"], result["found"]
        if not query:
            return [], result["usage"]
        limit = self.settings.retrieval_conditions_top_k
        seen = {_article_key(source) for source, _ in hits}
        closest: list[tuple[dict, float]] = []
        for source, score in found:
            if _article_key(source) not in {_article_key(s) for s, _ in closest}:
                closest.append((source, score))
            if len(closest) >= limit:
                break
        extra = [
            (source, score)
            for source, score in closest
            if score >= self.settings.retrieval_conditions_min_similarity
            and _article_key(source) not in seen
        ]
        print(
            f"[retrieve] conditions query={query[:80]!r} closest="
            f"{[(_article_key(s)[1], round(sc, 3)) for s, sc in closest]} "
            f"added={[_article_key(s)[1] for s, _ in extra]}"
        )
        return extra, result["usage"]

    def _with_amendments(
        self, hits: list[tuple[dict, float]]
    ) -> list[tuple[dict, float]]:
        """`hits` with the amendments in force of the articles found, and
        without the text they replaced (amendment_resolver.py). An extra:
        a failure leaves the hits as they are."""
        limit = self.settings.retrieval_amendments_max_units
        if limit <= 0:
            return hits
        try:
            resolved = resolve_amendments(
                hits,
                self.es_store,
                max_units=limit,
                max_reverse_articles=self.settings.retrieval_amendments_max_articles,
            )
        except Exception as exc:  # noqa: BLE001 — never fatal
            print(f"[retrieve] amendments lookup failed, skipped: {exc}")
            return hits
        if resolved is not hits:
            print(
                "[retrieve] with amendments: "
                f"{[_article_key(source)[1] for source, _ in resolved]}"
            )
        return resolved

    def _expand_hits_to_full_articles(
        self,
        hits: list[tuple[dict, float]],
    ) -> list[tuple[dict, float]]:
        """Reassembles the FULL content of an Điều (article) for every hit
        at the "clause"/"point" level (a long article that LegalChunker
        split up for more accurate embedding — see legal_chunker.py),
        instead of feeding the disjointed fragments that hybrid_search/
        rerank happened to rank highly straight into the prompt.

        Only runs AFTER hits have gone through rerank + threshold
        filtering (the final, small set, sized exactly retrieval_top_k) —
        so it only needs EXACTLY ONE Elasticsearch call
        (get_chunks_by_parent_ids folds every matched article into a
        single `terms` query) no matter how many hits/articles matched, no
        multiplying round-trips by count. See
        latency-optimization-notes.md — the added cost here is just one
        local ES query (single-digit ms), negligible next to embed/generate.

        Several hits can belong to the same article (e.g. 2 different
        points of Điều 3 both making the top-k) — only keep EXACTLY ONE
        assembled block per parent_id, at the position of its first
        occurrence, so the same content isn't duplicated in the prompt.
        """
        parent_ids = [
            source.get("metadata", {}).get("parent_id")
            for source, _ in hits
            if source.get("metadata", {}).get("parent_id")
        ]

        if not parent_ids:
            return hits

        groups = self.es_store.get_chunks_by_parent_ids(parent_ids)

        expanded: list[tuple[dict, float]] = []
        seen_parent_ids: set[str] = set()

        for source, score in hits:
            parent_id = source.get("metadata", {}).get("parent_id")

            if not parent_id:
                expanded.append((source, score))
                continue

            if parent_id in seen_parent_ids:
                continue

            seen_parent_ids.add(parent_id)
            siblings = groups.get(parent_id) or [source]
            merged_source = self._merge_article_chunks(siblings, fallback=source)
            notes = (source.get("metadata") or {}).get("amendment_notes")
            if notes:
                merged_source = {
                    **merged_source,
                    "metadata": {**merged_source["metadata"], "amendment_notes": notes},
                }
            expanded.append((merged_source, score))

        return expanded

    def _merge_article_chunks(self, chunks: list[dict], fallback: dict) -> dict:
        """Reassembles several child chunks (sharing one `parent_id`) back
        into the article's original text, in `chunk_index` order (the
        order IngestionService numbered them in at ingest time — which
        MATCHES the order they appear in the source text, since
        LegalChunker always emits chunks sequentially, see
        ingestion_service.py).

        Each child chunk (see LegalChunker._split_article_into_child_chunks/
        _split_clause_into_point_chunks) repeats the Điều heading line (and
        the Khoản heading line too, for a "point"-level chunk) at the start
        of its content — these repeated lines must be dropped while
        merging, keeping each heading exactly once.
        """
        valid_chunks = [chunk for chunk in chunks if chunk.get("content")]

        if not valid_chunks:
            return fallback

        sorted_chunks = sorted(
            valid_chunks,
            key=lambda chunk: chunk.get("metadata", {}).get("chunk_index", 0),
        )

        lines: list[str] = []
        last_clause_heading: str | None = None

        for chunk in sorted_chunks:
            content_lines = chunk["content"].splitlines()

            if not content_lines:
                continue

            if not lines:
                lines.append(content_lines[0])

            body_lines = content_lines[1:]
            level = chunk.get("metadata", {}).get("chunk_level")

            if level == "point" and body_lines:
                clause_heading = body_lines[0]
                rest_lines = body_lines[1:]

                if clause_heading != last_clause_heading:
                    lines.append(clause_heading)
                    last_clause_heading = clause_heading

                lines.extend(rest_lines)
            else:
                lines.extend(body_lines)
                last_clause_heading = None

        merged_metadata = sorted_chunks[0].get("metadata", {}).copy()
        # An item of an amending law is one clause (or point) of it, and
        # the number is what names it ("Khoản 22 Điều 1"). An article's
        # chunks are its different clauses.
        if not merged_metadata.get("amends_articles"):
            merged_metadata["clause"] = None
            merged_metadata["point"] = None
        merged_metadata["chunk_level"] = "article_full"

        return {
            "content": "\n".join(lines),
            "metadata": merged_metadata,
        }

    def _build_reference(
        self,
        hits: list[tuple[dict, float]],
    ) -> tuple[str, list[Citation]]:
        reference_blocks: list[str] = []
        citations: list[Citation] = []
        today = today_in_vietnam()

        for index, (source, score) in enumerate(hits, start=1):
            content = source["content"]
            metadata = source["metadata"]
            label = self.citation_formatter.format_label(metadata)
            # Số hiệu / ngày hiệu lực / tình trạng hiệu lực, when the admin
            # entered them — see document_validity.py and system.md rule 3a.
            validity = "".join(
                f"{line}\n" for line in validity_lines(metadata, today)
            )

            reference_blocks.append(
                f"--- TÀI LIỆU {index} (điểm: {score:.4f}) ---\n"
                f"Nguồn: {label}\n"
                f"{validity}"
                f"Nội dung: {content}\n"
            )

            citations.append(
                Citation(
                    index=index,
                    text=label,
                    content=content,
                    document_title=metadata.get("document_title"),
                    article=metadata.get("article"),
                    clause=metadata.get("clause"),
                    point=metadata.get("point"),
                    source_file=metadata.get("source_file"),
                    document_id=metadata.get("document_id"),
                    score=score,
                    page=metadata.get("page"),
                    document_number=metadata.get("document_number"),
                    issued_date=metadata.get("issued_date"),
                    effective_date=metadata.get("effective_date"),
                    expired_date=metadata.get("expired_date"),
                    validity_status=(
                        effective_status(metadata, today)
                        if any(metadata.get(key) for key in VALIDITY_METADATA_KEYS)
                        else None
                    ),
                    replaced_by=metadata.get("replaced_by"),
                )
            )

        return "\n".join(reference_blocks), citations
