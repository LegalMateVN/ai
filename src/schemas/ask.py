from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from src.core.gemini_provider import GeminiProvider
from src.schemas.token_usage import TokenUsage


# The request says nothing about thinking (an older client, the evals), as
# opposed to None: the admin's "automatic". AskService turns it into
# answer_default_thinking_level.
UNSET_THINKING_LEVEL = "unset"


class ChatRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class AttachmentInput(BaseModel):
    # object_key points to a file NestJS has already uploaded to Minio (a
    # shared bucket — see ai/src/services/minio_service.py) — the AI
    # service downloads the bytes itself using this key, instead of
    # receiving bytes/base64 over HTTP, to avoid bloating the payload
    # between the two services (see AttachmentService.resolve).
    object_key: str = Field(..., alias="objectKey")
    file_name: str = Field(..., alias="fileName")
    mime_type: str = Field(..., alias="mimeType")
    # Text NestJS already resolved AT ATTACHMENT TIME (see
    # api/attachments.py::resolve_attachment, called when the file is
    # picked, before the message is sent) — when present,
    # AttachmentService.resolve() skips the download + parse/OCR step
    # entirely (slow for scanned PDFs) and uses this text directly. Doesn't
    # apply to images (an image always needs its real bytes downloaded at
    # generate time). Alias MUST be "extractedText" — that's the field
    # name NestJS actually sends (AskAttachment.extractedText /
    # ChatAttachment.extractedText on that side); it was previously
    # "resolvedText", a mismatch that silently made this field always None
    # and defeated the whole skip-reparsing optimization.
    resolved_text: str | None = Field(None, alias="extractedText")


class Citation(BaseModel):
    # The original "DOCUMENT n" block number (see
    # AskService._build_reference) — stable for the whole question-answer
    # turn, used to match the "[[n]]" marker the model inlines in the
    # answer to this exact citation, INDEPENDENT of its position in the
    # returned `citations` array (which can be filtered/reordered). Reset
    # to 1 for EVERY turn's own retrieval — NOT a globally stable id across
    # the session (see _last_assistant_citations, which relies on this only
    # ever being reused against markers copied from that SAME turn).
    index: int
    text: str
    content: str
    document_title: str | None = None
    article: str | None = None
    clause: str | None = None
    point: str | None = None
    source_file: str | None = None
    document_id: int | None = None
    score: float
    # The page the chunk starts on (see LegalChunker), 1-indexed to match
    # how the FE's pdf.js viewer numbers pages. None for TXT/DOCX sources
    # (ParsedPage.page_number is only set by PdfParser) and for documents
    # ingested before this field existed. Only used as a FALLBACK on the
    # FE side — a scanned PDF has no text layer for the viewer to search,
    # so it can't find the exact passage and instead jumps to this page
    # (see pdf-citation-viewer.tsx); a normal PDF/DOCX/TXT still gets the
    # precise in-page highlight via text matching, this field is ignored.
    page: int | None = None
    # Validity of the cited document (see services/document_validity.py),
    # copied from chunk metadata. None for documents ingested before these
    # fields existed. validity_status is the status as of the answer
    # (an expiry date already passed counts as "expired").
    document_number: str | None = None
    issued_date: str | None = None
    effective_date: str | None = None
    expired_date: str | None = None
    validity_status: str | None = None
    replaced_by: str | None = None
    # "internal" for a chunk of the legal document store, "web" for a web
    # search result (the store had nothing — see AskService._web_search_node).
    # A web citation has no document_id; the FE opens `url` instead and
    # labels it as a web source.
    source_type: str = "internal"
    url: str | None = None
    # Host of `url` without "www." (e.g. "thuvienphapluat.vn").
    site: str | None = None


class ChatTurn(BaseModel):
    role: ChatRole
    content: str
    # Attachments sent WITH THIS past turn (see AttachmentInput) — resent
    # by NestJS as part of `history` (see chat-messages.service.ts::
    # getRecentHistory) so a follow-up question that doesn't re-attach the
    # file still has access to it (AskService keeps no memory of its own
    # across requests, see ask_service.py). Empty for assistant turns and
    # user turns with no attachment.
    attachments: list[AttachmentInput] = []
    # Citations THIS assistant turn's answer actually used (see
    # ChatMessage.citations on the Nest side) — only meaningful on
    # role="assistant" turns. Needed to re-attach the right sources when a
    # LATER turn reformats this answer's text (see
    # AskService._last_assistant_citations) — a reformat does its own
    # generation call with no new retrieval, so it has no citations of its
    # own unless we carry these forward. Empty for user turns.
    citations: list[Citation] = []
    # AskStatus value THIS past assistant answer ended with ("answered",
    # "unsafe", "out_of_scope"...), resent by NestJS from
    # ChatMessage.status. Lets AskService count how many times in this
    # session the user already got the same kind of refusal (see
    # AskService._count_previous_status) so a repeated question gets a
    # fuller, different reply. None for user turns and for answers saved
    # before the backend stored a status.
    status: str | None = None


class Persona(StrEnum):
    # Who is asking, as the backend knows from the account (never from the
    # question): a client gets the legal assistant only; a lawyer also gets
    # tools over their own data (fe-be staff-ai-assistant.md).
    CLIENT = "client"
    LAWYER = "lawyer"
    ADMIN = "admin"


class AskLink(BaseModel):
    # A portal page a staff_data answer points to ("Xem chi tiết"), as a
    # path of fe-be's web portal (e.g. "/lawyer/earnings"); the backend
    # only keeps portal paths, the app maps them to its screens.
    label: str
    href: str


class PracticeAreaOption(BaseModel):
    # One of the backend's PracticeAreas rows (fe-be
    # phase2-data-model.md §3.1). NestJS sends the whole list with every
    # question so intent_guard can tag which area the question belongs to
    # (see IntentClassification.practice_area) — the backend then suggests
    # lawyers practicing in that area when the answer is no_context
    # (step 9). Only the slug comes back; the AI service never stores this
    # list.
    slug: str
    name: str


class AskIntent(StrEnum):
    LEGAL = "LEGAL"
    # A question about the platform's lawyers (who practises X, who is
    # online, free times, prices...) — answered from live data by
    # LawyerAssistantService instead of the legal corpus (step 9).
    LAWYER = "LAWYER"
    # How to use LegalMateVN itself (sign up, top up, book, cancel, withdraw,
    # become a lawyer...) — answered by PlatformGuideService from the
    # hand-written guide, not the legal corpus.
    GUIDE = "GUIDE"
    # A lawyer (later an admin) asking about their own data on the platform
    # — schedule, clients, earnings... (fe-be staff-ai-assistant.md). Only
    # offered to the guard when AskRequest.persona isn't "client"; answered
    # by StaffAssistantService from the backend's /assistant-data routes.
    MY_DATA = "MY_DATA"
    UNSAFE = "UNSAFE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    PROMPT_INJECTION = "PROMPT_INJECTION"
    # The guard couldn't classify due to a system error (Gemini out of
    # quota/network down...), not because the question is genuinely out of
    # scope — kept separate from OUT_OF_SCOPE so the user gets the right
    # message.
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"


class AskStatus(StrEnum):
    ANSWERED = "answered"
    # The model asked back (one or more questions) instead of answering, because
    # a missing fact would change the legal conclusion (see
    # GenerationService ClarifyMode). The next turn is the user's reply and
    # must be answered — never two clarifications in a row.
    CLARIFY = "clarify"
    NO_CONTEXT = "no_context"
    # Answered by LawyerAssistantService from live lawyer data (see
    # AskIntent.LAWYER) — AskResponse.lawyers lists the lawyers it named.
    LAWYER_INFO = "lawyer_info"
    # Answered by PlatformGuideService (see AskIntent.GUIDE).
    GUIDE = "guide"
    # Answered by StaffAssistantService from the asker's own data (see
    # AskIntent.MY_DATA) — AskResponse.links lists the pages it points to.
    STAFF_DATA = "staff_data"
    UNSAFE = "unsafe"
    OUT_OF_SCOPE = "out_of_scope"
    PROMPT_INJECTION = "prompt_injection"
    ERROR = "error"
    SERVICE_UNAVAILABLE = "service_unavailable"


class AskRequest(BaseModel):
    question: str
    history: list[ChatTurn] = []
    # Rolling summary of the turns of this session that are no longer in
    # `history` — kept by the backend per chat session and updated in the
    # background through /summarize-history. Put before the recent turns
    # in every prompt that reads the conversation (see
    # src/services/chat_history.py). None for a new session or an older
    # caller: the recent turns are then the only memory.
    history_summary: str | None = None
    # Target word count for the answer — set from the admin-chosen length
    # preset (ThinkingLevel.targetWords on the backend), used to build the
    # length-guidance sentence (see
    # GenerationService._build_length_guidance). NO LONGER derived from a
    # token count — see max_output_tokens below.
    target_words: int = 300
    # The SAFE TOTAL token cap for one turn (max_output_tokens) —
    # thinking_config uses AUTOMATIC (thinking_budget=-1, letting Gemini
    # decide how much to think on its own, no separate cap enforced
    # anymore — real benchmarking showed a hard cap easily cuts the
    # model's thinking off mid-way). max_output_tokens remains the ONLY
    # cap, and is what PREVENTS the answer itself from being truncated
    # when thinking uses a lot — it must be generous enough (see
    # ThinkingLevel.maxOutputTokens, floor of 4096). Does NOT count
    # prompt_tokens — that's determined by the document/history content,
    # there's no way to "limit" it via an API parameter.
    max_output_tokens: int = 2048
    # Answer style — a FIXED ENUM ("neutral"/"formal"/"friendly", see
    # GenerationService.STYLE_PROMPT_FRAGMENTS), NOT free text like before
    # (prompt-injection risk through an admin-authored field). ALWAYS
    # appended to the automatic length guidance, never replaces it. None =
    # "neutral".
    style_key: str | None = None
    # File/image(s) the user attached to the CURRENT question — used in
    # BOTH the intent_guard step (classification takes attachment content
    # into account, see IntentGuardService.classify) AND generate (see
    # AskService._generate_node). Does NOT affect retrieval
    # (hybrid_search/rerank is based on the question only). Empty = exact
    # same behavior as before this feature existed.
    attachments: list[AttachmentInput] = []
    # Which Gemini channel to call (AI Studio API key or Vertex AI/GCP
    # credit) — NestJS resolves this from the GeminiProviderSettings table
    # (admin changes it live) and sends it with every request. None = use
    # the AI service's static default_gemini_provider (see
    # src/core/config.py), only happens with an older caller that doesn't
    # send this field.
    gemini_provider: GeminiProvider | None = None
    # Name of the Gemini model actually used to answer (e.g.
    # "gemini-2.5-flash", "gemini-3.8-flash") — chosen SEPARATELY per
    # provider by the admin on the management page
    # (GeminiProviderSettings.aiStudioModel/vertexAiModel), NestJS resolves
    # the model matching the chosen gemini_provider and sends it along.
    # None = use the static default_gemini_model (only happens with an
    # older caller that doesn't send this field).
    gemini_model: str | None = None
    # The practice areas intent_guard may pick from (see
    # PracticeAreaOption). Empty = no tagging, practice_area always comes
    # back None (an older caller that doesn't send this field).
    practice_areas: list[PracticeAreaOption] = []
    # See Persona. "client" (the default) is also what an older caller that
    # doesn't send it gets.
    persona: Persona = Persona.CLIENT
    # The asker's display name, from the signed-in account (never from the
    # question) — the AI calls them by it and answers "what's my name" with
    # it. None = an older caller that doesn't send it.
    asker_name: str | None = None
    # Signed by the backend for this account and this question, good for 5
    # minutes and only on its /assistant-data routes — how
    # StaffAssistantService reads the asker's data. Never the user's login
    # token. None for a client.
    data_token: str | None = Field(default=None, repr=False)
    # Gemini's own thinking level for the answer call — the chosen
    # ThinkingLevel row's geminiThinkingLevel on the backend. null (the row
    # is set to automatic) = automatic thinking (thinking_budget=-1). Left
    # out (an older caller) = ANSWER_DEFAULT_THINKING_LEVEL: see
    # requested_thinking_level.
    thinking_level: Literal["minimal", "low", "medium", "high"] | None = None

    @property
    def requested_thinking_level(self) -> str | None:
        """thinking_level, or UNSET_THINKING_LEVEL when the request leaves
        the field out: null is a choice (automatic), absence isn't."""
        if "thinking_level" not in self.model_fields_set:
            return UNSET_THINKING_LEVEL
        return self.thinking_level


class BookingDraft(BaseModel):
    # A booking the lawyer assistant filled in from the conversation and
    # checked against the live data (LawyerDirectoryClient.prepare_booking)
    # — the chat turns it into a pre-filled booking form (step 9c). Never
    # a booking: the user still confirms it in fe-be's booking panel.
    lawyer_slug: str
    lawyer_name: str
    service_id: int
    service_name: str
    # Whether the service may also be held as a call — the user picks
    # messages only, or messages plus a call, in the booking panel.
    allows_call: bool
    duration_minutes: int
    price: int
    mode: str  # "scheduled" | "instant"
    # UTC ISO start of a scheduled booking; None for an instant one.
    start_at: str | None = None
    problem_description: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = []
    status: AskStatus
    token_usage: TokenUsage = TokenUsage()
    # Language detected from the question (e.g. "Vietnamese", "English") —
    # NestJS passes this exact value back when calling /titles so the
    # conversation title is also in that language, without detecting it
    # again.
    language: str = "Vietnamese"
    # Slug of the practice area (one of AskRequest.practice_areas) the
    # question belongs to, or None when it isn't a legal question / matches
    # none of them — see IntentClassification.practice_area.
    practice_area: str | None = None
    # Slugs of the lawyers a lawyer_info answer names, in order — the chat
    # shows a card for each. Empty for every other status.
    lawyers: list[str] = []
    # The booking a lawyer_info answer pre-filled, if the user asked to book
    # — see BookingDraft. None for every other answer.
    booking: BookingDraft | None = None
    # Pages a staff_data answer points to, see AskLink. Empty otherwise.
    links: list[AskLink] = []
    # This turn's id — the key of its node_metrics.jsonl rows and log
    # lines. The backend stores it with the answer so a 👍/👎 can be traced
    # back to the turn. The stream sends it in the "done" event.
    request_id: str | None = None
