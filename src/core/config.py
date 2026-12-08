from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from src.core.gemini_provider import GeminiProvider


class Settings(BaseSettings):
    app_name: str = "LegalMateVN AI Service"
    app_env: str = "development"
    app_host: str = "localhost"
    app_port: int = 8000

    ocr_lang: str = "vie+eng"
    pdf_text_min_chars: int = 20
    # A scanned page with less text than this is OCRed anyway: its text
    # layer is only what was stamped on it (a digital signature is ~150).
    pdf_scan_text_max_chars: int = 500
    tesseract_cmd: str | None = None
    poppler_path: str | None = None

    # Required when a request uses the AI_STUDIO provider (the default).
    # The VERTEX_AI provider doesn't need this key — it authenticates via
    # ADC (gcloud auth application-default login) or
    # GOOGLE_APPLICATION_CREDENTIALS — see build_genai_client
    # (src/core/genai_client.py).
    gemini_api_key: str | None = None
    # Provider used when the caller (NestJS) doesn't send a gemini_provider
    # field — preserves old behavior for requests/scripts that haven't been
    # updated. NestJS resolves the real provider from the
    # GeminiProviderSettings table (admin changes it live, no AI service
    # redeploy needed) and sends it with every /ask, /titles request — see
    # AskRequest.gemini_provider, GenerateTitleRequest.gemini_provider.
    default_gemini_provider: GeminiProvider = GeminiProvider.AI_STUDIO
    # Only needed when a request uses the VERTEX_AI provider — the project
    # must have the Vertex AI API enabled + ADC auth on the machine/server
    # running this service.
    gcp_project_id: str | None = None
    gcp_location: str = "us-central1"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    embedding_max_retries: int = 5
    embedding_initial_retry_seconds: int = 20

    guard_max_retries: int = 3
    guard_initial_retry_seconds: int = 5

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str
    postgres_user: str
    postgres_password: str
    postgres_vector_dimensions: int = 768

    elasticsearch_url: str = "http://localhost:9200"
    elasticsearch_index: str = "legal_hybrid_index"

    minio_endpoint: str = "localhost:9000"
    minio_access_key: str
    minio_secret_key: str
    minio_bucket: str = "legal-documents"
    minio_secure: bool = False

    # Model used when the caller (NestJS) doesn't send a gemini_model field
    # in the request — the real value is chosen SEPARATELY per provider by
    # the admin on the management page
    # (GeminiProviderSettings.aiStudioModel/vertexAiModel), sent with every
    # /ask, /titles request, taking effect immediately without an AI
    # service redeploy — see GenerationService.
    default_gemini_model: str = "gemini-3.8-flash"
    # A DEDICATED model for intent_guard — it used to share
    # default_gemini_model (the model the admin picks for answer QUALITY),
    # but classifying LEGAL/UNSAFE/OUT_OF_SCOPE + translating the question
    # doesn't need a model as strong as the main answer model, while this
    # node runs on 100% of requests and always sits at the front of the
    # pipeline (blocking every node after it) — see
    # latency-optimization-notes.md, which measured intent_guard taking
    # ~2.8s (p50)/8.1s (p90) per request. Switching to the "-lite" version
    # is significantly faster, with no effect on final answer quality
    # (that model is untouched). AskService still allows overriding this
    # via IntentGuardService's model parameter if ever needed later.
    intent_guard_model: str = "gemini-3.5-flash-lite"
    generation_temperature: float = 0.3
    # The answer's thinking when the request names none (an older client,
    # the evals; fe-be always sends the admin's choice): a level — never
    # "automatic" — with room for it. Automatic thinking with 8192 tokens
    # ran out of them in 14 of 60 measured answers, 2 of which were the
    # rest of the thought; medium with 16384, in none. "" = automatic.
    answer_default_thinking_level: str = "medium"
    answer_default_min_output_tokens: int = 16384
    # Conversation memory (see src/services/chat_history.py): the backend
    # sends a rolling summary of the older turns (AskRequest.history_summary)
    # plus the recent turns verbatim. The prompt keeps the last
    # chat_history_window_pairs question/answer pairs word for word. The
    # summary is updated in batches of 2 pairs, so the backend may also
    # send up to chat_history_pending_pairs more pairs that left the window
    # but are not in the summary yet — those are kept too, so no turn falls
    # between the summary and the window.
    chat_history_window_pairs: int = 3
    # Ask a clarifying question (status "clarify") when a missing
    # fact would change the legal conclusion. Never twice in a row. False =
    # always answer straight away.
    clarify_enabled: bool = True
    # The clarify decision (GenerationService.decide_clarify) is its own
    # call, returning JSON. Model: empty = intent_guard_model (the fast
    # lite model), "answer" = the turn's answer model (what it used before
    # ai-upgrade-plan.md F4), or any model name. Measured on Vertex (F4):
    # the lite model with no thinking catches more ambiguous questions than
    # the answer model thinking automatically, in ~1 s instead of ~8 s.
    clarify_decision_model: str = ""
    # 0 = no thinking; -1 = automatic. Thinking counts against the token
    # cap below; a truncated reply just means "answer now". Automatic was
    # picked in LegalMateVN/ai#36: with the multi-fact prompt, no thinking
    # ignored the common-sense value rule (asked a motorbike's price) and
    # once wrote Vietnamese without diacritics; ~6 s instead of ~1.5 s.
    clarify_decision_thinking_budget: int = -1
    clarify_decision_max_output_tokens: int = 16384
    # "parallel": the answer call starts alongside the decision and its
    # opening is held back until the decision is known (an "ask" drops it).
    # "before": the decision runs first and the answer call starts only if
    # it says answer — a clarified turn spends no answer tokens, an
    # answered one waits for the decision first.
    clarify_decision_mode: Literal["parallel", "before"] = "parallel"
    # /ask/stream: ask the answer model for its thought summaries
    # (include_thoughts) and send each one's heading as a "status" event,
    # so the 10-40 s the model thinks shows what it is working on next to
    # the spinner instead of a bare spinner. Doesn't change the answer.
    stream_thought_summaries: bool = True
    # How long the turn waits for the decision (from when it starts); past
    # it the turn answers without one.
    clarify_decision_timeout_seconds: float = 30.0
    # Default HTTP timeout of every Gemini call (the shared genai.Client):
    # the longest wait for data. For a streamed answer that is the wait
    # between two chunks, so a stalled stream ends with the usual error
    # answer instead of leaving the user on a spinner. Calls that set their
    # own timeout (the clarify decision, the conditions query) keep it.
    gemini_request_timeout_seconds: float = 120.0
    # How long Gemini itself may take for a whole call. The SDK otherwise
    # sends the timeout above as this deadline too (X-Server-Timeout), and
    # an answer still being written was cut off with a 504 at 120 s.
    gemini_server_timeout_seconds: int = 600
    chat_history_pending_pairs: int = 1
    # intent_guard runs on every question, so it only gets the summary and
    # the last few pairs, each answer cut short.
    intent_guard_history_pairs: int = 2
    intent_guard_history_answer_chars: int = 600
    # /summarize-history: the rolling summary's target length (the prompt
    # asks for at most this many words) and its token cap. Vietnamese runs
    # about 1.6 tokens a word on Gemini (measured: 274 words = 442 tokens)
    # and the model overshoots the word target by 10-20%, so 500 words is
    # ~1k tokens, plus up to 256 of thinking (intent_guard_thinking_budget)
    # — 2048 leaves room so a long summary is never cut mid-sentence. At
    # 500 words the summary adds ~1k tokens to each answer prompt (7-9k).
    history_summary_max_words: int = 500
    history_summary_max_output_tokens: int = 2048

    # max_output_tokens cap for the SECONDARY LLM nodes (not the main
    # answer-generation node — that one uses ThinkingLevel.maxOutputTokens,
    # admin-configured at runtime, see GenerationService.generate_answer).
    # Just needs a static cap to stop Gemini producing more output than
    # expected (wasting tokens/money/latency) if the model drifts off track
    # — no need for the admin to tune it at runtime like the main node.
    #
    # intent_guard's JSON response has a question_vi field containing the
    # user's question translated VERBATIM (not a short fixed output) — the
    # FE doesn't limit question length, so a generous cap is needed so a
    # long question (a multi-sentence description of a situation) doesn't
    # get cut off mid-JSON. A mid-cut -> json.loads() fails -> falls into
    # the fail-closed branch (SERVICE_UNAVAILABLE) even for a valid
    # question.
    intent_guard_max_output_tokens: int = 2048
    # intent_guard is the only node in this group that does NOT fully
    # disable thinking (thinking_budget=0) — before max_output_tokens was
    # capped, this node always implicitly used Gemini's default thinking,
    # which may have contributed to classification accuracy on ambiguous
    # questions (e.g. a casually-phrased labor-law question — see the old
    # fix(intent_guard) commit). A SMALL budget is set instead of 0 to keep
    # that benefit, while staying small enough relative to
    # intent_guard_max_output_tokens to avoid repeating the bug where JSON
    # got cut off mid-way (thinking eating the whole cap), which once
    # caused a valid question to fail closed.
    intent_guard_thinking_budget: int = 256
    # Same idea: a rewritten question can be long if it folds in a lot of
    # conversation history context, not just a short single sentence.
    rewrite_max_output_tokens: int = 1024
    title_max_output_tokens: int = 64
    # A reformat can be as long as the original answer (the user is only
    # changing format/language, not the content's length), so it shares
    # the same cap as generate_answer's default instead of the short limit
    # used by other nodes.
    reformat_max_output_tokens: int = 2048
    # Model + sampling for the GENERATED replies that replaced the old
    # fixed fallback sentences (unsafe / out of scope / greeting / prompt
    # injection / no data — see GenerationService.compose_response_stream).
    # Empty model = reuse intent_guard_model (a fast "lite" model: these
    # replies are short and need no retrieval). A higher temperature than
    # the legal answers so a repeated question doesn't get a word-for-word
    # repeat of the last reply. 0.8 gave the lite model typos and stray
    # English words ("nhưng ng sad là…", "hợp hợp pháp") in live tests;
    # 0.5 still varies the wording.
    response_composer_model: str = ""
    response_composer_temperature: float = 0.5
    response_composer_max_output_tokens: int = 1024
    # The lite model rejects thinking_budget=0 (400 INVALID_ARGUMENT), so
    # use the same small budget as intent_guard — well under the output
    # cap above, so hidden thinking can't eat the visible reply.
    response_composer_thinking_budget: int = 256
    # How many recent history messages (and how many characters of each)
    # the composer sees — enough to notice "I already said this" without
    # paying for whole legal answers.
    response_composer_history_messages: int = 4
    response_composer_history_chars: int = 400
    # A "summarize this whole conversation" request needs to recap
    # potentially many different topics at once (unlike a normal reformat,
    # which just re-presents ONE existing answer), so it gets a bigger cap
    # and, separately, a bigger slice of history to read (see
    # AskService._build_full_history_reference) — full_history_summary_max_turns
    # is a hard ceiling on how many turns get fed in even when NestJS sends
    # more, protecting prompt size/cost for a pathologically long session
    # (chat_history_window_pairs above is unrelated — that one still governs
    # ordinary per-question context, not this feature). When the backend
    # sends a rolling summary, the recap reads it first, then these turns.
    summarize_conversation_max_output_tokens: int = 4096
    full_history_summary_max_turns: int = 40

    # Web search (Tavily) when the legal document store has nothing that
    # answers a LEGAL question — see WebSearchService. Empty key = off.
    tavily_api_key: str = ""
    web_search_enabled: bool = True
    # Searched FIRST and alone; a general search only runs when these give
    # fewer than web_search_min_results usable results.
    web_search_official_domains: list[str] = [
        "vbpl.vn",
        "chinhphu.vn",
        "moj.gov.vn",
        "quochoi.vn",
        "thuvienphapluat.vn",
        "luatvietnam.vn",
    ]
    web_search_depth: str = "basic"
    web_search_max_results: int = 5
    web_search_min_results: int = 2
    web_search_min_score: float = 0.5
    web_search_content_chars: int = 1500
    web_search_timeout_seconds: float = 6.0
    web_search_cache_ttl_seconds: int = 6 * 3600

    # Where a news photo was published (ImageSourceService, Google Cloud
    # Vision web detection): only for a photo of people or a scene the user
    # asks about as a case in the news, with no name in it. The photo itself
    # is sent to Google Cloud. Auth: vision_api_key (a key restricted to
    # Vision) or else the service account (GOOGLE_APPLICATION_CREDENTIALS).
    image_source_enabled: bool = False
    vision_api_key: str = ""
    image_source_timeout_seconds: float = 6.0
    image_source_max_pages: int = 5
    image_source_cache_ttl_seconds: int = 6 * 3600
    # Calls per calendar month, per process (the first 1,000 a month are
    # free on Google Cloud).
    image_source_monthly_cap: int = 900
    # Pages kept besides any .gov.vn site: Vietnamese newspapers.
    image_source_domains: list[str] = [
        "vnexpress.net", "tuoitre.vn", "thanhnien.vn", "dantri.com.vn",
        "vietnamnet.vn", "vtv.vn", "vov.vn", "nld.com.vn", "sggp.org.vn",
        "cand.com.vn", "congan.com.vn", "anninhthudo.vn", "baomoi.com",
        "laodong.vn", "tienphong.vn", "plo.vn", "phapluat.vn", "baophapluat.vn",
        "lsvn.vn", "nhandan.vn", "qdnd.vn", "vietnamplus.vn", "zingnews.vn",
        "znews.vn", "kenh14.vn", "24h.com.vn", "vtc.vn", "baotintuc.vn",
        "nguoiduatin.vn", "vietnamnews.vn", "vneconomy.vn", "cafef.vn",
        "baochinhphu.vn", "toquoc.vn", "doisongphapluat.com", "thanhnien.com.vn",
        "baothanhhoa.vn", "baolamdong.vn", "baonghean.vn", "baodanang.vn",
        "hanoimoi.vn", "kinhtedothi.vn", "giaoducthoidai.vn", "suckhoedoisong.vn",
    ]

    retrieval_top_k: int = 5
    retrieval_knn_k: int = 10
    retrieval_num_candidates: int = 50
    retrieval_rrf_k: int = 60
    retrieval_min_rrf_score: float = 0.015
    # Score multiplier for chunks of a document that is no longer in force
    # (see document_validity.py) — ranks them below in-force documents
    # without dropping them (a user can ask about the old law on purpose).
    # 1.0 turns it off.
    retrieval_expired_score_factor: float = 0.5
    # Chunks fetched from hybrid_search when rerank is off, before the
    # validity down-weighting cuts back to retrieval_top_k — so an expired
    # document can give its place to an in-force one ranked just below.
    # With no expired document the top retrieval_top_k is unchanged.
    retrieval_candidate_pool_size: int = 10
    # At most this many extra articles from the conditions query
    # (ConditionsQueryService: a condition about the person, such as the
    # age of criminal responsibility), added after the
    # retrieval_top_k main ones; articles already there are skipped.
    # The query names one condition, so 1: for "tuổi chịu trách nhiệm hình
    # sự" the 1st hit is Điều 12, the 2nd Điều 52 (aggravating
    # circumstances, only matching the words). 0 = off.
    retrieval_conditions_top_k: int = 1
    # A conditions hit is added only if its vector similarity (ES knn
    # score, (1 + cosine) / 2) is at least this: the corpus may simply not
    # have the condition, and its closest article is then off topic. On
    # the Mac corpus (Penal Code only, gemini embeddings): Điều 12 for the
    # age queries the lite call writes 0.907-0.918; off topic up to 0.892
    # ("năng lực hành vi dân sự của người mắc bệnh tâm thần" -> Điều 21,
    # criminal capacity; "tuổi nghỉ hưu" -> Điều 51, 0.811). 0.90 also
    # drops Điều 21 for criminal capacity itself (0.896). Retune once the
    # Civil Code or labour laws are in the corpus, or after a new
    # embedding model.
    retrieval_conditions_min_similarity: float = 0.90
    # The conditions query call (ConditionsQueryService, lite model): no
    # thinking (Vertex accepts 0 on the lite model), and how long a turn
    # waits for the whole background search at most before going on
    # without it — it normally finishes during the intent guard.
    conditions_query_thinking_budget: int = 0
    conditions_query_timeout_seconds: float = 4.0
    # The web query call (WebQueryService), made when the web is searched
    # about a turn with an attachment or a person's name: it reads the
    # conversation and says whose each name is and what may not leave.
    # Empty model = intent_guard_model.
    web_query_model: str = ""
    web_query_thinking_budget: int = 0
    web_query_timeout_seconds: float = 6.0
    # When the guard does not agree that a name the user typed is one of a
    # case in the news, this model reads the turn again and settles it
    # (AskService._web_search_node). Empty = off: the name is held back.
    web_query_tiebreak_model: str = "gemini-3.8-flash"
    web_query_tiebreak_timeout_seconds: float = 15.0

    # Items of amending laws added next to the articles they change, at
    # most (amendment_resolver.py), not counting those the search found
    # itself. 0 = off.
    retrieval_amendments_max_units: int = 8
    # The other way round: original articles fetched for the amending
    # items the search found, at most.
    retrieval_amendments_max_articles: int = 3

    # Disabled by default (opt-in) — turn on with RERANK_ENABLED=true once
    # COHERE_API_KEY is set and quality/latency testing is done.
    rerank_enabled: bool = False
    cohere_api_key: str | None = None
    rerank_model: str = "rerank-v3.5"
    # Number of chunks fetched raw from hybrid_search before reranking —
    # wider than retrieval_top_k so the reranker has more candidates to
    # choose from than raw RRF.
    rerank_candidate_pool_size: int = 20
    rerank_timeout_seconds: float = 4.0
    # Minimum relevance_score (Cohere's 0-1 scale) for a chunk to be kept
    # after reranking — defaults to 0.0 (no filtering, preserves old
    # behavior). Only takes effect when rerank_enabled=true.
    rerank_min_relevance_score: float = 0.0

    # fe-be's NestJS backend — the lawyer assistant (step 9, see
    # LawyerAssistantService) reads the PUBLIC lawyer endpoints from it
    # (GET /lawyers, /lawyers/:slug, /lawyers/:slug/availability) as its
    # tools, the same data a visitor sees. Never an authenticated call.
    backend_api_url: str = "http://localhost:3000"
    backend_api_timeout_seconds: float = 10.0
    # Gemini calls allowed for one question, the last one without tools
    # (it must answer) — a lookup needs 2-3, a booking 5-6 (search,
    # profile, free times, prepare_booking, then the answer).
    lawyer_assistant_max_tool_rounds: int = 7
    # Gemini calls allowed for one question of a lawyer about their own data
    # (StaffAssistantService, fe-be staff-ai-assistant.md), the last one
    # without tools — most answers need 1-2 reads ("this month against last
    # month" is one earnings call), a comparison across tools 3-4.
    staff_assistant_max_tool_rounds: int = 5

    # Logs each LangGraph node's real running time to a local JSONL file
    # (contains NO question/answer content) to aggregate real operational
    # metrics for reporting — see scripts/print_node_metrics.py. Doesn't
    # call any external service (not LangSmith), can be turned off if
    # needed.
    node_metrics_enabled: bool = True
    node_metrics_log_path: str = "logs/node_metrics.jsonl"
    # Rotates automatically once this size is exceeded — prevents unbounded
    # growth over time (see NodeMetricsRecorder._rotate). Max total disk
    # usage ~ node_metrics_max_bytes * (node_metrics_backup_count + 1).
    node_metrics_max_bytes: int = 5 * 1024 * 1024
    node_metrics_backup_count: int = 5

    # Only used for offline evals with a HAND-WRITTEN dataset
    # (evals/run_eval.py) — completely separate from the decision NOT to
    # enable LangSmith tracing on real traffic, for customer data privacy
    # reasons (see evals/dataset.py). Leaving it unset makes
    # evals/run_eval.py fail with a clear error up front instead of running
    # and failing partway through.
    langsmith_api_key: str | None = None
    langsmith_project: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # The same .env also carries variables docker compose reads and the
        # app never does (AI_SERVICE_HOST_PORT, ELASTICSEARCH_HOST_PORT —
        # the host ports, shifted so this project runs beside another one).
        # Rejecting them would mean nothing on the host could load the
        # settings, pytest included.
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
