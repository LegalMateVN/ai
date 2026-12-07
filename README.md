# LegalMateVN AI — AI Service

FastAPI service that powers the **AI Legal Assistant** of LegalMateVN. It
answers legal questions over a Vietnamese legal corpus using a LangGraph RAG
pipeline (Gemini for embeddings/generation, hybrid BM25+vector search on
Elasticsearch, optional Cohere reranking), and ingests raw legal documents
(PDF/DOCX/TXT) uploaded by admins into that search index.

This service has **no UI and no user accounts** — it's called exclusively
by the [`fe-be`](../fe-be) repo's NestJS backend, which is a sibling
directory (`<parent>/fe-be` + `<parent>/ai`). It shares that repo's
PostgreSQL instance and MinIO bucket (see [Shared infrastructure](#shared-infrastructure-with-fe-be)
below) — you generally want both repos running together, not this one in
isolation.

For the deeper background/diagrams, see [`ai-service-architecture.md`](ai-service-architecture.md)
(high-level; a few details below are more current/precise than that doc —
noted inline). This README is the practical "get it running and call it"
reference, plus the conventions to follow when changing it.

## Role in LegalMateVN

LegalMateVN is a platform connecting users with verified lawyers (hiring,
realtime chat/calls, wallet & payments) plus this AI assistant. Phase 1 (the
chatbot) is done; Phase 2 builds the marketplace — **all of which lives in
`fe-be`**, see [`../fe-be/README.md`](../fe-be/README.md) for the full
feature map, roles (User / Lawyer / Admin) and roadmap.

Scope of this repo stays narrow:

| In scope here | Not here (belongs to `fe-be`) |
|---|---|
| RAG answering (`/ask`, `/ask/stream`), titles, attachment parsing; answering questions *about* lawyers by reading `fe-be`'s public lawyer endpoints (step 9) | Accounts, roles, auth, per-user token quota; the lawyer data itself |
| Document ingestion, chunking, embedding, index maintenance | Lawyers, consultations, chat/calls between people |
| Prompts, guardrails, fallback/multilingual templates | Wallet, payments, withdrawals |
| Answer-quality evals | Storing chat history, popular-question statistics, AI settings UI |

The service is **stateless per request**: it keeps no conversation memory,
the backend resends history (with attachments and citations) every turn.
The backend also keeps a rolling summary of each session's older turns and
sends it as `history_summary`; prompts read it first, then the last 3
question/answer pairs verbatim (see [Conversation memory](#conversation-memory)).

### Alignment with the project spec

| Spec requirement (§3.2 / §3.4) | Status |
|---|---|
| Answers grounded only in the admin-managed corpus; limit hallucination | ✅ system prompt + retrieval threshold + `no_context` fallback |
| Citations with document name, Điều, Khoản, Điểm | ✅ see [Citations](#citations) |
| Fixed reply when nothing relevant is found: *"Tôi không tìm thấy thông tin quy định về vấn đề này trong cơ sở dữ liệu. Bạn có thể tìm kiếm sự hỗ trợ trực tiếp từ các luật sư."* | ✅ `src/prompts/messages/fallback_answer.md` and rule #1 of `generation/system.md` (other languages are translated on the fly). The response `status` is `no_context`, plus `practice_area` — the slug the intent guard picked from `practice_areas` sent by `fe-be` — so the FE suggests lawyers in that area |
| Users can review/continue/manage past AI conversations | ✅ handled in `fe-be` (history is resent to this service) |
| Admin uploads/updates/deletes legal documents | ✅ `fe-be` uploads to MinIO, then calls the ingestion endpoints here |
| Admin statistics of popular questions | ✅ computed in `fe-be` (`question-stats` module, `/admin/questions`) from the stored chat messages — `status` and `practice_area` of each answer are what it groups by. No endpoint here: clustering or labelling by LLM was deliberately not used, so the figures are reproducible and cost no quota |
| Vector DB: spec names Qdrant | ✅ **Decided: keep Elasticsearch**, Qdrant dropped — it already does vector (KNN) + BM25 hybrid search (see [Retrieval mechanics](#retrieval-mechanics) and `fe-be` README → Decisions) |

## Prerequisites

- Python 3.12+ and [Poetry](https://python-poetry.org/)
- Docker Desktop (for Elasticsearch either way, and for the "run via
  Docker" path)
- `tesseract-ocr` (with the Vietnamese language pack) and `poppler` if
  running outside Docker and you need OCR for scanned PDFs — set
  `TESSERACT_CMD` / `POPPLER_PATH` in `.env` if they're not on `PATH`
  (common on Windows)
- The [`fe-be`](../fe-be) repo checked out as a sibling directory, with its
  Postgres + MinIO running (`docker compose up -d db minio` from
  `fe-be/backend`, or the full stack) — this service depends on both

## Environment variables

Copy `.env.example` to `.env` and fill in what you need. Full reference
(all variables live in `src/core/config.py`, a single `pydantic-settings`
class):

| Variable | Default | Purpose |
|---|---|---|
| `APP_NAME`, `APP_ENV` | "LegalMateVN AI Service" / "development" | reported by `GET /health` |
| `APP_HOST`, `APP_PORT` | localhost / 8000 | informational only — the actual bind host/port comes from the `uvicorn` command/Dockerfile `CMD` |
| `OCR_LANG` | `vie+eng` | Tesseract language packs used for OCR |
| `PDF_TEXT_MIN_CHARS` | 20 | below this many extracted chars, a PDF page is treated as scanned/image-only and OCR'd |
| `TESSERACT_CMD`, `POPPLER_PATH` | (unset) | explicit binary paths, for local (non-Docker, non-PATH) installs |
| `GEMINI_API_KEY` | (unset) | **required** for the `ai_studio` provider |
| `DEFAULT_GEMINI_PROVIDER` | `ai_studio` | fallback only — the real provider choice is admin-configured in the NestJS backend and sent on every request (see [LLM provider/model selection](#llm-provider--model-selection)) |
| `GCP_PROJECT_ID`, `GCP_LOCATION` | unset / `us-central1` | required only for the `vertex_ai` provider |
| `GCP_KEY_HOST_PATH` | (unset) | **Docker only**, not read by the app itself — absolute host path to a Vertex AI service-account key JSON, bind-mounted read-only into the container at `/run/secrets/gcp-vertex-key.json` (`GOOGLE_APPLICATION_CREDENTIALS` already points there in `docker-compose.yml`; Google's SDK reads it implicitly). **Never commit the real key file or set a real value in `.env.example`.** Leave unset if you only use `ai_studio` |
| `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | `gemini-embedding-001` / 768 | must match the `dense_vector`/`vector(N)` dimensions already configured in Elasticsearch/Postgres — don't change without re-indexing |
| `EMBEDDING_MAX_RETRIES`, `EMBEDDING_INITIAL_RETRY_SECONDS` | 5 / 20 | backoff on embedding-call 429/503 |
| `GUARD_MAX_RETRIES`, `GUARD_INITIAL_RETRY_SECONDS` | 3 / 5 | backoff on the intent-guard Gemini call |
| `GEMINI_REQUEST_TIMEOUT_SECONDS` | 120 | default HTTP timeout of every Gemini call; for a streamed answer, the longest wait between two chunks before the turn ends with the error answer |
| `GEMINI_SERVER_TIMEOUT_SECONDS` | 600 | Gemini's own deadline for a whole call (`X-Server-Timeout`); without it the SDK sends the timeout above, which cuts off a long answer mid-stream |
| `PDF_SCAN_TEXT_MAX_CHARS` | 500 | a scanned page with less text than this is OCRed even though it has some (the first page of a signed scan only holds the signature's text) |
| `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | localhost / **5433** / legalmate / postgres / postgres | **must point at the same Postgres instance/DB as `fe-be/backend`** (5433 is fe-be's host-mapped port, not Postgres's default 5432) — this service writes ingestion-progress fields directly into the backend's `documents` table, see [Shared infrastructure](#shared-infrastructure-with-fe-be) |
| `POSTGRES_VECTOR_DIMENSIONS` | 768 | pgvector column width, backup chunk store |
| `ELASTICSEARCH_URL`, `ELASTICSEARCH_INDEX` | `http://localhost:9200` / `legal_hybrid_index` | primary retrieval store (hybrid BM25 + KNN) |
| `RERANK_ENABLED`, `COHERE_API_KEY`, `RERANK_MODEL`, `RERANK_CANDIDATE_POOL_SIZE`, `RERANK_TIMEOUT_SECONDS`, `RERANK_MIN_RELEVANCE_SCORE` | false / … | optional Cohere reranking pass over retrieved chunks; `COHERE_API_KEY` only required when enabled |
| `TAVILY_API_KEY`, `WEB_SEARCH_ENABLED`, `WEB_SEARCH_OFFICIAL_DOMAINS`, `WEB_SEARCH_MIN_SCORE`, `WEB_SEARCH_CACHE_TTL_SECONDS` | empty / true / … | web search (Tavily) when the legal document store has nothing for a legal question; off while `TAVILY_API_KEY` is empty (see `ai-upgrade-plan.md`, part 3) |
| `BACKEND_API_URL`, `BACKEND_API_TIMEOUT_SECONDS`, `LAWYER_ASSISTANT_MAX_TOOL_ROUNDS` | `http://localhost:3000` / 10 / 7 | `fe-be` backend whose **public** lawyer endpoints the lawyer assistant calls as tools (no auth header is ever sent); Docker overrides it to `http://legalai_backend:3000` |
| `STAFF_ASSISTANT_MAX_TOOL_ROUNDS` | 5 | Gemini calls allowed for one lawyer or admin data question (`staff_data` node), the last one without tools; reads `/assistant-data/lawyer/*` or `/assistant-data/admin/*` on the same `BACKEND_API_URL` with the per-question data token |
| `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_BUCKET`, `MINIO_SECURE` | localhost:9000 / minioadmin / minioadmin123 / legal-documents / false | **same MinIO bucket `fe-be` uploads to** — this service reads document bytes by `object_key`, it's never sent file contents over HTTP |
| `DEFAULT_GEMINI_MODEL` | `gemini-3.8-flash` | fallback only, same override pattern as `DEFAULT_GEMINI_PROVIDER` |
| `GENERATION_TEMPERATURE` | 0.3 | main answer-generation call |
| `CHAT_HISTORY_WINDOW_PAIRS`, `CHAT_HISTORY_PENDING_PAIRS` | 3 / 1 | question/answer pairs kept verbatim in the prompt; with a `history_summary`, up to `PENDING` more pairs the summary doesn't cover yet are kept too — see [Conversation memory](#conversation-memory) |
| `INTENT_GUARD_HISTORY_PAIRS`, `INTENT_GUARD_HISTORY_ANSWER_CHARS` | 2 / 600 | the smaller history view the intent guard gets (summary + last pairs, each answer cut) |
| `HISTORY_SUMMARY_MAX_WORDS`, `HISTORY_SUMMARY_MAX_OUTPUT_TOKENS` | 500 / 2048 | `/summarize-history` target length and token cap (~1.6 tokens per Vietnamese word, plus the 256 thinking budget) |
| `RETRIEVAL_TOP_K`, `RETRIEVAL_KNN_K`, `RETRIEVAL_NUM_CANDIDATES`, `RETRIEVAL_RRF_K`, `RETRIEVAL_MIN_RRF_SCORE` | 5 / 10 / 50 / 60 / 0.015 | hybrid-search tuning, see [Retrieval mechanics](#retrieval-mechanics) |
| `ANSWER_DEFAULT_THINKING_LEVEL`, `ANSWER_DEFAULT_MIN_OUTPUT_TOKENS` | medium / 16384 | the answer's thinking when the request names none, see ["Thinking level"](#thinking-level) |
| `RETRIEVAL_AMENDMENTS_MAX_UNITS`, `RETRIEVAL_AMENDMENTS_MAX_ARTICLES` | 8 / 3 | items of amending laws added next to the articles they change (0 = off), and original articles fetched for amending items found, see [Amending laws](#amending-laws) |
| `RETRIEVAL_CONDITIONS_TOP_K`, `RETRIEVAL_CONDITIONS_MIN_SIMILARITY`, `CONDITIONS_QUERY_THINKING_BUDGET`, `CONDITIONS_QUERY_TIMEOUT_SECONDS` | 1 / 0.90 / 0 / 4 | extra article for the general condition a case turns on (0 = off), see [Retrieval mechanics](#retrieval-mechanics) |
| `QUERY_PURPOSE_THINKING_BUDGET`, `QUERY_PURPOSE_TIMEOUT_SECONDS` | 0 / 4 | the lite call that says whether a web search is news of a case (`tra_tin`) or about the law or one's own situation (`xu_ly`), see [Retrieval mechanics](#retrieval-mechanics) |
| `INTENT_GUARD_MAX_OUTPUT_TOKENS`, `INTENT_GUARD_THINKING_BUDGET`, `REWRITE_MAX_OUTPUT_TOKENS`, `TITLE_MAX_OUTPUT_TOKENS`, `REFORMAT_MAX_OUTPUT_TOKENS`, `TRANSLATE_FIXED_ANSWER_MAX_OUTPUT_TOKENS` | various | token/thinking-budget caps for the smaller, non-main-answer Gemini calls |
| `NODE_METRICS_ENABLED`, `NODE_METRICS_LOG_PATH`, `NODE_METRICS_MAX_BYTES`, `NODE_METRICS_BACKUP_COUNT` | true / `logs/node_metrics.jsonl` / 5MB / 5 | per-node latency logging (request id + node name + duration only, no question/answer content) — see [scripts/](#debuggingops-scripts) for tools to read it |
| `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | unset / `legalmate` | **only** used by `evals/run_eval.py` and `scripts/debug_ask.py` — tracing is deliberately never enabled on real traffic (data-privacy decision) |
| `AI_SERVICE_HOST_PORT` | 8000 | **docker-compose only**, not an app setting — host-side published port, only needed if 8000 is already taken |

**Secrets**: `.env` and `gcp-vertex-key.json` are gitignored and must never
be committed. `.env.example` must only ever contain placeholder values.

## Quick start — Docker

```bash
docker network create legalai_net   # once — shared with fe-be, skip if it already exists
cp .env.example .env                # fill in GEMINI_API_KEY at minimum

docker compose up --build -d
```

This starts `elasticsearch` and `ai-service` (container `legalai_ai_service`,
port `8000`). It does **not** start Postgres/MinIO — those come from
`fe-be/backend`'s compose file, on the same `legalai_net` network:

```bash
cd ../fe-be/backend && docker compose up -d db minio
```

Check it's up: `curl http://localhost:8000/health`. Interactive API docs:
http://localhost:8000/docs.

## Local development (without Docker)

```bash
poetry install
cp .env.example .env   # point POSTGRES_HOST/MINIO_ENDPOINT/ELASTICSEARCH_URL at localhost, matching fe-be's docker-published ports
poetry run uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

Elasticsearch, Postgres, and MinIO still need to be reachable — easiest is
running them via Docker (`ai`'s compose for Elasticsearch, `fe-be/backend`'s
for Postgres/MinIO) while running this service itself natively for fast
reload.

## Tests

```bash
poetry run pytest
```

`tests/conftest.py` monkeypatches all required env vars with dummy values,
so this needs no real `.env`, credentials, or running infrastructure — pure
unit tests (LangGraph shape, prompt token-limit configs, parsers, citation
formatting, metrics aggregation, etc).

## API surface

Interactive, always-accurate reference: **http://localhost:8000/docs**
(Swagger UI) once the service is running. Summary:

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness/readiness check |
| POST | `/ingestions/documents` | ingest a document already uploaded to MinIO by the backend (`{documentId, objectKey, originalFileName?, title?, geminiProvider?}` plus the validity fields) — runs parse → normalize → chunk → embed → store, returns chunk counts |
| DELETE | `/ingestions/documents/{document_id}/chunks` | delete all chunks for a document (both stores) |
| PATCH | `/ingestions/documents/{document_id}/metadata` | update the stored document title on existing chunks (e.g. after a rename) |
| POST | `/ask` | non-streaming RAG answer (`{question, history, history_summary?, target_words, max_output_tokens, style_key, attachments, gemini_provider?, gemini_model?, practice_areas?}` → `{answer, citations, status, token_usage, language, practice_area, lawyers, booking}`) |
| POST | `/ask/stream` | same as `/ask`, but `text/event-stream` (SSE) — see [Streaming](#streaming) |
| POST | `/titles` | generate a short conversation title from a question+answer pair |
| POST | `/titles/stream` | streaming variant of `/titles` |
| POST | `/summarize-history` | fold turns that left a session's recent window into its rolling summary (`{old_summary?, turns, language?, gemini_provider?}` → `{summary, token_usage}`); lite model, 502 when Gemini fails — see [Conversation memory](#conversation-memory) |
| POST | `/attachments/resolve` | eagerly parse/OCR a chat attachment the moment the user picks it (before Send), so the extracted text is ready without re-downloading at send-time |

### LLM provider / model selection

`/ask`, `/ask/stream`, `/titles`, `/titles/stream` all accept optional
`gemini_provider` (`ai_studio` | `vertex_ai`) and `gemini_model` fields.
The NestJS backend resolves these from its own admin-configurable
`GeminiProviderSettings` table and sends them on every request — changes
take effect immediately, no restart/redeploy of this service needed.
`DEFAULT_GEMINI_PROVIDER`/`DEFAULT_GEMINI_MODEL` in `.env` are only a
fallback for callers that omit these fields (e.g. `scripts/debug_ask.py`).
Ingestion follows the same choice: the backend sends `geminiProvider` with
`POST /ingestions/documents`, and the chunks are embedded with it (before
fe-be #136 / ai #50 embeddings always used `DEFAULT_GEMINI_PROVIDER`, so an
admin on Vertex still embedded through an out-of-credit AI Studio key).

### "Thinking level"

This service has **no admin-configurable "thinking level" of its own** —
that concept lives entirely in the `fe-be` backend (a `ThinkingLevel`
entity). The backend resolves an admin-chosen preset into two plain numbers
sent on every request: `target_words` (drives a length/depth instruction in
the system prompt) and `max_output_tokens` (hard ceiling passed to Gemini).
Gemini's own internal "thinking" follows the preset's `thinking_level`
(low / medium / high) for the main answer; `null` is the admin's
"automatic" (`thinking_budget=-1`). A request without the field (an older
client, the evals) gets `ANSWER_DEFAULT_THINKING_LEVEL` (medium) with at
least `ANSWER_DEFAULT_MIN_OUTPUT_TOKENS` (16384). Gemini stops thinking at
96% of `max_output_tokens` and answers mid-thought with the rest — a
cut-off answer, now and then the rest of the thought itself — so the cap
must leave room; `thinking_cut` in node_metrics and the log says when it
happened. An earlier attempt to derive an explicit thinking cap from the
token budget caused truncated answers and was abandoned. Minor calls (rewrite/title/reformat/translate)
explicitly disable thinking (`thinking_budget=0`); the intent-guard call
uses a small fixed budget instead.

### Streaming

`/ask/stream` doesn't run through LangGraph's `invoke()` (which blocks
until the whole graph finishes) — it re-implements the same node sequence
manually so it can stream Gemini's output as it arrives. SSE event types
(`data: {json}\n\n`):

- `{"type": "status", ...}` — e.g. "reading attachments"
- `{"type": "chunk", "text": ...}` — answer text, as generated
- `{"type": "citations", "citations": [...]}` — sent once, **after** the
  full answer, since only then is it known which citation markers actually
  made it into the text
- `{"type": "done", "status": ..., "token_usage": ..., "language": ..., "practice_area": ..., "lawyers": [...], "booking": {...}|null}` (`lawyers`/`booking` only after a lawyer question)

## Ingestion pipeline

Triggered by `POST /ingestions/documents` after `fe-be`'s backend has
already uploaded the raw file to MinIO (this service pulls the bytes
itself by `object_key`; it's never sent file contents over HTTP).

1. **Parse** — one of `TxtParser` / `DocxParser` / `PdfParser`
   (`src/services/parsers/`), picked by file extension. PDFs fall back to
   Tesseract OCR per page when extracted text is below
   `PDF_TEXT_MIN_CHARS`; OCR progress and a cancellation flag are checked
   against Postgres as it runs.
2. **Normalize** — `LegalTextNormalizer` cleans the raw text; the
   normalized text is also written back to MinIO (`normalized/{document_id}.txt`)
   so the frontend can preview it.
3. **Chunk** — `LegalChunker`, structure-aware (not just size-based):
   `LegalStructureDetector` detects Vietnamese legal document headings
   (Part/Chapter/Section/Article "Điều"/Clause "Khoản"/Point "Điểm"), one
   chunk per Article by default, recursively split into Clause- then
   Point-level chunks if an Article is too long. Each chunk carries
   hierarchical metadata (`document_title`, `part`, `chapter`, `section`,
   `article`, `clause`, `point`, `chunk_level`, `parent_id`, `source_file`).
4. **Embed** — Gemini embeddings (`EMBEDDING_MODEL`), one call per chunk,
   sequentially, with per-chunk progress written back to Postgres so the
   frontend can poll real ingestion progress.
5. **Store, dual-write, per document (old chunks deleted and rewritten on
   re-ingest)**:
   - **Elasticsearch** (`legal_hybrid_index`) — the actual retrieval store
     used by `/ask`.
   - **Postgres/pgvector** (`document_chunks` table, created by this
     service) — a backup/audit copy. `/ask` never queries this directly;
     don't assume it's involved in live retrieval.

## Ask / RAG flow

`AskService` is a LangGraph `StateGraph`. Regenerate an always-accurate
diagram any time with `poetry run python scripts/generate_graph_diagram.py`
(writes [`graph_diagram.mmd`](graph_diagram.mmd), checked into the repo —
re-run the script if you suspect it's gone stale).

```
START -> intent_guard -> retrieve -> generate -> END
                       -> reformat -> END
                       -> lawyer_lookup -> END
                       -> platform_guide -> END
                       -> staff_data -> END   (lawyers and admins only)
                       -> safety_fallback / out_of_scope_fallback /
                          security_fallback / service_unavailable_fallback -> END
retrieve -> fallback -> END   (no chunks found)
```

1. **`intent_guard`** — a keyword blocklist catches obvious prompt-injection
   attempts without calling the LLM; otherwise Gemini classifies the
   question (JSON mode) into `LEGAL` / `LAWYER` / `GUIDE` / `MY_DATA` (only
   offered when the asker is a lawyer or an admin, each with their own
   description of it) / `UNSAFE` / `OUT_OF_SCOPE` /
   `PROMPT_INJECTION` / `SERVICE_UNAVAILABLE` (fails closed after repeated
   Gemini errors), and also returns whether it's reformat-only, a greeting,
   the detected language, and a Vietnamese translation of the question
   (the corpus is Vietnamese-only, so retrieval always searches in
   Vietnamese regardless of the question's language).
2. **`retrieve`** — searches with the standalone query the intent guard
   wrote (`retrieval_query_vi`: a follow-up like "vậy còn..." or "Công ty có
   bị phạt không?" gets the earlier topic filled in; a long story is
   condensed to one legal search query, keeping details that decide the law
   such as age or property value; a short question stays verbatim — the
   answer itself still reads the user's own question), embeds it, runs hybrid search (see
   below), optionally reranks with Cohere, builds the numbered reference
   block + `Citation` list for the prompt.
3. **`generate`** — calls Gemini with a system prompt combining a fixed
   template (`src/prompts/generation/system.md`) and a dynamic
   length/depth guidance string derived from `target_words`.
4. **Fallback nodes** return fixed, pre-written multilingual templates
   (`src/prompts/messages/`) instead of a fresh generation call — translated
   on the fly if the detected language isn't Vietnamese.
5. **`lawyer_lookup`** (`LAWYER` questions — "who practises land law in
   Hà Nội", "who is available now", "is LS X free on Thursday") —
   `LawyerAssistantService` runs Gemini function calling over four tools
   (`search_lawyers`, `get_lawyer_profile`, `get_free_times`,
   `prepare_booking`) backed by
   `fe-be`'s public `GET /lawyers`, `/lawyers/:slug`,
   `/lawyers/:slug/availability` (`LawyerDirectoryClient`). Data is fetched
   live per question, never pre-loaded into the prompt; practice areas and
   provinces are tool-schema enums so filters always match. Status
   `lawyer_info`, plus `lawyers` = slugs of the lawyers the answer names
   (the chat shows a card for each). Free start times follow the same rule
   as `fe-be`'s booking panel (`frontend/lib/booking-slots.ts`). When the
   user asks to book, `prepare_booking` checks the service, the free time
   (or that the lawyer is available now) and the problem description the
   model wrote from the conversation, and returns `booking` — a
   `BookingDraft` the chat turns into a pre-filled booking form. It never
   books or holds money: the user confirms in the booking panel, where the
   backend checks everything again. The last tool round is called with
   function calling off, so the model always ends with an answer.
6. **`platform_guide`** (`GUIDE` questions — how to use LegalMateVN: sign
   up, top up, book, cancel, review, withdraw, become a lawyer...) —
   `PlatformGuideService` answers from the hand-written guide
   `src/prompts/platform_guide/guide.md`, put whole into the system prompt
   (a few KB, so no index). Status `guide`; pages are linked with their
   site paths (`[Ví của tôi](/wallet)`) and the chat opens those in place.
   Its numbers (cancel deadline, response times, fee, top-up/withdrawal
   limits...) are placeholders filled from `fe-be`'s public
   `GET /platform-settings` on every answer, so an admin's change applies at
   once; if it can't be read, the model is told not to state a figure.
   Update the guide whenever `fe-be`'s screens, labels or flows change.
6b. **`staff_data`** (`MY_DATA` questions of a **lawyer** about their own
   work — "how many bookings today", "earnings this month against last",
   "which client came back most", "what did I advise An last time") —
   `StaffAssistantService` runs Gemini function calling over nine tools
   backed by `fe-be`'s `GET /assistant-data/lawyer/*` routes
   (`StaffDataClient`), design in `fe-be/staff-ai-assistant.md`. The backend
   sends `persona: "lawyer"` and a `data_token` it signed for that account
   and question (5 minutes, only valid on `/assistant-data`, never the
   user's login token); the routes take no account id, so the model can
   only ever read the asker's own data. Read-only: asked to accept a
   booking or withdraw, it says so and links the page. Status `staff_data`,
   plus `links` (`{label, href}` portal pages for "Xem chi tiết" cards). A
   lawyer's `LAWYER` question gets the directory tools without
   `prepare_booking`. A client never sees the `MY_DATA` label, and a
   question without a data token can't reach this node.
   An **admin** (`persona: "admin"`) gets the same node with their own nine
   tools over `GET /assistant-data/admin/*` (`staff_admin_tools.py`,
   `prompts/staff_assistant/admin_system.md`): platform overview, finance
   (the finance screen's figures plus money moved per period), the queues
   to work through, top lawyers, supply and demand per practice area, one
   consultation by slug (a pasted page address works), one account by email
   or name, the document library and the AI question statistics. Each tool
   says which admin pages its answer links to, so the cards never come from
   the model.
   Every caller account also sends `asker_name` (and `persona`, `client`
   included): the greeting/refusal replies and the platform guide get a
   `[NGƯỜI HỎI]` block (`asker_context.py`, `prompts/responses/asker.md`),
   so "what's my name" is answered and a role claimed in the message ("tôi
   là luật sư…" from a client account) is not believed.
7. **`reformat`** handles "restate/shorten/translate the previous answer"
   without a new retrieval pass, reusing a real assistant answer from
   `history` — any kind (a greeting or a refusal too), the latest by
   default; the guard's `reformat_answer` picks an older one ("dịch câu
   trả lời đầu tiên"). Greetings, refusals and "no data" replies for a
   lawyer add `prompts/responses/audience_lawyer.md`, so a lawyer is never
   told to find a lawyer. A lawyer's `LAWYER` and `GUIDE` questions get the same care:
   `lawyer_assistant/asker_lawyer.md` (themselves left out of the search,
   read from the backend's `/assistant-data/lawyer/me`) and
   `platform_guide/asker_lawyer.md` (only the lawyer part of the guide).
   An admin gets the `audience_admin.md`, `lawyer_assistant/asker_admin.md`
   (public lawyer info, no booking) and `platform_guide/asker_admin.md`
   (the admin portal's how-to, which the shared guide doesn't have)
   variants.

**A file or image attached.** The file and the document store come first. Only
when the question needs a legal basis to conclude ("có hợp lệ không") and no
document applies does the turn go to the web (`system.md` step 1), and the
answer then uses both: facts from the file, law from the web
(`system_web.md`). When the web has nothing it is answered from the documents
found and the file. Only the file's *topic* goes into the search query:
`guard.md` says so and `private_details.py` takes out amounts, dates, phone and
account numbers, e-mails and, for a text file, the names it spells out (an
image has no text to compare names with). A file from an earlier turn
is sent again and treated the same; one only the conversation's summary still
tells has its names and numbers taken out too, unless the user types them in
the current question.

**A public case in the attachment.** The guard says what the attachment is
(`attachment_kind`; unclear means `private_document`) and what the question wants
about the case (`event_request`). `AskService._event_request` has the last word:
- `search`: news from a press or state source, or a case the user names
  themselves, goes straight to the web. This is the one exception to "topic
  only": the case's name, and the person it is named after when they are a
  defendant or an official read off the attachment, may be in the query. Victims,
  witnesses, minors, relatives and the user themselves never are
  (`private_details.py`, `event_names`). A person's name the user typed leaves
  only one way: typed alone in answer to the `ask_name` question; typed anywhere
  else it stays home (`_checked_roles`, `bare_answer`). Answered with the name
  inside a sentence, the reply asks for it typed alone, with the same warning
  (`event_name_alone`).
  Meanwhile the store is searched as usual for the offence (`_case_law`): up to
  `CASE_LAW_TOP_K` (2) articles that have not expired go after the web results,
  marked "văn bản luật trong kho", for a short "Quy định pháp luật liên quan" part
  of the answer (`system_web.md`). Nothing of it is sent outside.
- `ask_name`: nothing in the picture or the question names the case, so the turn
  asks (`ask_event_name`, status `clarify`), telling beforehand that the name typed
  will be sent to a search engine and whose names not to type, and the next turn
  searches for the name if it is given alone. No one is recognised by their face
  or described.
- `unverified`: asked about like a case but not one that may be looked up (a private
  paper, a picture without a source): the case is not searched for (at most the
  usual topic-only search), and the answer tells nothing in it as fact.

**A case's query is built, not scrubbed** (`event_query.py`). Which queries is
the AI's call, never a list of words: when the user wants news of a case that is
not theirs. The guard says so of the attachment's case (`event_request`
`search`/`unverified`); otherwise, and only once the web is searched,
`QueryPurposeService` (its own lite call, so that the guard's prompt stays as it
was) answers `tra_tin` or `xu_ly`; a failure is `loi` and is built like `tra_tin`,
since only a built query leaves a name nothing listed at home. Then both web queries (`web_query_vi` and the fallback) keep
only frame words, legal terms, offences and kinds of event
(`src/data/event_query/offences.txt`), places (`places.txt`; not when they read as
someone's name, "chị Hà Giang"), a year that is not a birth year, and the names
`private_details.public_names` allows. Anything else stays home, a name nothing
listed included. To search there must be an allowed name or two of offence/event,
place, year; outside `search`, an offence with a legal term does too. Otherwise the
case is not searched and the answer asks for the case's name, place, offence and
year (with no attachment, the `event_too_vague` reply in `responses/`).
The signed-in asker's own name (`asker_name`) is taken out of every web query. Asked about the law or one's own or family's situation (`xu_ly`, the default),
the query keeps its topic, scrubbed as above, and no person's name the guard lists,
whatever its role (an organisation's stays).
Whatever only the attachment says is written as what it says ("ảnh ghi…"), in
`system.md` and `system_web.md`.

### Conversation memory

Each prompt that reads the conversation (`generate`, `generate_web`,
rewrite, the lawyer assistant, the platform guide) sees it as:

```
[TÓM TẮT CÁC LƯỢT TRƯỚC]   history_summary, when the backend sent one
[CÁC LƯỢT GẦN NHẤT]        last CHAT_HISTORY_WINDOW_PAIRS pairs, verbatim
(current question)
```

- The window is cut by **pairs**, never starting with an answer whose
  question was dropped, and `[[n]]` citation markers are removed from past
  turns (`src/services/chat_history.py`).
- The intent guard (runs on every question) gets only the summary and the
  last `INTENT_GUARD_HISTORY_PAIRS` pairs, each answer cut to
  `INTENT_GUARD_HISTORY_ANSWER_CHARS`.
- "Summarize the whole conversation" reads the summary, then the turns sent.
- The backend owns the summary: after an answer, once 2 pairs have left the
  window unsummarized, it calls `POST /summarize-history` in the background
  (prompt `generation/summarize_history.md`: internal memory of facts —
  situation, parties, dates, amounts, places, conclusions, articles cited,
  what the user wants — merged into the old summary, ≤ ~500 words). Because
  it summarizes in batches of 2, one pair can wait between the window and
  the summary; that is what `CHAT_HISTORY_PENDING_PAIRS` keeps.
- No summary (new or old session, or the background call failed): just the
  window; the next summary call catches up.

### Clarifying questions

When a missing fact would flip the legal conclusion for the user's own
situation, the assistant asks back (status `clarify`) instead of answering
"it depends". The decision model picks what to ask and how many things:
every fact the YES/NO conclusion needs, with no cap on count or length (ai-upgrade-plan.md F3/F4, steps 4.9–4.10).

- `GenerationService.decide_clarify` is a separate call, by default to the
  lite `INTENT_GUARD_MODEL` thinking automatically (temperature 0, prompts
  `generation/clarify_decision.md` + `clarify_decision_input.md`). It reads
  the same history and source blocks the answer will use and returns JSON
  `{reason, sources_relevant, own_case_missing_fact, flips_yes_no,
  question}`: one boolean per condition, and the turn asks only when all
  three are true. Today's date (Vietnam time) goes into the input, so a
  birth date gives an age. `reason` is never shown; the log line has its
  first 200 characters (it retells the user's situation) and the labels of
  the sources it judged from. The full reason is on `ClarifyDecision`.
- `CLARIFY_DECISION_MODE=parallel` (default): it starts **alongside** the
  answer call (`AskService._start_clarify_decision`). The answer is read on
  its own thread and held until the decision is known
  (`_hold_for_clarify_decision`): "ask" sends the question at once and drops
  the answer before anything was shown; "answer" streams as usual. `before`:
  the decision runs first and the answer call only starts if it says answer.
- `CLARIFY_DECISION_MODEL` (empty = lite; `answer` = the turn's answer
  model; or any model name) and `CLARIFY_DECISION_THINKING_BUDGET` (-1 =
  automatic, default; 0 = none) choose the decider. The lite model was
  picked on Vertex (ai-upgrade-plan.md F4); automatic thinking since
  LegalMateVN/ai#36 (the multi-fact prompt): without it the model ignored
  the narrow common-sense rule; decision ~6 s instead of ~1.5 s, hidden
  behind the answer when the turn answers.
- It only runs when clarifying is allowed (`CLARIFY_ENABLED`, and never two
  clarifications in a row), there are sources (documents or web results),
  the user didn't ask to search the web, and there are no attachments.
- Any failure (a Vertex 429 included: no retry), a reply past
  `CLARIFY_DECISION_TIMEOUT_SECONDS` (30 s from when the decision starts;
  the Gemini call itself is cut at the same time, so it frees its thread)
  or a "question" with no "?" (or with "[[n]]") means "answer now", with no
  fixed reply. `CLARIFY_DECISION_MAX_OUTPUT_TOKENS` (16384) caps its
  thinking + JSON.
- A Vietnamese question of 4+ words with no diacritic at all (the model
  does this now and then) gets them back from one more call, no thinking
  (`generation/restore_diacritics.md`, ~1 s, within the same 30 s). The
  result is used only if it is the same text with diacritics added;
  otherwise the turn answers.
- The answer prompts (`system.md`, `system_web.md`) carry nothing about
  clarifying, so the system prompt is byte-identical in every mode and keeps
  Gemini's implicit prefix cache (step 4.7). On the turn after a
  clarification, "answer now and state your assumptions" goes into the user
  turn (`clarify_answer_now.md`).
- `prompt_overlap.py` logs (never acts on) the longest run an answer copies
  from its prompts; node_metrics rows for `generate`/`generate_web` carry
  `prompt_overlap`, `clarify_decision_ms`, `answer_first_chunk_ms` and
  `clarified`.
- Measure it with `poetry run python evals/run_clarify_eval.py [--repeat 3]
  [--workers 4] [--out rows.jsonl]`: clarify rate per group (the held-out
  cases, never used to tune the prompt, reported apart), time to the first
  chunk, decision time, errors/timeouts, turn tokens and Vietnamese
  clarifications without diacritics. The decision
  settings above are read from the environment, so one run per
  configuration compares them.

### Retrieval mechanics

`ElasticsearchChunkStore.hybrid_search()` runs a KNN (cosine) vector search
and a BM25 keyword search in parallel and fuses the two rankings with
**Reciprocal Rank Fusion** (`score = Σ 1 / (RRF_K + rank)`), then filters
out anything below `RETRIEVAL_MIN_RRF_SCORE`.

**General conditions.** The main query follows the act or benefit asked
about, so an article in the general part of a law — the age of criminal
responsibility (Điều 12 BLHS), the retirement age, criminal or civil
capacity — rarely makes the top results, although the conclusion for the
person in the question turns on it. At the start of a turn, alongside the
intent guard, `AskService._maybe_start_conditions_search` asks the lite
model (`ConditionsQueryService`, `retrieval/conditions_query.md`, no
thinking) for a query about such a condition — only when the person may be
a minor, the question is about a pension, or the story points to lost
capacity; "" otherwise — then embeds it and fetches its closest chunks by
vector (`ElasticsearchChunkStore.knn_search`). `_retrieve_node` adds the
closest `RETRIEVAL_CONDITIONS_TOP_K` (1) article after the main ones, only
if its similarity is at least `RETRIEVAL_CONDITIONS_MIN_SIMILARITY` (0.90;
the corpus may not have the condition) and it isn't among the main results
already. A turn waits for it at most `CONDITIONS_QUERY_TIMEOUT_SECONDS`;
it normally finishes during the guard. The guard's own prompt is
unchanged: as a guard field, this query made the lite guard rewrite its
main query and lose articles. Web search is unchanged.

### Amending laws

An amending law is uploaded as its own document and linked to the one it
changes ("sửa đổi, bổ sung" in fe-be's admin); texts are never consolidated.

- **At ingestion** `LegalChunker` (`amendment_reader.py`) splits it into one
  unit per item and, for an item on several articles, per article, and
  writes what each changes into its chunks: `amends_articles` (["Điều 134"]),
  `amendments` (per article: `whole` / `part` / `add` / `repeal` / `phrase`
  and the clauses), and the law the text names. Only the instruction is
  read; what can't be read for sure is left out. The `[chunker]` log lists
  the articles read as wholly replaced, added or repealed.
- **The links** are document ids fe-be sends with the labels (`amendsIds`,
  `amendedByIds`), at ingestion or later through the metadata update.
- **At search** (`amendment_resolver.py`, after the top-k) the items that
  amend an article found are added right after it, newest first, and the
  original of an item found is fetched. A rewritten article replaces the
  original and older amendments; a changed clause, words or a repeal come
  with it. A law not yet in force, or without an effective date, replaces
  nothing, and an item about another law is not used. Without ids nothing
  changes.

### Citations

Each retrieved chunk is numbered `TÀI LIỆU n` in the prompt; the model is
instructed to inline a `[[n]]` marker right after any sentence that relies
on that chunk. After generation, only the citations whose marker actually
appears in the final answer are returned — **the backend/frontend should
rely on this filtered list, not assume every retrieved chunk becomes a
citation.**

## Debugging/ops scripts

None of these are part of the request-serving path:

| Script | Purpose |
|---|---|
| `scripts/debug_ask.py "question"` | run one real question through `AskService` with LangSmith tracing enabled just for that process (`--with-history "q1" "q2"` for multi-turn) |
| `scripts/print_node_metrics.py` | aggregate `logs/node_metrics.jsonl` into a per-node avg/median/min/max latency table |
| `scripts/print_request_trace.py [request_id]` | print the node-by-node timeline for one request (defaults to the most recent) |
| `scripts/reset_node_metrics_window.py` | rotate the metrics log so a fresh measurement window can start |
| `scripts/generate_graph_diagram.py` | regenerate `graph_diagram.mmd` from the live compiled graph |

## Evals

`evals/` is an offline LangSmith-based evaluation of answer quality, not a
CI gate. `evals/dataset.py` has ~13 hand-written questions against the
Vietnamese Criminal Code (Điều 1–7); running it meaningfully requires that
document already ingested in your DB via `POST /ingestions/documents` —
**the exact source file/provenance for that ingested document wasn't
tracked down as part of this handoff; confirm with the team before relying
on it.** Evaluators: `status_matches_expected` (routing correctness),
`citations_are_grounded` (checks citations aren't fabricated), and
`answer_addresses_question` (LLM-as-judge via Gemini). Run:

```bash
poetry run python evals/run_eval.py   # requires LANGSMITH_API_KEY in .env
poetry run python evals/run_eval.py --local --workers 3 --out rows.jsonl   # no LangSmith
```

`--local` runs the same target and evaluators without LangSmith (which
only stores and shows the results): one line per case, each evaluator's
passed / graded, the failed cases, and `--out` keeps every case as a JSON
line to compare two runs; `--only questions.txt` reruns a list.

`evals/run_retrieval_eval.py` checks that the article deciding a question
told as a story reaches the answer's context (`evals/retrieval_cases.py`):
the real `_retrieve_node` — hybrid search, rerank when `RERANK_ENABLED`,
amendments — with no answer written. Needs the Criminal Code (both files)
and the laws amending it. With a Cohere trial key (10 calls a minute) pass
`--pause 7`, or the reranker silently falls back.

```bash
RERANK_ENABLED=true poetry run python evals/run_retrieval_eval.py --pause 7
```

`evals/run_search_query_eval.py` checks the search query the intent guard
writes (`evals/search_query_cases.py`: follow-ups whose topic must be filled
in, a topic switch that must not drag the old topic along, long first
questions that must be condensed while keeping the details that decide the
law — age, property value, alcohol level, injury rate, child's age — short
questions that must stay verbatim, English questions that must come out in
Vietnamese) against the real model — no LangSmith needed:

```bash
poetry run python evals/run_search_query_eval.py vertex_ai 3   # provider, rounds
```

## Shared infrastructure with fe-be

This service is tightly coupled to `fe-be` in two ways worth knowing before
changing either repo:

- **Same Postgres database.** Not just "reachable" — `PostgresChunkStore`
  writes ingestion-progress fields (`totalChunks`, `processedChunks`,
  `totalPages`, `processedPages`, `normalizedObjectKey`, `cancelRequested`)
  **directly into `fe-be`'s own `documents` table** via raw SQL, so the
  NestJS-side document list can show live progress. A schema change to
  that table on the `fe-be` side will silently break ingestion progress
  here with no compile-time warning (different language, different repo).
- **Same MinIO bucket.** Documents, normalized text, and attachments are
  all read/written by object key in the one bucket `fe-be` also uses —
  there's no ownership boundary enforced between the two services at the
  storage layer.

## Known gaps in `ai-service-architecture.md`

That doc is a good high-level starting point but has drifted in a few
places — trust this README/the code over it for:

- The LLM is **Gemini** (via `google-genai`, AI Studio or Vertex AI), not
  OpenAI as the diagram states.
- The API surface is larger than the two endpoints shown (see
  [API surface](#api-surface) above).
- Ingestion is structure-aware (Article/Clause/Point), not generic
  size-based chunking.
- PostgreSQL is correctly "backup", but the diagram doesn't show it also
  being written to for cross-service progress tracking (see above).

## Development conventions

Read this before changing code here.

**Layout**

```
src/
├── main.py        FastAPI app, registers one router per resource
├── api/           thin routers (APIRouter(prefix=..., tags=[...])) — parse request, call a service, return a schema
├── schemas/       Pydantic request/response models + StrEnums (AskStatus, AskIntent...) — this IS the contract with fe-be
├── services/      all logic: AskService (LangGraph), ingestion, parsers/, chunker, stores, Gemini calls
├── core/          Settings (config.py), Gemini provider/client
└── prompts/       every prompt and fixed reply as .md files
tests/             pure unit tests, no infra
evals/             offline LangSmith evals
scripts/           debugging/ops tools, never imported by the app
```

**Rules**

- Code, identifiers, comments and docs are in English; comments explain *why*.
  Prompt files and user-facing fixed replies are written in Vietnamese (the
  corpus language) — other languages come from `*_translations/<lang>.md` or
  on-the-fly translation.
- **Config**: every new setting is a field on `Settings` in
  `src/core/config.py`, plus a placeholder in `.env.example` and a row in the
  [Environment variables](#environment-variables) table. Don't read
  `os.environ` directly.
- **Prompts**: never inline prompt text in Python. Add a `.md` file under
  `src/prompts/` and load it at module level with `load_prompt()` /
  `load_prompt_dir()`.
- **Graph changes**: `/ask/stream` re-implements the node sequence by hand
  (see [Streaming](#streaming)) — any change to the graph must be made in both
  paths. Then update `tests/test_ask_service_graph.py`, regenerate
  `graph_diagram.mmd`, and update [Ask / RAG flow](#ask--rag-flow).
- **Contract with fe-be**: `src/schemas/` mirrors the TS interfaces in
  `fe-be/backend/src/modules/ai/ai.service.ts`. Adding/renaming a field or a
  status value needs a matching `fe-be` PR (link them). Prefer additive,
  optional fields so either side can deploy first.
- **Shared Postgres**: `fe-be` migrations own the schema of its tables. From
  here, only write the documented ingestion-progress columns of `documents`
  (see [Shared infrastructure](#shared-infrastructure-with-fe-be)); never add
  migrations for `fe-be` tables in this repo.
- **Privacy**: never log question/answer/attachment content (node metrics log
  only ids and durations); LangSmith tracing stays limited to `evals/` and
  `scripts/debug_ask.py`.
- **Tests**: new logic gets unit tests that mock Gemini/ES/Postgres/MinIO
  (see `tests/conftest.py`); `poetry run pytest` must pass without a `.env`.
- Add dependencies with `poetry add` (dev-only: `poetry add --group dev`).

## Git workflow & commits

- Remote: `origin` = `LegalMateVN/ai`.
- Branches: `main` = stable/release, `develop` = integration. Work on
  `feat/<topic>`, `fix/<topic>`, `perf/<topic>`, `docs/<topic>` branched from
  `develop`; PR into `develop`; merge `develop` → `main` for a release.
- Commits follow **Conventional Commits** in English, imperative mood, with
  the area as scope: `feat(retrieve): ...`, `fix(ingestion): ...`,
  `perf(ask): ...`, `docs: ...`.

## Future improvements

Not tracked as tickets anywhere else at time of writing — worth revisiting
post-handoff:

- No CI test gate — `pytest`/`evals` are run manually; consider wiring unit
  tests into whatever CI the org adopts.
- No retry/circuit-breaker around Elasticsearch/Postgres calls in the
  request path (only Gemini calls have retry/backoff).
- `evals/dataset.py` depends on a specific pre-ingested document with no
  setup script to reproduce that state from scratch (see [Evals](#evals)).
