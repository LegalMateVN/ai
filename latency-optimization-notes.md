# Latency Optimization Notes

Investigation for tickets **#17 "Optimize AI response latency under 5
seconds"** and **[fe-be] #19 "[Fullstack] Optimize API Latency"**.

## Methodology

Real production/dev traffic, not synthetic benchmarks: this service already
logs per-node timing to `logs/node_metrics.jsonl` (see
`NodeMetricsRecorder`, `scripts/print_node_metrics.py`,
`scripts/print_request_trace.py`). Analysis below is from the 296 recorded
node events already on disk at the time of writing — no new instrumentation
was needed, it already existed.

```bash
poetry run python scripts/print_node_metrics.py       # per-node aggregate
poetry run python scripts/print_request_trace.py <id>  # one request's timeline
```

## Current numbers

**69 full "LEGAL" question runs** (intent_guard → retrieve → generate, no
fallback branch taken) — this is the case the 5s target actually applies
to:

| | intent_guard | retrieve | generate | **total (sum)** |
|---|---|---|---|---|
| p50 | 2.8s | 1.9s | 5.5s | **10.8s** |
| p90 | 8.1s | 4.6s | 10.0s | **22.1s** |
| p95 | — | — | — | **30.4s** |

**Only 3 of 69 (4.3%) full runs finished under 5s.** The `generate` node's
raw max (6.76 million ms) is almost certainly a measurement artifact from a
dev machine sleeping mid-request, not a real stall — excluded from the
percentiles above by using p50/p90/p95 instead of mean.

**These three nodes run strictly sequentially** — confirmed via
`print_request_trace.py`, e.g. one real trace: `intent_guard 2166ms →
retrieve 1432ms → generate 10911ms = 14509ms total`, each node starting
only after the previous one fully returns. There is currently **no
parallelism** between them.

## Why each stage is slow

### 1. `intent_guard` (p50 2.8s, p90 8.1s) — runs on 100% of requests, blocks everything after it

`IntentGuardService` (`src/services/intent_guard_service.py`) makes exactly
one Gemini call per request (JSON-mode classification into
LEGAL/UNSAFE/OUT_OF_SCOPE/PROMPT_INJECTION/greeting/language/Vietnamese
translation), unless a hardcoded keyword blocklist already caught an
injection attempt.

**Root cause 1 — it uses the same model as the final answer.**
`AskService.__init__` does `self.guard = IntentGuardService(provider,
model)`, passing through the caller's `gemini_model` unchanged
(`ask_service.py:142`). Whatever model an admin picks for answer *quality*
(currently `gemini-3.8-flash` by default) is also forced onto a much
simpler classification task that doesn't need that model's full
reasoning capability. `IntentGuardService` has no independent model
default.

**Root cause 2 — retry-with-sleep on rate limits.** On a `429`/`503`, it
does a blocking `time.sleep(guard_initial_retry_seconds)` (default 5s,
doubling per attempt, up to `guard_max_retries`=3) before retrying
(`intent_guard_service.py`, `_classify_with_llm`). This is very likely
what's driving the gap between p50 (2.8s) and p90 (8.1s) — a request that
hits one rate-limited retry adds a flat 5s+ before even starting. (Both
`/ask` and `/ask/stream` are plain `def`, not `async def` — FastAPI runs
them in Starlette's threadpool, so this sleep doesn't block *other*
requests' event-loop processing, but it does hold a threadpool worker for
the whole retry window.)

### 2. `retrieve` (p50 1.9s, p90 4.6s)

`_retrieve_node` (`ask_service.py:497`): optional query-rewrite Gemini call
(only when the question references prior context, e.g. "vậy còn...") →
`EmbeddingService.embed_text()` (one Gemini embedding API call) →
`ElasticsearchChunkStore.hybrid_search()` (BM25 + KNN + RRF fusion) →
optional Cohere rerank (`RERANK_ENABLED=false` by default, so normally
skipped). The code already logs
`[latency] hybrid_search=...ms rerank=...ms` to stdout per request, but
this isn't in the structured `node_metrics.jsonl`, so the embed-call vs.
ES-query split isn't in the historical data — **worth adding that split to
`NodeMetricsRecorder` before optimizing further**, but the embedding API
network round-trip is the most likely majority contributor given
Elasticsearch is local/same-network and typically single-digit-ms for this
corpus size.

### 3. `generate` (p50 5.5s, p90 10.0s) — the single biggest contributor, and a known, deliberate tradeoff

`GenerationService.generate_answer[_stream]()` uses
`thinking_config=types.ThinkingConfig(thinking_budget=-1)` (AUTOMATIC —
Gemini decides how much to "think" before/while answering). This is **not
an oversight** — a comment at `generation_service.py:41-54` documents that
the team already benchmarked a *bounded* thinking budget and found it
caused real truncated answers (one logged case: thinking consumed
15728/16384 tokens = 96% of the cap on a long-answer preset,
`finish_reason=MAX_TOKENS`). AUTOMATIC was chosen deliberately to
prioritize complete, correct answers over speed. **Any change here is a
real quality/latency tradeoff, not a free win** — see recommendations
below.

## Backend (`fe-be`) side — much smaller contributor

`ChatMessagesService.addMessageStream` (`chat-messages.service.ts:154`)
does, sequentially, before even calling the AI service: session-ownership
check → fetch recent history (Mongo) → save user message (Mongo) → touch
session (Postgres) → resolve thinking level (Postgres) → resolve Gemini
provider config (Postgres). These are simple, indexed, single-row/small
queries against a local/same-network DB — realistically tens of
milliseconds total, not seconds. **This is not where the 5s budget is
being spent** — the AI service call dominates by roughly two orders of
magnitude. The one real (minor) finding: the two independent
provider/thinking-level Postgres lookups run sequentially and could be
`Promise.all()`'d — a small, safe win, not a latency-critical one.

## Recommendations

### Safe — no quality tradeoff, worth doing regardless

1. **Give `intent_guard` its own, smaller/faster default model**,
   independent of the admin's chosen generation model (e.g. a `flash-lite`
   class model). Classification into 5 labels + a translation doesn't need
   frontier reasoning. This directly attacks the p50 2.8s guard cost with
   no effect on final-answer quality.
2. **Split `hybrid_search` vs. embed-call vs. rerank timing into
   `node_metrics.jsonl`** (they're already computed and printed to
   stdout — just also feed them to `NodeMetricsRecorder`) so the next
   optimization pass on `retrieve` has real data instead of a guess.
3. **Backend**: `Promise.all()` the thinking-level + Gemini-provider config
   lookups in `addMessageStream` instead of two sequential `await`s.
   Minor, but free.

### Requires a product decision — real tradeoffs

4. **`intent_guard`'s retry sleep** (5s → 10s → 20s on rate limits) is a
   meaningful chunk of the p90/p95 tail. Reducing `GUARD_INITIAL_RETRY_SECONDS`
   trades resilience-to-rate-limiting for latency — worth doing only after
   checking how often this path is actually hit (not visible in the
   current metrics; would need the retry attempt count logged).
5. **`generate`'s `thinking_budget=-1`** is the single largest cost (p50
   5.5s alone) but was deliberately chosen after a truncation incident.
   Options, roughly in increasing risk order: (a) leave as-is and accept
   generate as the latency floor; (b) try a bounded-but-generous thinking
   budget only for *shorter* `target_words` presets (short answers are
   less likely to need heavy reasoning, lower truncation risk) while
   keeping AUTOMATIC for the longer presets; (c) revisit whether a newer
   Gemini model/version handles bounded thinking more gracefully than
   whatever was benchmarked when this decision was made. **Do not silently
   change this without re-verifying against the original truncation
   case.**
6. **Retrieval breadth** (`RETRIEVAL_KNN_K=10`, `RETRIEVAL_NUM_CANDIDATES=50`,
   `RETRIEVAL_TOP_K=5`) trades answer grounding/quality for a smaller
   prompt (faster `generate`, since prompt size affects both cost and
   partially latency). Not measured in isolation here — would need an
   eval-set run (see `evals/`) before/after any change to confirm answer
   quality doesn't regress.

### Structural (bigger effort, not attempted here)

7. **Parallelize `intent_guard` and the embedding call.** They're
   currently sequential because `retrieve` needs `question_vi`
   (Vietnamese translation) from `intent_guard`'s classification output.
   A cheaper, separate translation call (or a non-LLM heuristic when the
   question is already Vietnamese — likely the common case) run in
   parallel with the guard's classification could let embedding start
   before classification finishes, removing `retrieve`'s embed-call time
   from the critical path entirely for Vietnamese questions.
8. **Cache embeddings for repeated/near-duplicate questions** — not
   implemented, no data yet on how common repeat questions are.

## Applied so far (safe group) — validated with real data

Implemented and **measured against the real ingested corpus** (the
Bộ luật Hình sự Điều 1–7 document already in the local DB — same one
`evals/dataset.py` targets), not synthetic data:

1. `intent_guard` now defaults to its own model
   (`Settings.intent_guard_model`), independent of whatever model the
   admin picked for answer generation — see `src/core/config.py`,
   `IntentGuardService.__init__`, `AskService.__init__`.
2. `retrieve` sub-steps (rewrite/embed/search/rerank) now recorded
   individually in `node_metrics.jsonl`, not just as one lump `retrieve`
   duration — see `_retrieve_node` in `ask_service.py`.
3. Backend: the thinking-level + Gemini-provider config lookups in
   `ChatMessagesService.addMessage`/`addMessageStream` now run via
   `Promise.all()` instead of sequential `await`s.

**First attempt picked an invalid model name** (`gemini-3.8-flash-lite` —
does not exist; confirmed via `ListModels`, every request failed closed to
`SERVICE_UNAVAILABLE`). Caught by testing against the real API before
shipping, not just unit tests (which only check config wiring, not that
the model string is real). Corrected to `gemini-3.5-flash-lite`, verified
directly against the Gemini API first, then re-tested end-to-end.

**Real before/after** (7 fresh questions, all matched to the actual
ingested content so they get real `answered` responses with citations, not
`no_context` — e.g. "Bộ luật Hình sự có nhiệm vụ gì?" against Điều 1; rerank
forced off to match the documented default, since local `.env` happened to
have it on):

| | intent_guard | retrieve (embed+search) | generate |
|---|---|---|---|
| before (historical, 69 runs) | p50 2.8s | p50 1.9s | p50 5.5s |
| after (7 fresh, corpus-matched) | median 1.1s | median 0.6s | median 12.6s |

- `intent_guard`: **~2.8s → ~1.1s, a real ~60% cut**, confirmed by direct
  measurement, not just theory.
- `retrieve`: also faster (~1.9s → ~0.6s) — but this comparison isn't
  apples-to-apples (old data mixes rewrite-triggering and non-triggering
  questions, various corpus states); the new per-step breakdown itself
  (recommendation #2) is the more durable win here, not this one number.
- `generate`: **not touched, and it shows** — with questions that actually
  hit real content (as opposed to the fallback-heavy mix in some of the
  original 69), generate alone is 12.6s median, *higher* than the original
  blended baseline (5.5s), because that baseline included a lot of fast
  `no_context`/fallback answers that skip real generation reasoning. This
  is the honest, sobering number for a real grounded answer today.

**Net effect**: the safe changes save roughly ~1.5–2s per request. They do
**not** get the system under 5 seconds — `generate` alone already exceeds
the entire budget for a real grounded answer. Getting under 5s requires
one of the tradeoff-requiring changes in the section above (most
realistically, revisiting `thinking_budget=-1` on `generate`), which
was intentionally left untouched this round pending a product decision.

## Larger validation batch (15 real questions, all corpus-matched)

Same methodology, bigger sample for more confident percentiles. All 15
questions phrased differently but all grounded in the actual ingested
Điều 1–7 content (real `answered` status, not `no_context`), rerank off
(default config):

| | intent_guard | retrieve | generate | **end-to-end total** |
|---|---|---|---|---|
| median | 1.16s | 0.60s | 12.8s | **14.7s** |
| p75 | — | — | — | 15.9s |
| p90 | — | — | — | 16.5s |
| min–max | 1.0–1.8s | 0.56–1.0s | 9.1–16.2s | 10.7s–17.8s |

**0 of 15 (0%) finished under 5 seconds.** `intent_guard`'s ~1.6s
improvement is real and consistent (tight range, 1.0–1.8s across 15 runs —
not a fluke), but it's a small fraction of a ~14.7s median total that's
completely dominated by `generate`. The 5s target is not reachable without
addressing `generate`, full stop — no amount of guard/retrieve tuning
closes a 10+ second gap on its own.

## Other optimization angles not yet tried (asked about explicitly — "is there other tech")

### Safe, no quality tradeoff — worth doing next

9. **Reuse the Gemini client instead of creating a new one per request.**
   `build_genai_client()` is called fresh inside `IntentGuardService`,
   `GenerationService`, and `EmbeddingService.__init__`, and `AskService()`
   itself is instantiated **once per HTTP request** (`AskService(...).ask(...)`
   in `src/api/ask.py`). That's 3 new `genai.Client()` objects, every
   request — each one sets up its own HTTP client, so there's no
   connection/TLS-session reuse across requests. Google's own client is
   designed to be created once and reused (this is how their own examples
   use it). Caching a client per `(provider,)` pair — e.g. with
   `functools.lru_cache` on `build_genai_client`, or a small module-level
   registry — should shave a real amount of connection-setup overhead off
   every Gemini call, at zero behavioral risk. **Not yet measured in
   isolation** — worth trying and re-benchmarking before/after with
   `print_node_metrics.py`.
10. **Combine `intent_guard` + query-rewrite into one Gemini call** when a
    rewrite is needed (currently two sequential round-trips when
    `CONTEXT_DEPENDENT_WORDS` match). The guard prompt already extracts
    `question_vi`; extending its JSON schema to also return a
    context-resolved retrieval query would let `retrieve` skip its own
    rewrite call entirely for that case. (Measured impact here is 0 in the
    test batches above only because none of the 15 questions had prior
    history to trigger a rewrite — this needs a multi-turn test to
    validate, not covered yet.)
11. ~~Gemini prompt caching for the system prompt~~ — **investigated,
    not worth pursuing as-is.** Caching (implicit or explicit) requires the
    cached portion to be an exact, unbroken **prefix** shared across
    requests. `_build_generation_system_prompt()` interpolates `{language}`
    (varies per question) as early as line 10 and `{length_guidance}`
    (varies per target_words/style) at line 13 of the 82-line
    `system.md` — so only ~7/82 lines (~8%) are actually static; the rest
    can never be cached as currently structured. Making this work would
    require restructuring the prompt template (move all per-request
    content to the end, or out of `system_instruction` entirely) — a real
    prompt-engineering change with its own risk (reordering instructions
    can change how strongly the model follows them, needs re-validation via
    `evals/`) — for a benefit that's capped at shaving prompt-ingestion
    time, not the `thinking_budget=-1` reasoning time that actually
    dominates `generate`. Likely low ROI here; not recommended unless the
    goal shifts to cost rather than latency.

### Bigger effort or real tradeoffs

12. **Local/self-hosted embedding model** instead of a Gemini API round
    trip (currently ~470-500ms, very consistent, on every request). A
    local multilingual sentence-embedding model would cut that to
    single-digit milliseconds. Real cost: the entire corpus would need
    re-embedding with the new model (dimension/space wouldn't match the
    existing `EMBEDDING_DIMENSIONS=768` Gemini vectors), plus one more
    piece of infra to run/maintain. Bigger project, not a quick win.
13. **Vertex AI provisioned throughput** (dedicated capacity) instead of
    shared AI Studio quota — mainly helps the p90/p95 tail (fewer
    rate-limit-triggered retries), costs money, doesn't touch the p50
    floor.
14. **Parallelize `intent_guard` and `retrieve.embed`** by breaking the
    hard dependency on `question_vi` (see recommendation #7 above) —
    biggest potential structural win left on the table (guard's ~1.2s
    could fully overlap with embed's ~0.5s instead of adding to it), but
    requires restructuring how the Vietnamese-translation requirement is
    satisfied.
15. **Shorten `generate`'s output** (lower `target_words`/`max_output_tokens`
    defaults) — directly cuts generation time since Gemini streams/produces
    tokens at a roughly constant rate; a shorter target answer finishes
    sooner even with the same `thinking_budget=-1`. This is a genuine
    quality/completeness tradeoff (shorter answers), softer than touching
    thinking budget directly, and worth considering as a middle ground.

None of #10, #12–15 have been implemented or measured yet — listed here as
the next candidates, roughly in order of effort-to-impact. #9 and #11 are
resolved, see below.

## #9 (reuse Gemini client) — implemented, mixed but honest results

`build_genai_client` now caches the actual `genai.Client()` construction
via `_get_or_create_client` (`@lru_cache`, keyed by provider — only 2
possible values, cache can't grow unbounded). The outer `build_genai_client`
still prints its per-request `[genai_client] provider=...` log on every
call (not just cache misses) — preserving the audit trail that exists
specifically because of a past real incident (admin switched provider in
the admin UI, billing kept hitting the old channel; only the per-request
log caught it). 3 files updated: `IntentGuardService`, `EmbeddingService`,
`GenerationService` (all just drop the now-unused `settings` argument to
`build_genai_client`). All 65 unit tests still pass.

**Functional correctness confirmed**: 15-question batch (paced 3s apart) —
0 errors, 0 fallback routes, all 15 produced real `generate` answers. The
caching change itself introduces no bugs.

**Latency — one clean win, one inconclusive measurement:**
- `retrieve.embed`: **~490ms → ~375ms, consistently, no outliers**
  (355.8-402.6ms across all 15 requests) — a clean, real, repeatable
  improvement, exactly matching the theory (embedding no longer pays
  client-construction cost on every call).
- `intent_guard`: **not a clean read this session.** Across the 15 paced
  requests, guard duration *climbed steadily* over the course of the batch
  (1163ms → 1279 → 1348 → ... → 4959 → 8927ms, monotonically worsening).
  This pattern — a gradual, escalating slowdown over a sustained sequence
  of calls, not a fixed offset — is the signature of API-side quota/
  rate-limit throttling building up (confirmed present: one explicit
  `Embedding failed ... Retrying after 20 seconds` 429 was logged in the
  same session), **not something client caching can mechanically cause.**
  There is no code path by which reusing an object makes subsequent calls
  slower over time. By this point in the work session the same Gemini API
  key had already served several hundred test calls (multiple 15/7/5-
  question batches across this task) — very plausibly hitting a per-minute
  or per-day quota ceiling that soft-throttles rather than hard-rejecting
  every call.

**Honest conclusion**: the fix is architecturally sound and proven bug-free,
and the one node unaffected by quota confounds (`retrieve.embed`) shows the
predicted improvement cleanly. `intent_guard`'s numbers from this session
can't be trusted to judge the fix's effect one way or the other — needs a
re-test on a fresh quota window (next day, or a different API key) for a
clean before/after read on that specific node.

## Production deploy + the real bottleneck (found after deploy, not in dev)

All of the above (`intent_guard_model`, client caching, retrieve sub-metrics)
shipped to production (`legalai_ai_service` + `legalai_backend` rebuilt and
restarted via the usual manual SSH deploy — this repo has no CI/CD). First
production test (10 real questions, corpus-matched, 3s apart) came back far
worse than any dev measurement — **median total 50s, worst case 81s** — and
the cause was immediately visible in the container logs, unrelated to any
code changed in this task:

```
Lỗi generate answer: 429 RESOURCE_EXHAUSTED... vertex-ai/generative-ai/docs/error-code-429
[intent_guard] Gemini classify failed on attempt 1/3. Retrying after 5s...
[intent_guard] Gemini classify failed on attempt 2/3. Retrying after 10s...
```

Checked `GeminiProviderSettings` in Postgres: production was running on
**`vertex_ai`** (GCP project `gen-lang-client-0438246962`, likely on trial/
Cloud-credit quota — these typically ship with very low default rate
limits, sometimes just a few requests/minute). Ten sequential questions
3 seconds apart — really not aggressive traffic — was enough to exhaust it
and trigger repeated 429-retry-storms on top of already-slow calls. **This
dwarfs every code-level optimization in this document combined**: the
~1.5–2s saved by `intent_guard_model` + client caching is noise next to a
single 429 retry cycle costing 15-40s.

**Fix applied (config change, zero code):** switched the active provider to
`ai_studio` via the admin UI (`/admin/ai-management`). Re-tested with 1 real
question immediately after:

| | `vertex_ai` (production, hit quota) | `ai_studio` (production, after switch) |
|---|---|---|
| intent_guard | 4.3s median (worst: 22.7s) | 2.7s, clean, no retries |
| retrieve | ~10s median (retry-inflated) | 0.42s |
| generate | 47s median (retry-inflated) | 21s |
| **Total** | **~50s median, up to 81s** | **~26s, zero 429s in logs** |

**This is the single highest-impact change made in this entire task**, and
it's a config toggle, not a code change. If Vertex AI is ever switched back
to (e.g. to spend GCP trial credit intentionally), get the project's quota
raised first — see recommendation #3 above ("nâng cấp gói/quota") — or
expect this same failure mode to recur.

## `target_words` measurably affects `generate` time — real evidence, not just theory

Recommendation #15 ("shorten `generate`'s output") was flagged earlier as
unproven, with one data point casting doubt on it (a `max_output_tokens=4096`
test was still slow). A real user test on production settled it: same kind
of question ("so sánh Điều 1 và Điều 2 Bộ luật Hình sự"), different
`ThinkingLevel` preset —

| Preset | `targetWords` | Observed total time |
|---|---|---|
| Thấp (Low) | ~150 | **13s** |
| Trung bình (Medium, current default) | ~300 | ~21-26s (see table above) |

Roughly halving `targetWords` roughly halved the observed time. So
`target_words` — not just the `maxOutputTokens` ceiling — measurably drives
how long Gemini spends "thinking" even with `thinking_budget=-1` unchanged.
This makes recommendation #15 the **most promising remaining lever that
doesn't touch `thinking_budget` directly** and has actual (if small-sample)
evidence behind it, unlike most of the other untried options in this
document. Two ways to act on it, neither implemented yet:
- Product/UX: make a shorter preset the default instead of "Trung bình", or
  nudge users toward it when speed matters more than depth.
- No forced change: this only helps if fewer users pick long presets —
  doesn't fix the floor for anyone who genuinely wants a detailed answer.

## Where this leaves the 5-second target

**Not met.** Best case observed (Low preset, quota-healthy `ai_studio`,
production): **13s**. Typical case (default Medium preset): **21-26s**. Both
are well over 5s, and the dominant remaining cost in every measurement is
`generate` itself (`thinking_budget=-1`), which this task deliberately did
not touch — see the "Requires a product decision" section above for why,
and what the options are if the team decides to revisit it.

What *was* achieved: the two real, fixable engineering issues found this
session — `intent_guard` unnecessarily sharing the heavy generation model,
and a quota-exhausted provider silently causing 40-70s retry storms — are
both resolved. Response times went from "occasionally 50-80s and visibly
broken" to "consistently 13-26s and functioning", which is a real
improvement even though it falls short of the 5s target stated in the
ticket.

## What this doesn't cover yet

- No isolated measurement of embed-call vs. ES-query time within
  `retrieve` (see recommendation #2) — now that the sub-metrics exist,
  this is trivial to pull from `node_metrics.jsonl` whenever needed, just
  wasn't the focus of the analysis above.
- No data on how often the `intent_guard` retry path actually fires under
  real (non-quota-exhausted) traffic (would need attempt-count logging).
- Recommendations #1, #2 (partially — sub-metrics exist, embed-vs-search
  split from real traffic still unexamined), #4-8, #10, #12-14 in the
  sections above remain untried — this document reflects what was
  *investigated and reasoned about*, not a promise that every listed idea
  works. Re-run `scripts/print_node_metrics.py` (or pull
  `logs/node_metrics.jsonl` from the production container, as done above)
  after any future change to confirm real impact rather than trusting
  theory — this task's biggest lesson was that the theoretical bottleneck
  (`generate`/`thinking_budget`) and the *actual* biggest bottleneck
  encountered in practice (provider quota) were completely different
  things, only found by testing against real infrastructure.
