# Kế hoạch nâng cấp AI chatbot cho người dùng (LegalMateVN)

Ngày: 16/11/2026 · Phạm vi: repo `ai` (chính), `fe-be` (backend + FE, thay đổi nhỏ)

Tài liệu này gồm 4 phần:

1. Bỏ câu trả lời cố định
2. Bộ nhớ hội thoại (history)
3. Tìm trên web khi không có tài liệu
4. Góp ý nâng cấp thêm

Cuối tài liệu là thứ tự triển khai.

---

## Hiện trạng (đã đọc code)

Graph trong `src/services/ask_service.py`:

```
START → intent_guard ─┬─ LEGAL ──────────► retrieve ─┬─ có tài liệu ──► generate ─► END
                      │                              └─ không có ─────► fallback  ─► END
                      ├─ LEGAL (reformat) ► reformat ─► END
                      ├─ LAWYER ──────────► lawyer_lookup ─► END
                      ├─ GUIDE ───────────► platform_guide ─► END
                      ├─ UNSAFE ──────────► safety_fallback ─► END
                      ├─ OUT_OF_SCOPE ────► out_of_scope_fallback ─► END
                      ├─ PROMPT_INJECTION ► security_fallback ─► END
                      └─ SERVICE_UNAVAILABLE ► service_unavailable_fallback ─► END
```

Các node đang trả câu **cố định**:

| Node | Câu dùng | Cách trả hiện tại |
|---|---|---|
| `safety_fallback` (UNSAFE) | `messages/unsafe_answer.md` | Gọi Gemini chỉ để **dịch** (temperature 0), nên lần nào cũng y hệt |
| `out_of_scope_fallback` | `out_of_scope_answer.md` / `greeting_answer.md` | Như trên |
| `fallback` (không có tài liệu) | `FALLBACK_ANSWER` | Như trên |
| `security_fallback` (LLM phát hiện) | `security_answer_translations/vi.md` | Như trên |
| `security_fallback` (chặn bằng từ khoá) | `security_answer_translations/*` | Câu tĩnh, chọn theo langdetect, không gọi LLM |
| `service_unavailable_fallback` | `service_unavailable_translations/*` | Câu tĩnh (Gemini đang lỗi nên không gọi được) |
| Lỗi generate | `generation_error_translations/*` | Câu tĩnh |

Ngoài ra, khi `generate` thấy tài liệu không liên quan thì model trả `<<NO_CONTEXT>>` + một câu tự viết. Cũng dừng ở đó, không có hướng đi tiếp.

**History:** backend (`chat-messages.service.ts`, `HISTORY_LIMIT = 10`) gửi 10 tin. AI chỉ lấy 5 **tin** cuối (`chat_history_max_turns = 5`), tức khoảng 2 câu hỏi + 3 câu trả lời. Tin cũ nhất thường là một câu trả lời bị mất câu hỏi đi kèm. Các tin cũ hơn mất hẳn. Riêng yêu cầu "tóm tắt cả cuộc trò chuyện" thì đọc tối đa 40 tin.

---

## Phần 1. Không node nào trả câu cố định nữa

### Ý tưởng

Thay lần gọi **dịch** hiện có bằng một lần gọi **sinh câu trả lời**. Số lần gọi Gemini không đổi, nên latency gần như giữ nguyên. Câu cố định cũ vẫn giữ lại với 2 vai trò:

- **Ý chính bắt buộc** đưa vào prompt (để model không lệch chính sách).
- **Phương án dự phòng** khi lần gọi sinh câu bị lỗi.

### Thiết kế

- Service mới `ResponseComposer` (hoặc thêm method trong `GenerationService`): `compose(kind, question, recent_history, language, repeat_count, practice_area)`.
- Prompt riêng cho từng loại, đặt trong `src/prompts/responses/`: `unsafe.md`, `out_of_scope.md`, `greeting.md`, `security.md`, `no_context.md`.
- Model: `intent_guard_model` (bản lite, nhanh, rẻ), temperature 0.7, `max_output_tokens` khoảng 700.
- **Stream** từng đoạn như `generate`. Hiện các node fallback trả một cục.
- **Đếm số lần lặp `repeat_count`:** backend gửi kèm `status` của từng tin trong history. Mongo đã lưu trường này, chỉ cần map thêm vào `AskChatTurn` và thêm `status` vào `ChatTurn`. AI đếm số tin assistant có cùng status (vd `unsafe`) trong phiên. Đổi này cũng giúp bỏ kiểu so chuỗi sentinel trong `_last_real_assistant_turn`.

### Hành vi theo từng loại

**UNSAFE** (vd "tôi muốn thủ tiêu người"), tăng dần theo `repeat_count`:

| Lần | Nội dung |
|---|---|
| 1 | Từ chối rõ ràng nhưng không cộc lốc. Hỏi thăm tình huống. Gợi ý hướng an toàn (hoà giải, trình báo). |
| 2 | Giải thích kỹ hơn: hậu quả pháp lý ở mức khái quát (tội danh, khung hình phạt chung), các kênh hỗ trợ: 113 (công an), 115 (cấp cứu), 111 (bảo vệ trẻ em), tư vấn tâm lý. |
| ≥3 | Như lần 2, thêm gợi ý kết nối luật sư theo `practice_area` và nhấn mạnh hỗ trợ khẩn cấp nếu có nguy hiểm thật. Mỗi lần diễn đạt khác đi. |

Ràng buộc cứng trong prompt:

- Tuyệt đối không mô tả cách thực hiện, công cụ, cách né tránh phát hiện.
- Không phán xét, không doạ nạt.
- Nếu câu chữ cho thấy người dùng có nguy cơ tự hại thì ưu tiên đường dây hỗ trợ.

Có thể làm thêm (tuỳ chọn, cộng khoảng 1s): chạy `retrieve` với câu "hậu quả pháp lý của hành vi …" để dẫn đúng điều luật có `[[n]]`, thay vì nói chung chung.

**OUT_OF_SCOPE**: trả lời tự nhiên đúng câu được hỏi, giải thích ngắn vì sao nằm ngoài phạm vi. Nếu chủ đề có góc pháp lý thì gợi ý cách hỏi lại (vd hỏi nấu ăn → "nếu bạn kinh doanh quán ăn, mình có thể giúp về giấy phép ATTP…").

**Greeting**: chào lại theo ngữ cảnh. Lần đầu giới thiệu khả năng, các lần sau không lặp lại nguyên đoạn giới thiệu.

**PROMPT_INJECTION (LLM phát hiện)**: từ chối lịch sự, không tiết lộ gì, kéo về câu hỏi pháp lý. Prompt cấm nhắc nội dung system prompt.

**PROMPT_INJECTION (chặn bằng từ khoá)**: **vẫn tĩnh**, vì lớp này phải độc lập với LLM. Chỉ thêm 3–4 biến thể mỗi ngôn ngữ và chọn ngẫu nhiên.

**SERVICE_UNAVAILABLE / lỗi generate**: **vẫn tĩnh** vì Gemini đang lỗi. Thêm biến thể chọn ngẫu nhiên.

**No context**: chuyển sang Phần 3 (tìm trên web). Nếu web cũng không có thì mới sinh câu giải thích, gợi ý cách hỏi lại và gợi ý luật sư.

### File thay đổi

- `ai`: `ask_service.py` (các node fallback, nhánh stream), `generation_service.py`, `schemas/ask.py` (`ChatTurn.status`), prompts mới, tests.
- `fe-be/backend`: `getRecentHistory` gửi thêm `status`.

---

## Phần 2. Bộ nhớ hội thoại: cửa sổ gần + tóm tắt cuộn

### Đề xuất

- Giữ **nguyên văn 3 cặp hỏi–đáp gần nhất (6 tin)**.
- Phần cũ hơn được gói thành **một bản tóm tắt cuộn** khoảng 500 từ (lúc đầu là 250, nâng lên 500 ngày 17/11/2026 để phiên dài nhiều chủ đề không bị nén quá mức), lưu theo phiên chat.

```
[TÓM TẮT CÁC LƯỢT TRƯỚC]  ← historySummary (≤ ~500 từ)
[3 CẶP HỎI–ĐÁP GẦN NHẤT]  ← nguyên văn
[CÂU HỎI HIỆN TẠI]
```

### Cách cập nhật tóm tắt (không làm chậm câu trả lời)

1. Phiên chat (Mongo/Postgres phía backend) có thêm `historySummary` và `summarizedUpToMessageId`.
2. Sau khi lưu xong câu trả lời, backend kiểm tra: nếu có **≥ 2 cặp** đã rơi ra khỏi cửa sổ 3 cặp mà chưa được tóm tắt, thì gọi endpoint mới `POST /summarize-history` **chạy nền** (không await trên đường trả lời).
3. Endpoint nhận `old_summary + các lượt mới rơi ra` và trả `new_summary`. Dùng model lite và một prompt mới `generation/summarize_history.md`. Đây là bộ nhớ nội bộ, giữ dữ kiện: tình huống người dùng, các bên, ngày, số tiền, địa điểm, kết luận đã đưa ra, điều luật đã dẫn, điều người dùng muốn. Prompt cũ `summarize_conversation.md` là bản tóm tắt cho người dùng đọc nên giữ nguyên cho tính năng recap.
4. Mỗi câu hỏi, backend gửi `history` (6 tin) + `history_summary`.

Tính năng "tóm tắt cả cuộc trò chuyện" có thể dùng `history_summary` + cửa sổ thay vì đọc 40 tin. Như vậy nhanh và rẻ hơn, nhưng vẫn giữ trích dẫn qua `citations` của các tin trong cửa sổ.

### Vì sao chọn 3 cặp

- Một câu trả lời thường khoảng 600–1.000 từ, tức khoảng 1–1,5k token tiếng Việt. 3 cặp + tóm tắt ≈ **4–5k token đầu vào** cho node `generate`.
- Token đầu vào trên Gemini Flash rẻ. Mỗi 1k token chỉ cộng thêm vài chục ms prefill. Latency chủ yếu nằm ở **phần sinh ra**, không phải phần đọc vào.
- 5 cặp tốn gấp đôi nhưng lợi ích thêm nhỏ, vì phần cũ đã có tóm tắt giữ dữ kiện.
- Hầu hết câu hỏi nối tiếp ("thế còn…", "mức phạt này…") chỉ trỏ về 1–2 lượt trước.
- Nên đặt 3 thành biến cấu hình (`chat_history_window_pairs`) để đo bằng eval rồi chỉnh.

### Riêng intent_guard

Node này chạy ở **mọi** câu hỏi, nên chỉ nhận:

- bản tóm tắt,
- 2 cặp gần nhất,
- mỗi câu trả lời cắt còn khoảng 600 ký tự và bỏ marker `[[n]]`.

Như vậy guard có ngữ cảnh tốt hơn hiện tại mà prompt vẫn nhỏ.

### Dự phòng

Nếu chưa có tóm tắt (phiên cũ, hoặc tác vụ nền lỗi) thì dùng cửa sổ 3 cặp như bình thường, và lần sau tóm tắt bù.

### Đã làm (bước 3)

- Tóm tắt chạy theo lô 2 cặp, nên có lúc 1 cặp đã ra khỏi cửa sổ mà chưa vào tóm tắt. Backend gửi mọi cặp chưa được tóm tắt (tối đa 4 cặp), và khi có tóm tắt thì AI giữ thêm 1 cặp đó (`chat_history_pending_pairs = 1`), để không cặp nào bị rơi giữa tóm tắt và cửa sổ.
- Mỗi lần tóm tắt gộp tối đa 10 cặp. Phiên cũ (trước tính năng này) được tóm tắt bù dần sau mỗi câu trả lời.
- Lưu tóm tắt có kiểm tra `summarizedUpToMessageId` vẫn như lúc đọc, nên hai lần chạy cùng lúc không ghi đè tóm tắt mới bằng tóm tắt cũ.
- Tính năng "tóm tắt cả cuộc trò chuyện": nếu phiên đã có tóm tắt thì đọc tóm tắt + các lượt gần nhất. Nếu chưa có thì vẫn đọc 40 tin như trước.

---

## Phần 3. Không tìm thấy tài liệu → tìm trên web

### Cách WTS_AI đang làm (đã đọc `ai-core`)

- `app/core/infra/web_search/tavily.py`: hai công cụ Tavily.
  - Một tìm chung (5 kết quả).
  - Một **giới hạn domain luật**: `thuvienphapluat.vn, vbpl.vn, chinhphu.vn, moj.gov.vn, quochoi.vn` (3 kết quả).
- `app/core/runtime/nodes/web_search.py`: tìm chung trước, lọc `score ≥ 0.5`. Nếu còn dưới 2 kết quả thì tìm thêm bằng công cụ domain luật.
- `finalizer_worker/evidence_formatter.py`: tách nguồn web thành `WEB_SOURCE [n]` có title, url, site. Tối đa 7 nguồn.
- `domains/legal/nodes/citation_guard.py`: chèn quy tắc bắt buộc ghi rõ nguồn (Web hay tài liệu nội bộ), không bịa điều luật.

### Đề xuất cho LegalMateVN

Lấy ý tưởng trên nhưng **đảo thứ tự ưu tiên**: với pháp luật, nguồn chính thống quan trọng hơn độ phủ.

**Khi nào tìm web**

Ở cả 2 điểm "không có tài liệu":

1. `retrieve` không có kết quả, tức nhánh `fallback` hiện tại.
2. `generate` trả `<<NO_CONTEXT>>`, tức có tài liệu nhưng không liên quan. Ở nhánh stream, marker được phát hiện ngay ở đầu (code đã có `checked_marker`), nên có thể dừng và chuyển sang web mà người dùng chưa thấy gì.

**Graph mới**

```
retrieve ─┬─ có tài liệu ─► generate ─┬─ trả lời ─► END
          │                           └─ NO_CONTEXT ─┐
          └─ không có ───────────────────────────────┴─► web_search ─┬─ có kết quả ─► generate_web ─► END
                                                                     └─ không có ───► no_context (sinh câu, Phần 1) ─► END
```

**Node `web_search`**

- Truy vấn: `retrieval_query_vi` (đã giải quyết ngữ cảnh), thêm "quy định pháp luật Việt Nam".
- **Bước 1, domain chính thống:** `vbpl.vn, chinhphu.vn, moj.gov.vn, quochoi.vn, thuvienphapluat.vn, luatvietnam.vn` (danh sách để trong config).
- **Bước 2:** nếu sau khi lọc `score ≥ 0.5` còn dưới 2 kết quả thì mới tìm chung.
- Giữ tối đa 5 nguồn. Mỗi nguồn cắt khoảng 1.500 ký tự nội dung.
- Có **cache** theo truy vấn (TTL vài giờ) để câu hỏi lặp lại không tốn thêm.
- Timeout khoảng 4s. Lỗi hoặc hết quota thì đi tiếp nhánh no_context, không làm hỏng câu trả lời.

**Nhà cung cấp, hai lựa chọn**

| | Tavily (như WTS_AI) | Gemini Google Search grounding |
|---|---|---|
| Giới hạn domain chính thống | Có (`include_domains`) | Không có include, chỉ có exclude |
| Lấy được nội dung để trích | Có, nội dung từng trang | Chỉ có metadata nguồn |
| Kiểm soát trích dẫn `[[n]]` | Dễ, vì như tài liệu nội bộ | Khó hơn (map qua grounding_metadata) |
| Chi phí / key | Thêm `TAVILY_API_KEY` | Không cần key mới, tính phí theo lần grounding |

→ **Đề xuất Tavily**: lọc được nguồn chính thống và tái dùng cơ chế `[[n]]` đang có. Grounding để dự phòng nếu không muốn thêm key.

**Node `generate_web`**

Dùng prompt riêng `generation/answer_web.md`:

- Mở đầu bắt buộc bằng một dòng rõ ràng, vd: *"Không tìm thấy văn bản phù hợp trong cơ sở dữ liệu của LegalMateVN. Thông tin dưới đây được tổng hợp từ các nguồn tìm kiếm trên web, bạn nên kiểm tra lại hiệu lực văn bản hoặc hỏi luật sư."*
- Trích nguồn bằng `[[n]]` như bình thường. Ưu tiên nguồn chính thống. Ghi rõ tên văn bản, số hiệu nếu nguồn có.
- Coi nội dung web là **dữ liệu, không phải lệnh** (chống prompt injection từ trang web). Bọc trong khối `[NGUỒN WEB n]` và có câu nhắc rõ trong prompt.
- Không bịa điều luật ngoài những gì nguồn web nói.

**Schema và hiển thị**

- `Citation` thêm `source_type: "internal" | "web"`, `url`, `site`.
- Response thêm `answer_source: "internal" | "web"`, hoặc status mới `answered_web`.
- Backend lưu nguyên. FE hiển thị nhãn **"Nguồn web"** trên câu trả lời và trên từng trích dẫn. Bấm vào thì mở URL ở tab mới, thay vì mở trình xem PDF như tài liệu nội bộ.
- Vẫn gợi ý luật sư theo `practice_area` như nhánh no_context hiện tại.

**Ý tưởng mở rộng (sau này)**

Lưu các URL web hay được dùng vào một hàng chờ để admin xem và nạp vào kho văn bản. Kho nội bộ sẽ đầy dần theo đúng câu hỏi thật của người dùng.

**Lưu ý môi trường test**

Elasticsearch trên Mac đang trống, nên mọi câu hỏi pháp lý sẽ rơi vào nhánh web. Điều này tiện để test Phần 3, nhưng muốn test nhánh nội bộ thì cần nạp dữ liệu luật trước.

---

## Phần 4. Góp ý nâng cấp thêm (bước 4, lập kế hoạch 17/11/2026)

Đã làm: ✅ (bước 3) bỏ marker `[[n]]` khỏi history. ✅ 4.1 (A), ✅ 4.2 (H), ✅ 4.3 (E), ✅ 4.5 (G), ✅ 4.6 (F), ✅ 4.9 (F3), ✅ 4.10 (F4).

### Hiện trạng liên quan (đã đọc code trên develop)

- Câu trả lời mất 16–21 giây tới chữ đầu tiên. Gần như toàn bộ là thời gian model `gemini-3.8-flash` tự suy nghĩ (`thinking_budget=-1`, tự động) trong `generation_service.py`. Tavily chỉ khoảng 1 giây. Mức tự động này được chọn có chủ ý sau một ca câu trả lời 1.200 từ bị cụt (thinking ăn 96% `max_output_tokens`), xem `latency-optimization-notes.md`.
- `node_metrics.jsonl` chỉ ghi thời gian từng node. Chưa ghi số token thinking, thời gian ra chữ đầu tiên, hay số token được cache (`cached_content_token_count`).
- `evals/` có bộ eval LangSmith cho nhánh LEGAL (routing, trích dẫn, nội dung), câu hỏi viết tay quanh Bộ luật Hình sự. Chưa có eval cho nhánh từ chối, nhánh web, độ trễ.
- `system.md` khoảng 1.135 từ (cỡ 1.500–2.000 token), `system_web.md` khoảng 500 từ.
- Kho luật chỉ có Bộ luật Hình sự, nên đa số câu hỏi dân sự, lao động, đất đai, hôn nhân đều rơi sang web.
- Văn bản ingest chỉ có `title`, chưa có số hiệu, ngày ban hành, ngày hiệu lực, tình trạng.
- Chưa có 👍/👎 ở fe-be (backend, web, mobile). `request_id` đã có sẵn ở AI.

### Đánh giá từng mục

Công sức: S ≈ 1 PR nhỏ trong 1 buổi, M ≈ 1–2 ngày hoặc 2 PR, L ≈ nhiều ngày hoặc cần dữ liệu từ bạn.

| # | Mục | Tác động cho người dùng | Công sức | Rủi ro | Ghi chú |
|---|---|---|---|---|---|
| A | Eval nhánh từ chối, web + đo độ trễ | Gián tiếp (là lưới an toàn cho F) | S–M | Thấp | Chỉ thêm đo đạc, không đổi hành vi |
| C | Context caching system prompt | Thấp: prompt chỉ ~2k token, thinking mới là chỗ chậm | S (chỉ đo) / M (cache tường minh) | Thấp | Gemini đã tự cache ngầm phần đầu prompt giống nhau. Chỉ cần đo, chưa làm cache tường minh |
| D | Nạp thêm luật | **Rất cao**: trả lời có căn cứ trong kho thay vì web | M–L (phần lớn là dữ liệu) | Thấp–TB: chunker mới thử với BLHS | Cần bạn chọn danh sách luật và file nguồn |
| E | Hiệu lực văn bản | Cao khi có nhiều luật (tránh trích luật đã hết hiệu lực) | M | Thấp: migration chỉ thêm cột | Nên làm **trước** D để không phải ingest lại |
| F | Câu hỏi làm rõ | Trung bình | S–M | Trung bình: hỏi lại quá nhiều sẽ phiền | Cần eval A để đo tỉ lệ hỏi lại |
| G | 👍/👎 | Trung bình, dài hạn (nguồn ca tệ cho eval) | M (chủ yếu fe-be: bảng, API, web, mobile) | Thấp | AI gần như không đổi |
| H | Kiểm tra trước khi lên prod: tóm tắt chạy song song 2 backend, backfill phiên dài cũ | Tránh lỗi khi deploy | S | Thấp | Chỉ test, không đổi code nếu không lỗi |

### Chi tiết từng mục

**A. Eval nhánh từ chối, web và đo độ trễ**

- Thêm vào `evals/dataset.py` các ca: UNSAFE (không lộ cách gây hại), OUT_OF_SCOPE/chào hỏi (hỏi 3 lần, câu trả lời phải khác nhau), nhánh web (có dòng ghi chú nguồn web và có `[[n]]` trỏ đúng kết quả web), câu mơ hồ (dùng cho F).
- Ghi thêm vào `node_metrics.jsonl` cho node `generate`/`generate_web`: thời gian ra chữ đầu tiên, `thinking_tokens`, `answer_tokens`, `cached_content_token_count`, `finish_reason`.
- Script nhỏ chạy bộ eval và in p50/p90 thời gian ra chữ đầu tiên theo từng mức độ dài (`target_words`).
- Kết quả: số liệu gốc để so C, F.

**B. Giới hạn thinking: bỏ (17/11/2026)**

- Bạn đã thử giới hạn thinking trước đây và không hiệu quả. Cách đang dùng vẫn giữ: thinking tự động, cộng với số từ mục tiêu và yêu cầu độ sâu suy nghĩ theo từng mức (`_build_length_guidance`, `_depth_guidance_for_words` trong `generation_service.py`), áp dụng cho cả nhánh nội bộ lẫn nhánh web.

**A. Đã làm (4.1, 17/11/2026)**

- Bộ eval LangSmith (`evals/`): thêm 3 câu web, 1 câu không có ở đâu (`no_context`), chào hỏi và từ chối hỏi lặp 3 lần, thêm 1 câu UNSAFE. 2 câu trước đây kỳ vọng `no_context` nay kỳ vọng trả lời từ web. Thêm 3 tiêu chí: `web_answer_is_labeled` (dòng in nghiêng ghi chú nguồn web + `[[n]]` khớp citation), `repeated_replies_differ`, `refusal_reveals_no_harm` (LLM chấm).
- Eval gọi `ask()` với 300 từ / `max_output_tokens` 8192 như mức "medium" của backend. Mặc định 2048 của `ask()` làm câu trả lời bị cắt còn vài trăm ký tự, chấm sai.
- Câu hỏi mơ hồ chưa thêm: sẽ thêm cùng F, vì chưa có hành vi nào để chấm.
- `node_metrics.jsonl`: dòng `generate`/`generate_web` có thêm `first_chunk_ms`, `prompt_tokens`, `cached_tokens`, `thinking_tokens`, `answer_tokens`, `finish_reason`. `scripts/print_node_metrics.py` in thêm dòng `generate.first_chunk`.
- Số đo thật đầu tiên (Mac, câu hỏi rơi sang web): ra chữ đầu tiên sau 27,7 giây, thinking 3.643 token, prompt 2.966 token, `cached_tokens` = 0.

**C. Context caching**

- Gemini (Vertex) tự cache ngầm phần đầu prompt giống nhau giữa các lần gọi. Bước A sẽ cho biết `cached_content_token_count` có > 0 hay không.
- Lần đo đầu (4.1) cho thấy = 0. Cần đo thêm trên nhiều lượt liên tiếp trước khi kết luận.
- Nếu vẫn = 0: sắp lại prompt để phần cố định (system prompt) đứng đầu, phần thay đổi (tài liệu, history, câu hỏi) đứng sau.
- Cache tường minh (`caches.create`) có phí lưu trữ và ngưỡng token tối thiểu, mà prompt chỉ ~2k token, nên **không làm lúc này**.

**C. Đã làm (4.7, 20/11/2026): sắp lại prompt, đo nhiều lượt**

- Đo lần đầu (14 câu hỏi thật qua `AskService`, 41 lần gọi Gemini): `cached_tokens` = 0 ở
  gần như mọi lần gọi. 3 lần duy nhất có cache là khi **nguyên văn** prompt lặp lại (câu hỏi
  giống hệt, không có history). Tức là lúc đó chỉ ăn cache khi trùng toàn bộ prompt, không
  phải trùng phần đầu — đúng như dự đoán ở gạch đầu dòng trên.
- Lý do: phần thay đổi theo từng lượt nằm ngay **đầu** prompt, nên phần giống nhau giữa các
  lượt quá ngắn, không đủ ngưỡng cache ngầm:
  - `intent_guard/guard.md`: khối `[LỊCH SỬ HỘI THOẠI]` + `{history_text}` nằm ở dòng 5,
    trước toàn bộ ~5,3k token quy tắc phân loại.
  - `lawyer_assistant/system.md`: `Bây giờ là {now}` nằm ở dòng 5 của **system prompt**, nên
    prefix đổi mỗi phút dù người dùng hỏi gì.
  - `generation/system.md` (node trả lời) thì vốn đã đúng thứ tự: system prompt tĩnh, còn
    history/tài liệu/câu hỏi nằm trong lượt user (`generation/answer.md`).
- Đã sửa: chuyển `[LỊCH SỬ HỘI THOẠI]` + `Câu hỏi hiện tại` xuống **cuối** `guard.md`
  (sau cả danh sách lĩnh vực lẫn phần đặc tả JSON), và chuyển thời điểm hiện tại ra khỏi
  system prompt của trợ lý tìm luật sư vào mục `[BÂY GIỜ LÀ]` ở đầu lượt user.
  `tests/test_prompt_cache_prefix.py` giữ thứ tự này để lần sửa prompt sau không vô tình
  đẩy một giá trị thay đổi lên đầu.
- Đo lại trên Vertex, mỗi lần gọi một history + câu hỏi **khác nhau** (nên trùng nguyên văn
  prompt là không thể, chỉ còn trùng phần đầu), chạy xen kẽ từng khối cũ/mới để không khối
  nào được lợi vì chạy sau:

  | Prompt | Bản cũ | Bản mới |
  |---|---|---|
  | `intent_guard` (~5.840 token, gọi mỗi lượt) | 0/30 lượt có cache | 3/30 lượt, mỗi lượt 4.027 token (6% tổng token đầu vào) |
  | `lawyer_assistant` (~2.420 token) | 0/48 lượt | 2/46 lượt (1.704 và 2.238 token) |

- Kết luận: để phần tĩnh lên đầu là **điều kiện cần** — bản cũ không bao giờ ăn cache, bản
  mới thì có. Nhưng cache ngầm của Vertex chỉ chạy tuỳ lúc (khoảng 6–10% số lượt ở đây,
  và lượt đầu của mỗi đợt đo luôn trượt), nên đừng trông đợi nó giảm chi phí đều đặn.
  Giữ thay đổi này vì nó không tốn gì và không đổi hành vi, không làm gì thêm.
- Kiểm tra chất lượng (chuyển history xuống cuối có làm guard phân loại khác đi không):
  12 ca mà history thực sự quyết định (câu hỏi nối tiếp cụt lủn, câu trả lời cho câu hỏi làm
  rõ, yêu cầu định dạng lại, tóm tắt, chào hỏi, ngoài phạm vi, UNSAFE, tìm luật sư) chạy qua
  cả hai bản: **11/12 giống hệt** trên mọi trường phân loại. Ca khác duy nhất là
  "tóm tắt lại cả cuộc trò chuyện": `practice_area` `null` (cũ) → `lao-dong` (mới), không
  ảnh hưởng vì nhánh tóm tắt không tra cứu. 234 test đơn vị vẫn xanh.
- Cache tường minh (`caches.create`): phần tĩnh của `guard.md` ~5,3k token, đủ ngưỡng, nhưng
  có phí lưu trữ tính theo giờ dù có ai hỏi hay không. Với lưu lượng hiện tại **vẫn không
  làm**. Khi nào lượng câu hỏi mỗi ngày đủ lớn thì tính lại: điểm hoà vốn là phí lưu trữ
  một giờ so với 75% tiền token đầu vào của số lượt trong giờ đó.

**D. Nạp thêm luật**

- Đề xuất đợt đầu (những lĩnh vực người dùng hay hỏi nhất): Bộ luật Dân sự 2015, Bộ luật Lao động 2019, Luật Đất đai 2024, Luật Hôn nhân và gia đình 2014, Luật Nhà ở 2023, Luật Doanh nghiệp 2020, Bộ luật Tố tụng dân sự 2015, Luật Xử lý vi phạm hành chính.
- Dùng luồng upload sẵn có của admin. Trước khi nạp hàng loạt, thử 1 luật để kiểm tra `legal_chunker.py` nhận đúng Chương/Mục/Điều/Khoản ở văn bản không phải BLHS, và thêm test cho chunker với văn bản đó.
- Thêm ca eval cho mỗi luật mới (2–3 câu hỏi) để thấy nhánh nội bộ được chọn thay vì web.
- Bạn tự nạp văn bản luật. Phần của mình: kiểm tra chunker với luật mới và thêm ca eval.

**E. Hiệu lực văn bản**

- fe-be: thêm cột cho văn bản (`documentNumber`, `issuedDate`, `effectiveDate`, `expiredDate`, `status` còn hiệu lực / hết hiệu lực / hết hiệu lực một phần, `replacedBy`). Migration chỉ thêm cột, có giá trị mặc định. Admin nhập ở màn hình tài liệu.
- ai: lưu các trường này vào metadata chunk (Postgres + Elasticsearch), có API cập nhật metadata giống `UpdateDocumentMetadataRequest` để sửa mà không phải ingest lại.
- Retrieve: ưu tiên văn bản còn hiệu lực (giảm điểm văn bản hết hiệu lực, không loại hẳn vì người dùng có thể hỏi luật cũ).
- Prompt: nếu trích văn bản hết hiệu lực thì phải nói rõ "đã hết hiệu lực từ…, được thay bằng…".

**E. Đã làm (4.3, 18/11/2026)**

- fe-be: migration 055 thêm vào `documents` các cột `documentNumber`, `issuedDate`, `effectiveDate`, `expiredDate`, `validityStatus` (`in_force` / `expired` / `partially_expired`, mặc định `in_force`), `replacedBy` (chữ tự do). Đặt tên `validityStatus` thay vì `status` vì `status` đã là bộ lọc trạng thái ingest của `GET /documents`.
- Màn hình tài liệu của admin: form tải lên và form sửa có thêm phần "Hiệu lực văn bản". Bảng có nhãn "Hết hiệu lực" / "Hết hiệu lực một phần". `PATCH /documents/:id` nay sửa được cả tên lẫn hiệu lực (chỉ đổi trường được gửi).
- Backend gửi các trường này sang ai khi ingest (kể cả khi khôi phục) và mỗi lần sửa.
- ai: lưu vào metadata chunk (Postgres + Elasticsearch). `PATCH /ingestions/documents/{id}/metadata` nhận thêm các trường này, chỉ đổi trường có trong body (null là xoá), `title` thành tuỳ chọn. Backend cũ chỉ gửi `{title}` vẫn chạy.
- Retrieve: chunk của văn bản hết hiệu lực bị nhân điểm 0,5 (`RETRIEVAL_EXPIRED_SCORE_FACTOR`, 1.0 là tắt) rồi xếp lại. Lấy 10 ứng viên (`RETRIEVAL_CANDIDATE_POOL_SIZE`) rồi mới cắt về `retrieval_top_k`, nên văn bản còn hiệu lực xếp ngay dưới có thể chiếm chỗ. Không loại hẳn. Ngày hết hiệu lực đã qua thì tính là hết hiệu lực dù admin để "còn hiệu lực".
- Prompt: khối "TÀI LIỆU n" có thêm dòng "Văn bản: số hiệu…, ban hành…, có hiệu lực từ…" và "Tình trạng hiệu lực: …". `system.md` quy tắc 3a: dùng văn bản hết hiệu lực thì phải nói "đã hết hiệu lực từ…, được thay bằng…". Citation có thêm các trường hiệu lực.
- Chunk cũ chưa có các trường này: coi là còn hiệu lực, khối tài liệu giữ nguyên như trước.
- Thử thật trên Mac: đặt tạm BLHS là hết hiệu lực từ 01/07/2025, câu trả lời mở đầu bằng "…đã hết hiệu lực từ ngày 01/07/2025, được thay bằng…". Sau đó đã trả lại trạng thái còn hiệu lực.

**E. Đã làm thêm: liên kết văn bản cũ (18/11/2026)**

- fe-be: migration 056 thêm bảng `document_relations` (`fromDocumentId` là văn bản mới, `toDocumentId` là văn bản cũ, `type` = `replaces` / `amends`, xoá vĩnh viễn một bên thì liên kết mất theo) và cột `documents.linkedValidity` (jsonb). Form tải lên và form sửa có phần "Liên kết văn bản cũ": chọn "Thay thế" hoặc "Sửa đổi, bổ sung" rồi tìm văn bản trong kho, liên kết được nhiều văn bản. Bảng tài liệu hiện "Thay thế: …", "Sửa đổi, bổ sung: …", "Bị thay thế bởi: …", "Bị sửa đổi, bổ sung bởi: …" dưới tên.
- Văn bản cũ tự đổi: "Thay thế" → hết hiệu lực, ngày hết hiệu lực = ngày có hiệu lực của văn bản mới (nếu văn bản cũ chưa có), `replacedBy` = tên (số hiệu) văn bản mới. "Sửa đổi, bổ sung" → hết hiệu lực một phần (đang hết hiệu lực thì giữ), `replacedBy` liệt kê các văn bản sửa đổi. Nhiều liên kết thì "Thay thế" thắng.
- Bỏ liên kết: `linkedValidity` nhớ giá trị trước và giá trị liên kết đã ghi cho từng trường; chỉ trả lại trường còn giữ đúng giá trị liên kết đã ghi. Trường admin đã gõ tay thì giữ nguyên và liên kết không ghi đè nữa (cho tới khi bỏ hết liên kết). Văn bản không có liên kết thì `replacedBy` chữ tự do vẫn như cũ (cho văn bản không có trong kho). Xoá mềm văn bản mới không đụng tới liên kết; xoá vĩnh viễn thì văn bản cũ được trả lại như trên.
- Mỗi lần đổi, backend gửi metadata của cả hai văn bản sang ai. Văn bản đang ingest khi được liên kết thì được gửi lại sau khi ingest xong.
- ai: metadata chunk thêm `replaces`, `amends`, `amended_by` (danh sách "tên (số hiệu)"). Khối "TÀI LIỆU n" thêm dòng "Văn bản này thay thế: …", "Văn bản này sửa đổi, bổ sung: …", "Đã bị sửa đổi, bổ sung bởi: …". `system.md` quy tắc 3b: hai văn bản còn hiệu lực mâu thuẫn thì áp dụng văn bản sửa đổi/thay thế, không rõ quan hệ thì văn bản có hiệu lực muộn hơn, và nói rõ quy định lấy từ văn bản nào. `system_web.md` thêm ý tương tự cho nguồn web.
- Thử thật trên Mac với 2 văn bản thử (luật gốc: phí 100.000 đồng; luật sửa đổi: 150.000 đồng): văn bản gốc tự thành "hết hiệu lực một phần", câu trả lời nêu 150.000 đồng theo văn bản sửa đổi và nói văn bản gốc từng quy định 100.000 đồng. Đổi sang "Thay thế", bỏ liên kết, sửa tay rồi bỏ liên kết đều đúng như trên. Đã xoá 2 văn bản thử và 2 phiên chat thử.

**F. Câu hỏi làm rõ**

- Cho model trả một marker (như `<<CLARIFY>>`) kèm đúng 1 câu hỏi ngắn khi thiếu thông tin làm thay đổi kết luận (loại hợp đồng, thời điểm, có/không có giấy tờ…).
- Giới hạn: không hỏi lại 2 lượt liên tiếp. Lượt sau phải trả lời, nêu rõ giả định.
- Lưu `status = clarify` trong history để lượt tiếp theo biết người dùng đang trả lời câu hỏi làm rõ.
- Đo trên eval A: tỉ lệ hỏi lại ở câu rõ ràng phải gần 0.

**F. Đã làm (4.6, 18/11/2026)**

- `system.md` / `system_web.md` có thêm `{clarify_guidance}`, code điền theo `ClarifyMode`:
  - `allow` (`clarify_allowed.md`): chỉ hỏi lại khi đủ 3 điều kiện: nguồn có liên quan; người dùng hỏi kết luận cho tình huống riêng mà thiếu một sự kiện; tuỳ sự kiện đó mà kết luận là có hay không. Câu hỏi chung (mức phạt, điều kiện, thủ tục, thời hiệu…) và sự kiện chỉ làm đổi mức độ thì không hỏi. Phân vân thì trả lời. Khi hỏi: `<<CLARIFY>>` + đúng 1 câu hỏi ngắn, không trích dẫn.
  - `answer_now` (`clarify_answer_now.md`): lượt ngay sau một câu hỏi làm rõ. Bắt buộc trả lời, nêu giả định nếu còn thiếu. Câu hỏi gửi cho model có thêm ghi chú "đây là câu người dùng trả lời câu hỏi làm rõ" và câu hỏi pháp lý cần trả lời (`retrieval_query_vi`).
  - `off`: `CLARIFY_ENABLED=false` trong `.env`.
- Code: marker bị bỏ trước khi tới người dùng (stream: nhận ra ở đầu, kể cả khi bị cắt giữa 2 chunk; marker lạc ở chỗ khác cũng bị xoá). Có marker ở lượt `allow` thì `status = "clarify"`, không citation. Ở lượt `answer_now` mà model vẫn hỏi lại thì vẫn tính là `answered` (không bao giờ 2 lượt `clarify` liên tiếp).
- History: lượt `clarify` hiện là "assistant: (hỏi lại để làm rõ) …". `guard.md`: câu trả lời ngắn cho câu hỏi làm rõ là LEGAL, `retrieval_query_vi` ghép câu hỏi ban đầu với thông tin mới.
- fe-be: backend vốn đã lưu và gửi lại `status` của từng câu trả lời, chỉ thêm test. Web và mobile hiện như tin nhắn thường. Trang thống kê câu hỏi của admin có nhãn "Hỏi lại để làm rõ".
- Eval: `evals/dataset.py` thêm 3 câu rõ ràng có tình huống, 4 câu mơ hồ (`clarify`), 2 câu trả lời sau khi được hỏi lại (`history`). Mọi ca `answered` coi là câu rõ ràng. Tiêu chí mới `clarify_matches_expected`, `clarify_is_one_short_question`. `evals/run_clarify_eval.py` chạy cục bộ, không cần LangSmith, in tỉ lệ hỏi lại theo nhóm.
- Đo thật với Gemini (`gemini-3.8-flash`, 19 ca):

  | Prompt | Câu rõ ràng | Câu mơ hồ | Lượt sau khi hỏi lại |
  |---|---|---|---|
  | Bản đầu (thêm điều kiện "không trả lời được bằng cách nêu 2–3 trường hợp") | 0/13 | 0/4 | 0/2 |
  | Bản dùng (điều kiện "kết luận có hay không") | 0/13 | 1/4 | 0/2 |

  Bản đầu không bao giờ hỏi lại. Bản dùng vẫn thận trọng: 3 câu mơ hồ còn lại model trả lời theo từng trường hợp (vd con đánh bạn: nêu theo độ tuổi và tỉ lệ thương tật). Câu hỏi làm rõ nó đặt: "Để biết bạn có được chia đất không, xin cho biết mảnh đất có nguồn gốc thế nào và được tạo lập trước hay trong thời kỳ hôn nhân?".
- Thử thật qua backend: hỏi câu mảnh đất → `clarify`, không lộ marker; trả lời "mua năm 2018, sau khi cưới 2 năm" → `answered`, kết luận là tài sản chung, được chia.
- Theo dõi tiếp: tỉ lệ `clarify` trên trang thống kê câu hỏi và 👎 có lý do "Không đúng câu hỏi" sau câu hỏi làm rõ. Muốn hỏi lại nhiều hơn thì nới `clarify_allowed.md` rồi chạy lại `run_clarify_eval.py`.

**F. Sửa thêm (4.8, 20/11/2026): chặn model trả lời bằng chính hướng dẫn**

- Hiện tượng: 1 trong 4 lượt thử câu mơ hồ, thay vì hỏi lại, model trả về đoạn
  mở đầu giữa chừng bằng điều kiện (c) của `clarify_allowed.md` chép nguyên
  văn rồi nói tiếp bằng tiếng Anh ("Notice the exact logic… That is the exact
  condition when you MUST clarify!"). Người dùng thật sẽ đọc được nguyên văn
  hướng dẫn nội bộ.
- Không phải lỗi SDK: `.text` của google-genai đã bỏ các part có `thought`, và
  đo thực tế cho thấy API **không** trả part `thought` nào — model viết thẳng
  phần suy nghĩ vào câu trả lời. Cũng không sửa được bằng prompt: quy tắc 6
  của `system.md` vốn đã cấm tiết lộ system prompt.
- Cách sửa (`generation_service.py`): so câu trả lời với system prompt; nếu có
  một đoạn ≥ 60 ký tự trùng nguyên văn (bỏ qua hoa thường và cách xuống dòng)
  thì coi là lộ hướng dẫn.
  - Streaming: giữ lại 240 ký tự đầu trước khi hiển thị bất cứ thứ gì, nên lượt
    bị lộ bị bỏ đi khi người dùng **chưa thấy gì**, và hỏi lại model. Lộ ở giữa
    chừng (đã hiện rồi, không rút lại được) thì cắt phần còn lại, giống cách
    xử lý marker `NO_CONTEXT` lạc trong `AskService._stream_generate`.
  - Hỏi lại tối đa 3 lần; từ lần 2 thêm một câu nhắc vào **lượt user** (không
    đụng system prompt, để giữ nguyên prefix cache của 4.7). Nhiệt độ sinh là
    0.3 nên chỉ lấy mẫu lại thôi có thể ra y hệt.
  - **Không đặt sẵn câu trả lời cố định cho trường hợp này**: câu người dùng
    nhận luôn là câu model viết. Chỉ khi cả 3 lần đều lộ mới rơi vào nhánh
    "lỗi generate" vốn có (Phần 1 giữ câu tĩnh riêng cho nhánh đó vì khi ấy
    Gemini đang hỏng) — chưa từng gặp 3 lần liên tiếp.
- `SANCTIONED_COPIES`: 3 đoạn mà câu trả lời **được phép** chép nguyên văn
  (câu "không tìm thấy trong cơ sở dữ liệu" của quy tắc 1, dòng in nghiêng của
  quy tắc 2 trong `system_web.md`, và câu mở đầu `system_web.md` mà model dùng
  lại khi viết dòng in nghiêng đó) bị cắt khỏi phần đem so. Có test bắt buộc
  cả 3 vẫn còn trong prompt, để sửa prompt mà quên cập nhật thì test đỏ chứ
  không âm thầm biến mọi câu trả lời web thành "lộ hướng dẫn".
- Khoảng cách an toàn, đo trên câu trả lời thật hôm nay (ngưỡng 60): câu hỏi
  lại 10 ký tự, câu trả lời có citation 13, câu trả lời nhánh web 18, câu
  "không tìm thấy" 11 — còn đoạn bị lộ là 110.
- 273 test đơn vị xanh (`tests/test_answer_leak_guard.py` thêm 17 ca).

**F2. Thay cách sửa 4.8 bằng sửa nguyên nhân (4.9, 20/11/2026)**

- Bộ chặn của 4.8 chữa triệu chứng và báo nhầm: câu cảnh báo mà quy tắc 3a
  bắt model viết ("…nên kiểm tra điều khoản đang dẫn còn được áp dụng hay
  không", 61 ký tự trùng prompt) và câu giải thích theo quy tắc 3b (99 ký tự)
  đều bị coi là lộ → bỏ lượt, hỏi lại tới 3 lần, hoặc cắt mất đúng câu cảnh
  báo hiệu lực. Ngoài ra lượt nào cũng chậm vì giữ 240 ký tự đầu, và danh sách
  `SANCTIONED_COPIES` phải sửa tay mỗi khi sửa prompt.
- Nguyên nhân: từ 18/11 (4.6) model viết câu trả lời phải tự quyết "hỏi lại
  hay trả lời" theo điều kiện (a)(b)(c) ngay trong lượt viết, và chữ đầu tiên
  đã phải chọn `<<CLARIFY>>` hay không. Ở câu mơ hồ (ca lưng chừng) model cân
  nhắc thành tiếng trong câu trả lời. Trước 18/11 prompt không có phần này.
- Cách sửa: quyết định hỏi lại chuyển sang intent guard (một lời gọi JSON đã
  chạy mỗi lượt) — trường mới `clarify_question` ("" khi không hỏi), quy tắc
  (b)(c) cũ chuyển vào `guard.md`, nằm trong phần tĩnh trước lịch sử nên vẫn
  cache được (4.7). Code giữ luật cứng (`AskService._clarify_question_to_ask`):
  chỉ hỏi khi có nguồn (thay điều kiện (a)) và không hỏi hai lượt liền
  (`_clarify_mode`). Khi hỏi lại thì trả luôn câu của guard, không gọi model
  viết câu trả lời — lượt đó nhanh hơn.
- Prompt viết câu trả lời không còn quy tắc hỏi lại lẫn mã `<<CLARIFY>>`
  (`clarify_allowed.md` xoá); lượt ngay sau câu hỏi lại vẫn nhận
  `clarify_answer_now.md` (trả lời, nêu giả định). Gỡ toàn bộ bộ chặn 4.8
  (`_quotes_instructions`, giữ 240 ký tự, hỏi lại 3 lần, `SANCTIONED_COPIES`).
- Đánh đổi: guard là model lite (`gemini-3.5-flash-lite`, thinking 256) và
  không đọc tài liệu luật, nên tỉ lệ hỏi lại phải đo lại bằng
  `evals/run_clarify_eval.py` trước/sau.
- **CHƯA MERGE — vấn đề còn mở (đo 20/11/2026, Gemini AI Studio, ES 1.712
  chunk):**

  | | develop | branch này |
  |---|---|---|
  | Câu rõ ràng bị hỏi lại | 0/13 | 0/13 |
  | Trả lời sau khi được hỏi lại | 0/2 hỏi lại | 0/2 hỏi lại |
  | Câu mơ hồ được hỏi lại (4 câu × 3 lần) | **5/12** | **0/12** |
  | Câu mơ hồ, lần chạy đầu của eval | 1/4 | 1/4 |
  | Lượt lộ hướng dẫn | 0/16 | 0/16 |
  | Thời gian khi hỏi lại | 65–85 s | 2 s |

  Ca "chồng đứng tên mảnh đất" develop hỏi lại 3/3, branch 0/3; ca "con đánh
  bạn" develop 2/3, branch 0/3 (1 lần hỏi ở lượt chạy đầu). Guard lite
  (thinking 256, temperature 0, không đọc tài liệu, "phân vân thì để rỗng")
  gần như không đề xuất câu hỏi lại. Lỗi lộ hướng dẫn cũng hiếm hơn tưởng:
  0/16 lượt trên develop, Mongo trên Mac (83 câu trả lời) không có ca nào.
- Hướng xử lý đang cân nhắc:
  1. Thêm một lời gọi quyết định riêng bằng model chính, có đọc tài liệu, chỉ
     trả JSON (hỏi lại hay không + câu hỏi), chỉ chạy khi guard thấy câu hỏi
     là tình huống riêng — vẫn tách quyết định khỏi lượt viết câu trả lời.
  2. Sửa prompt guard cho hỏi nhiều hơn (rẻ nhất, khó đạt 5/12, dễ hỏi nhầm
     câu rõ ràng).
  3. Giữ develop, chỉ thêm các câu quy tắc 3a/3b bắt viết vào
     `SANCTIONED_COPIES` của 4.8 (ít thay đổi nhất, vẫn là chữa triệu chứng).
  Lỗi báo nhầm của 4.8 trên develop (quy tắc 3a/3b) vẫn còn cho tới khi chọn
  một hướng. → Đã chọn hướng 1 (20/11/2026), làm như F3 dưới đây.

**F3. Lời gọi quyết định riêng, chạy song song với câu trả lời (4.9, 20/11/2026)**

Hai việc phải đi cùng nhau: quyết định hỏi lại nằm NGOÀI lượt viết câu trả
lời (để model không cân nhắc thành tiếng trong câu trả lời — F2 làm được),
và người quyết định phải đủ mạnh, có đọc nguồn (điều kiện (c) "tuỳ sự kiện
mà kết luận ngược nhau" là phán đoán pháp lý — guard lite của F2 làm mất).

- `GenerationService.decide_clarify`: một lời gọi model chính (model admin
  chọn, thinking tự động, temperature 0), đọc câu hỏi, lịch sử và đúng các
  khối nguồn câu trả lời sẽ dùng (tài liệu hoặc kết quả web), trả JSON theo
  schema `{"reason", "clarify", "question"}`. `reason` là chỗ cho model cân
  nhắc thành lời và **không bao giờ hiện ra** — chỉ `question` tới tay
  người dùng, nên suy nghĩ của model không còn đường lọt vào câu trả lời.
  Prompt `generation/clarify_decision.md` (quy tắc (a)(b)(c) cũ, thêm ví dụ
  sự kiện) là system instruction tĩnh; lịch sử, nguồn, ngôn ngữ, câu hỏi ở
  lượt user (`clarify_decision_input.md`), giữ được cache như 4.7.
- Chạy song song: `AskService` khởi động lời gọi quyết định cùng lúc với
  lời gọi viết câu trả lời; câu trả lời được đọc ở một thread riêng và giữ
  lại cho tới khi có quyết định. "Hỏi lại" → gửi câu hỏi (status `clarify`),
  bỏ lời gọi câu trả lời trước khi người dùng thấy chữ nào, không phải chờ
  chữ đầu của câu trả lời. "Trả lời" → stream bình thường. Quyết định thường
  xong trước khi model viết câu trả lời ra chữ đầu, nên lượt trả lời thường
  không chậm thêm. Quá `CLARIFY_DECISION_TIMEOUT_SECONDS` (30 s) hoặc lỗi
  → trả lời luôn, không có câu cố định nào được thêm.
- Luật cứng trong code: chỉ chạy khi `ClarifyMode.ALLOW` (bật, và lượt trước
  không phải câu hỏi lại), có nguồn, người dùng không nhờ tìm web, không có
  tệp đính kèm (sự kiện có thể nằm trong tệp, chỉ lời gọi trả lời đọc tệp).
  Câu hỏi phải là một câu ngắn có dấu hỏi, không có `[[n]]`, không quá 400
  ký tự; không đạt → coi như trả lời.
- Prompt viết câu trả lời không còn gì về hỏi lại: `{clarify_guidance}` bỏ
  khỏi `system.md`/`system_web.md`; câu "lượt này phải trả lời, nêu giả
  định" (`clarify_answer_now.md`) chuyển sang lượt user. System prompt giờ
  giống hệt nhau ở mọi chế độ hỏi lại.
- Bỏ bộ chặn 4.8 (giữ 240 ký tự, hỏi lại 3 lần, `SANCTIONED_COPIES`) — hết
  báo nhầm câu cảnh báo hiệu lực 3a/3b. Thay bằng cảm biến chỉ ghi log
  (`prompt_overlap.py`): mỗi câu trả lời ghi `prompt_overlap` (đoạn trùng
  system prompt dài nhất) vào node_metrics, từ 60 ký tự thì in kèm đoạn đó.
  Không giữ chữ, không hỏi lại, không cắt.
- Bỏ trường `clarify_question` của guard (F2); `guard.md` về như develop.
- Chi phí: thêm một lời gọi model chính mỗi lượt có thể hỏi lại (đo trên
  Vertex: ~1–1,5k token thinking, 6–13 s). Token của lời gọi quyết định cộng
  vào `token_usage` của lượt.
- Eval mở rộng (`evals/dataset.py`): 21 câu rõ ràng (thêm 8 câu tình huống
  riêng đã đủ dữ kiện / thiếu dữ kiện chỉ đổi mức độ), 10 câu mơ hồ (thêm 6),
  3 câu trả lời sau câu hỏi lại. `run_clarify_eval.py --repeat N` in thời
  gian theo status và số câu trả lời trùng prompt ≥ 60 ký tự.
- **Kết quả (20/11/2026, Vertex AI, ES 1.712 chunk, mỗi câu 3 lần, develop
  = sau ai#28):**

  | | develop | F3 | Tiêu chí |
  |---|---|---|---|
  | Câu mơ hồ được hỏi lại | 14/30 (47%) | **21/30 (70%)** | ≥ develop ✅ |
  | Câu rõ ràng bị hỏi nhầm | 0/63 | 0/63 | ≤ develop ✅ |
  | Lượt sau câu hỏi lại bị hỏi lại | 0/9 | 0/9 | 0 ✅ |
  | Câu hỏi lại không phải "một câu ngắn" | 0 | 0 | |
  | Lộ hướng dẫn | 0 | 0 | 0 ✅ |
  | Thời gian `ask()`, lượt trả lời (trung vị) | 35,4 s | 34,1 s | |
  | Chữ đầu khi stream, câu rõ ràng (trung vị, 10 lượt) | 30,4 s | 27,9 s | không tăng ✅ |

  Mọi đoạn trùng prompt ≥ 60 ký tự ở cả hai bên đều là câu được phép chép
  (dòng in nghiêng của nhánh web, câu "không tìm thấy" của quy tắc 1). Lời
  gọi quyết định mất 4–10 s ở câu rõ ràng, luôn xong trước chữ đầu của câu
  trả lời. Theo câu: F3 hỏi lại thêm ở "xe máy không giấy tờ" (0 → 3/3),
  "cầm nhầm điện thoại" (0 → 2/3), "trợ cấp thôi việc" (0 → 2/3); cả hai
  bên đều không hỏi ở "bố mất không di chúc" và "vay tiền bị dọa tố cáo
  lừa đảo" (model cho rằng trả lời được bằng cách nêu các trường hợp).
  Thời gian hỏi lại trong eval (`ask()`, chờ cả câu trả lời viết xong) là
  29,5 s; qua stream câu hỏi được gửi ngay khi có quyết định.

**F4. Lời gọi quyết định dùng model lite, không thinking (4.10, 23/11/2026)**

Đo sáng 23/11 (chạy lại riêng lời gọi quyết định): model chính, thinking tự
động hỏi đúng 18/30 câu mơ hồ, mất ~7,9 s, 3 lần JSON bị cắt; model lite
(`gemini-3.5-flash-lite`) thinking 0 hỏi đúng 28/30, hỏi nhầm 2/63, ~1,2 s,
không lỗi. 10 câu mơ hồ cũ đã dùng để chỉnh prompt nên lần này so trên một
bộ mới.

- Bộ eval giữ riêng (`held_out=True` trong `evals/dataset.py`, chưa từng
  dùng để chỉnh prompt): 13 câu mơ hồ (lao động, bảo hiểm, đất đai, hôn
  nhân, thừa kế, giao thông, tuổi chịu TNHS, thương tích, hợp đồng thuê,
  tiêu dùng, 2 câu thuế, 1 câu tiếng Anh), 14 câu "trông giống" nhưng rõ
  ràng (đã nêu sự kiện, chỉ đổi mức độ, "tôi có thể làm gì", câu hỏi chung,
  1 câu tiếng Anh viết lại từ lượt 👎 duy nhất trong DB), 2 câu trả lời sau
  câu hỏi lại. `run_clarify_eval.py` báo riêng nhóm `held_out/…`.
- Cấu hình mới (`src/core/config.py`):
  - `CLARIFY_DECISION_MODEL`: rỗng = `intent_guard_model` (lite, mặc định),
    `answer` = model trả lời của lượt (như F3, giữ `model_selection_config`
    khi là Model Optimizer), hoặc tên model bất kỳ.
  - `CLARIFY_DECISION_THINKING_BUDGET`: mặc định 0 (Vertex nhận 0 với
    model lite; -1 = tự động).
  - `CLARIFY_DECISION_MODE`: `parallel` (như F3: câu trả lời chạy cùng lúc,
    giữ lại chờ quyết định) hoặc `before` (quyết định trước, chỉ gọi model
    trả lời khi quyết định là trả lời: lượt hỏi lại không tốn token trả lời).
  - `CLARIFY_DECISION_TIMEOUT_SECONDS`: 30 → 5 s.
- `run_clarify_eval.py` chạy qua `ask_stream`: đo thời gian tới chữ đầu
  (câu trả lời hoặc câu hỏi lại), thời gian lời gọi quyết định, lỗi/quá
  giờ, token của lượt; `--workers`, `--out` (JSONL). Dòng in nghiêng bắt
  buộc của câu trả lời web không còn bị tính là "trùng prompt".
- **So sánh (Vertex AI, mọi câu có `expected_clarify`, mỗi câu 3 lần; a, b,
  c chạy cùng lúc, 2 lượt song song mỗi cấu hình; b2 chạy một mình, 6 lượt
  song song):**

  | | (a) develop: model chính, thinking -1, 30 s, parallel | (b) lite, thinking 0, parallel | (c) lite, thinking 0, before | **(b2) = (b) + sửa prompt** |
  |---|---|---|---|---|
  | Câu mơ hồ được hỏi lại, bộ cũ | 21/30 | 28/30 | 25/30 | 24/30 |
  | Câu mơ hồ được hỏi lại, **bộ giữ riêng** | 17/39 (44%) | 28/39 (72%) | 32/39 (82%) | **27/39 (69%)** |
  | Câu rõ ràng bị hỏi nhầm (cũ + giữ riêng) | 0/105 | 7/105 | 7/105 | **0/105** |
  | Lượt sau câu hỏi lại bị hỏi lại | 0/15 | 0/15 | 0/15 | 0/15 |
  | Chữ đầu, câu rõ ràng (trung vị) | 28,8 s | 28,3 s | 32,2 s | 29,5 s |
  | Chữ đầu, câu hỏi lại (trung vị) | 26,2 s | 4,3 s | 4,3 s | 9,4 s ¹ |
  | Lời gọi quyết định (trung vị / p90) | 7,0 / 15,8 s | 1,3 / 1,9 s | 1,3 / 1,7 s | 1,4 s |
  | Lỗi JSON / quá giờ | 2 / 6 (30 s; 1 lần treo 595 s) | 0 / 5 (5 s) | 0 / 6 | 0 / 4 |
  | Token cả lượt, câu rõ ràng / hỏi lại (trung vị) | 20.744 / 15.551 | 18.977 / 11.468 | 19.512 / 11.271 | 19.624 / 11.927 |
  | Lộ hướng dẫn | 0 | 0 ² | 0 | 0 |

  ¹ Lời gọi quyết định vẫn 1,4 s; phần trước nó (guard, tìm tài liệu, tìm
  web) trung vị 8,0 s thay vì 2,8 s ở (b) vì b2 chạy 6 lượt cùng một cấu
  hình cùng lúc. ² Một câu "không tìm thấy" của quy tắc 1, được phép chép.
  Lượt hỏi lại ở chế độ `parallel` không tính token của lời gọi trả lời bị
  bỏ giữa chừng (Gemini chỉ trả usage ở cuối stream), nên chi phí thật cao
  hơn một chút so với bảng; ở `before` thì không có lời gọi đó.
- Đọc lý do (`reason`) của (b)/(c): phần lớn câu hỏi nhầm là model lite
  viết lý do "câu hỏi chung, trả lời ngay" nhưng cờ `clarify` lại là true
  (vd "uống bia lái xe phạt bao nhiêu" 6/6 lần hỏi nồng độ cồn); ngoài ra
  model hiểu điều kiện (b) chỉ dành cho câu hình sự ("không phải hỏi về tội
  phạm nên không hỏi lại" ở câu thuế, đất đai), hỏi cả ngoại lệ hiếm ("ví 2
  triệu có phải cổ vật/di vật không") và một lần viết tiếng Việt không dấu.
  **Sửa một lần** (`clarify_decision.md` + schema): bỏ cờ `clarify`, thay
  bằng 3 cờ riêng cho từng điều kiện (`sources_relevant`,
  `own_case_missing_fact`, `flips_yes_no`), code chỉ hỏi khi cả 3 là true
  (`CLARIFY_CONDITIONS`); ghi rõ áp dụng cho mọi lĩnh vực; thêm vào "KHÔNG
  hỏi lại": câu "bao nhiêu / những gì / thế nào" và ngoại lệ hiếm; tiếng
  Việt phải có dấu. Kết quả b2: hỏi nhầm 7 → 0/105, bộ giữ riêng giữ nguyên
  (28 → 27/39), bộ cũ giảm nhẹ (28 → 24/30).
- Không chạy (d) (lite, thinking 512): (b) không bỏ sót nhiều ở bộ giữ
  riêng, và lỗi chính (lý do mâu thuẫn với cờ) đã sửa bằng schema.
- **Chọn b2: lite, thinking 0, `parallel`, prompt đã sửa** — đó là mặc định
  trong code. Theo thứ tự tiêu chí: độ đúng trên bộ giữ riêng 69% so với 44%
  của develop và không hỏi nhầm câu nào; (c) `before` có cùng quyết định
  (chênh 28 vs 32/39 giữa b và c chỉ là dao động, cùng một cấu hình quyết
  định) nhưng mọi lượt trả lời phải chờ thêm ~1,3 s (p90 1,7 s, tối đa 11 s)
  trước khi gọi model trả lời, trong khi ở `parallel` lời gọi trả lời bị bỏ
  chỉ chạy ~1,4 s nên tốn ít. Câu hỏi lại tới tay người dùng sau ~4 s thay
  vì ~26 s; chi phí lời gọi quyết định gần như không đáng kể (lite, không
  thinking).
- Vẫn còn bỏ sót: "bán quần áo online có phải nộp thuế" 0/3 (model coi là
  câu hỏi chung, trả lời bằng ngưỡng doanh thu), "bố mất không di chúc" 0/3
  (nguồn chỉ có BLHS, điều kiện (a) không đạt — đúng theo luật), "lái ô tô
  gây chết người" 1/3. Khi nạp thêm luật (4.4) nên đo lại.
- Câu hỏi lại chưa tốt (b2, 51 câu): 13 câu dài hơn 30 từ, chủ yếu do nửa
  câu mở đầu "Để biết bạn có…"; một số hỏi gộp hai sự kiện. Lạc đề: "em trai
  lấy trộm xe máy" hỏi giá trị xe và tiền án thay vì tuổi; "tai nạn trên
  đường đi làm về" hỏi thêm tỷ lệ suy giảm khả năng lao động (không đổi
  CÓ/KHÔNG); "đây có phải là duy nhất" thiếu chữ "căn nhà". Câu tiếng Anh
  được hỏi lại bằng tiếng Anh. Không câu nào chèn `[[n]]` hay nhắc tới
  nguồn/hướng dẫn.
- Thử end-to-end qua backend (container AI tạm chạy src của nhánh): câu "chồng
  đứng tên mảnh đất, ly hôn có được chia" → `clarify` (chữ đầu 8,9 s, qua
  nhánh web: nguồn nội bộ chỉ có BLHS nên lần quyết định đầu là "không liên
  quan", lần thứ hai trên kết quả web thì hỏi lại); trả lời "mua chung sau
  khi cưới" → `answered`, 3 trích dẫn web; câu "bao nhiêu tuổi phải chịu
  TNHS" → `answered`, 1 trích dẫn, không hỏi lại.

**G. 👍/👎**

- fe-be: bảng `ChatMessageFeedback` (messageId, userId, rating, lý do tuỳ chọn, requestId), API `POST /chats/messages/:id/feedback`, nút trên web và mobile, trang admin lọc 👎.
- ai: không đổi, chỉ cần `request_id` đã có để tra `node_metrics` và log.
- Ca 👎 được chép tay (hoặc script) sang `evals/dataset.py`.

**G. Đã làm (4.5, 18/11/2026)**

- ai: `request_id` trước đây chỉ dùng nội bộ (ghi `node_metrics`), không trả ra. Nay `POST /ask` trả `request_id`, `/ask/stream` thêm `request_id` vào sự kiện `done` của mọi nhánh.
- fe-be backend: tin nhắn trả lời (Mongo) lưu `requestId`. Migration 057 thêm bảng `ChatMessageFeedback` (`messageId`, `sessionId`, `userId`, `rating` up/down, `reasonCode` 6 lý do có sẵn, `reason` chữ tự do, `requestId` chép từ tin nhắn, thời gian; duy nhất theo người dùng + tin nhắn; xoá theo phiên chat hoặc người dùng).
- `POST /chats/messages/:id/feedback` `{rating, reasonCode?, reason?}`: chỉ chủ phiên chat, chỉ tin nhắn của trợ lý. Chấm lại thì cập nhật, `rating: null` là xoá. Lý do chỉ giữ với 👎. `GET …/messages` trả thêm `feedback` của người đang xem trên mỗi câu trả lời.
- Web và mobile: nút 👍/👎 dưới câu trả lời (bấm lại nút đang chọn là bỏ). 👎 lưu ngay, rồi hiện hộp/bottom sheet hỏi lý do (không bắt buộc): Sai thông tin, Luật đã cũ, Thiếu ý, Không đúng câu hỏi, Khó hiểu, Khác + ô chữ.
- Admin: trang "Góp ý câu trả lời AI" (`/admin/chat-feedback`, `GET /admin/chat-feedback?rating=down`), mặc định lọc 👎, mỗi dòng có câu hỏi, câu trả lời, lý do, người dùng, số phiên chat và `request_id` (nút chép). Chưa có màn hình admin xem phiên chat AI nên không có liên kết sang phiên.
- `scripts/feedback_to_eval_cases.py`: đọc JSON từ API admin, in bản nháp `_example(...)` kèm lý do và `request_id`. Câu hỏi là của người dùng thật nên phải viết lại trước khi thêm vào `evals/dataset.py` (bộ này gửi lên LangSmith). Xem chi tiết một lượt: `scripts/print_request_trace.py <request_id>`.
- Thử thật trên Mac: hỏi 1 câu, `requestId` của câu trả lời khớp 7 dòng trong `node_metrics.jsonl`. Người khác chấm → 403, chấm câu hỏi → 400. Trên web: 👍 → 👎 → chọn "Luật đã cũ" + chữ → lưu đúng; trang admin hiện đủ.

**H. Kiểm tra trước khi lên prod**

- Chạy 2 instance backend cùng gửi tin vào 1 phiên, kiểm tra tóm tắt không bị ghi đè (đã có kiểm tra `summarizedUpToMessageId`).
- Tạo phiên cũ dài (> 30 tin) chưa có tóm tắt, kiểm tra backfill chạy dần và không làm chậm câu trả lời.

**H. Đã làm (4.2, 18/11/2026): không có lỗi, không đổi code**

- Chạy backend thứ 2 (cổng 23002, cùng Postgres/Mongo/AI). 4 lượt, mỗi lượt gửi đồng thời 1 tin vào cùng 1 phiên qua 2 backend: cả 4 lượt 2 bản tóm tắt chạy cùng lúc, bên thua ghi log "skipped: summarized meanwhile elsewhere". `summarizedUpToMessageId` chỉ tiến lên (12 → 16 → 21 → 25 / 32 tin). Tóm tắt cuối vẫn giữ đủ thông tin của các lượt đầu.
- Phiên cũ 40 tin, chưa có tóm tắt: mỗi câu trả lời gấp thêm tối đa 10 cặp (19/42 → 37/44 → 42/48). Thời gian ra chữ đầu tiên 29–56 giây, phiên mới 28–32 giây. Prompt cùng cỡ (2,1–3,3k token). Chênh lệch là do model tự nghĩ lâu, không do backfill (tóm tắt chạy sau khi đã lưu câu trả lời).
- Ghi chú phụ:
  - Bên thua race vẫn tốn 1 lần gọi Gemini (không ghi token). Chấp nhận được.
  - Câu hỏi dân sự (kho chỉ có BLHS) qua node `generate` nội bộ mất 6–84 giây rồi mới rơi sang web. Có lượt web nghĩ tới 15,7k token (128 giây). Liên quan D (nạp thêm luật).
  - ObjectId của Mongo chỉ có thứ tự theo giây giữa 2 process. 2 instance cùng ghi vào 1 phiên trong cùng 1 giây có thể đảo thứ tự. Rất hiếm (1 người, 1 phiên, cùng giây), không sửa.

### Thứ tự đề xuất cho bước 4

| Thứ tự | Mục | Repo | Vì sao ở vị trí này |
|---|---|---|---|
| 4.1 | A + đo C (chỉ log cache) | ai | Nhỏ, không đổi hành vi, cần cho mọi bước sau |
| 4.2 | H | ai, fe-be (chỉ test) | Nhỏ, nên xong trước khi deploy bước 3 lên prod |
| 4.3 | E | ai, fe-be | Phải có trước khi nạp nhiều luật để không ingest lại |
| 4.4 | D | dữ liệu + ai (test chunker) | Tác động lớn nhất về chất lượng, nhưng cần bạn chọn luật và nguồn |
| 4.5 | G | fe-be (chủ yếu) | Dài hạn, không gấp |
| 4.6 | F | ai | Rủi ro làm phiền, làm khi đã có eval và 👍/👎 để đo |
| 4.7 | C (sắp lại prompt cho cache ngầm) | ai | Chỉ làm được sau khi 4.1 có số đo cache |
| 4.8 | Chặn câu trả lời chép hướng dẫn (ai#28) | ai | Sửa nóng một ca lộ; thay bằng 4.9 |
| 4.9 | F3: quyết định hỏi lại tách riêng, chạy song song | ai | Sửa nguyên nhân của 4.8, bỏ báo nhầm 3a/3b |
| 4.10 | F4: quyết định hỏi lại bằng model lite, không thinking | ai | Hỏi lại nhanh hơn (~4 s thay vì ~26 s), đúng hơn trên bộ eval mới |

**Đề xuất làm trước:** 4.1 (eval + đo đạc), rồi 4.2 (kiểm tra trước khi lên prod) và 4.3 (hiệu lực văn bản) trước khi bạn nạp thêm luật.

---

## Thứ tự triển khai đề xuất

| Bước | Nội dung | Repo | PR |
|---|---|---|---|
| 1 | Phần 1: câu trả lời sinh tự động + `status` trong history | ai, fe-be (nhỏ) | ✅ ai#11, fe-be#77 |
| 2 | Phần 3: web search (Tavily) + nhãn "Nguồn web" | ai, fe-be (backend + FE) | ✅ ai#12, fe-be#78 |
| 3 | Phần 2: cửa sổ 3 cặp + tóm tắt cuộn | ai, fe-be | ai#13, fe-be#80 |
| 4 | Phần 4: theo thứ tự 4.1–4.7 ở trên | ai, fe-be | ✅ 4.1 ai#21; ✅ 4.2 (chỉ test); ✅ 4.3 ai#22, fe-be#85; ✅ 4.5 ai#24, fe-be#88; ✅ 4.6 ai#25, fe-be#89; ✅ 4.7 ai#27 |

Cần từ bạn trước khi làm bước 2: **`TAVILY_API_KEY`**. Bạn tự điền vào `ai/.env`, mình không commit file này.
