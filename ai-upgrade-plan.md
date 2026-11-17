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

## Phần 4. Góp ý nâng cấp thêm

1. ✅ (bước 3) **Bỏ marker `[[n]]` khỏi history** trước khi đưa vào prompt (đỡ nhiễu, đỡ token).
2. **Eval cho nhánh từ chối và web** (đã có `evals/`):
   - không lộ cách gây hại,
   - câu trả lời lặp lại phải khác nhau,
   - câu trả lời từ web luôn có dòng ghi chú nguồn web và có `[[n]]`.
3. **Context caching của Gemini** cho system prompt dài (`generation/system.md` khoảng 1.100 từ): giảm chi phí và thời gian ra chữ đầu tiên.
4. **Kiểm tra hiệu lực văn bản:** khi trích dẫn, ưu tiên văn bản còn hiệu lực. Thêm trường hiệu lực / ngày ban hành khi ingest để model nói "văn bản này đã hết hiệu lực từ…".
5. **Phản hồi 👍/👎** trên từng câu trả lời, lưu kèm request_id để lọc ca tệ đưa vào eval.
6. **Câu hỏi làm rõ:** khi câu hỏi quá mơ hồ (thiếu loại hợp đồng, thời điểm…), cho phép model hỏi lại 1 câu thay vì đoán.

---

## Thứ tự triển khai đề xuất

| Bước | Nội dung | Repo | PR |
|---|---|---|---|
| 1 | Phần 1: câu trả lời sinh tự động + `status` trong history | ai, fe-be (nhỏ) | ✅ ai#11, fe-be#77 |
| 2 | Phần 3: web search (Tavily) + nhãn "Nguồn web" | ai, fe-be (backend + FE) | ✅ ai#12, fe-be#78 |
| 3 | Phần 2: cửa sổ 3 cặp + tóm tắt cuộn | ai, fe-be | ai#13, fe-be#80 |
| 4 | Phần 4: chọn từng mục theo ưu tiên | | |

Cần từ bạn trước khi làm bước 2: **`TAVILY_API_KEY`**. Bạn tự điền vào `ai/.env`, mình không commit file này.
