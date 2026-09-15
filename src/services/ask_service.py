import re
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Iterator, TypedDict

from langgraph.graph import END, START, StateGraph

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider
from src.prompts import load_prompt, load_prompt_dir
from src.schemas.ask import (
    AskIntent,
    AskResponse,
    AskStatus,
    AttachmentInput,
    ChatRole,
    ChatTurn,
    Citation,
)
from src.schemas.token_usage import TokenUsage
from src.services.attachment_service import AttachmentService, ResolvedAttachment
from src.services.citation_formatter import CitationFormatter
from src.services.elasticsearch_chunk_store import ElasticsearchChunkStore
from src.services.embedding_service import EmbeddingService
from src.services.generation_service import (
    FALLBACK_ANSWER,
    GENERATION_ERROR_ANSWER_TRANSLATIONS,
    NO_CONTEXT_MARKER,
    GenerationService,
)
from src.services.intent_guard_service import IntentGuardService
from src.services.language_detection import detect_language_offline
from src.services.node_metrics_service import NodeMetricsRecorder
from src.services.reranker_service import RerankerService

UNSAFE_ANSWER = load_prompt("messages/unsafe_answer.md")

OUT_OF_SCOPE_ANSWER = load_prompt("messages/out_of_scope_answer.md")
# Dùng thay OUT_OF_SCOPE_ANSWER khi intent_guard đánh dấu is_greeting=true —
# câu hỏi chỉ là lời chào hỏi/xã giao, không phải một chủ đề ngoài phạm vi
# thật sự, nên trả lời thân thiện thay vì từ chối cứng nhắc (xem
# AskService._out_of_scope_fallback_node và GUARD_PROMPT_TEMPLATE).
GREETING_ANSWER = load_prompt("messages/greeting_answer.md")

# Bản dịch tĩnh sẵn (viết tay 1 lần, KHÔNG gọi Gemini lúc chạy) — để nhánh
# chặn từ khóa cứng trong intent_guard (_has_injection_keyword) vẫn không
# phụ thuộc LLM chút nào ở bất kỳ bước nào, nhưng không mặc định tiếng Anh
# cho mọi ngôn ngữ không phải tiếng Việt (hệ thống phục vụ đa ngôn ngữ, xem
# GUARD_PROMPT_TEMPLATE). Key là mã ngôn ngữ langdetect trả về (ISO 639-1);
# ngôn ngữ nào không có trong danh sách này thì dùng SECURITY_ANSWER_EN.
SECURITY_ANSWER_TRANSLATIONS: dict[str, str] = load_prompt_dir(
    "messages/security_answer_translations"
)
SECURITY_ANSWER = SECURITY_ANSWER_TRANSLATIONS["vi"]
SECURITY_ANSWER_EN = SECURITY_ANSWER_TRANSLATIONS["en"]

# Xảy ra đúng lúc Gemini lỗi/hết quota (guard fail-closed) nên không thể gọi
# thêm Gemini để dịch câu này (sẽ lỗi tiếp) — cùng cơ chế bản dịch tĩnh +
# langdetect cục bộ như SECURITY_ANSWER_TRANSLATIONS ở trên (xem
# _service_unavailable_fallback_node), không mặc định tiếng Anh cho người
# hỏi bằng ngôn ngữ khác nữa.
SERVICE_UNAVAILABLE_ANSWER_TRANSLATIONS: dict[str, str] = load_prompt_dir(
    "messages/service_unavailable_translations"
)
# Hằng số tiếng Anh gốc — vẫn cần giữ lại để nhận diện sentinel này trong
# lịch sử hội thoại cũ (đã lưu trước khi có bản dịch đa ngôn ngữ) và làm giá
# trị fallback khi không đoán được ngôn ngữ.
SERVICE_UNAVAILABLE_ANSWER = SERVICE_UNAVAILABLE_ANSWER_TRANSLATIONS["en"]

CONTEXT_DEPENDENT_WORDS = [
    "nó", "điều đó", "vậy còn", "bao nhiêu", "mức phạt này",
    "trường hợp này", "khi đó", "thì sao", "như thế nào",
]

# Khớp marker "[[n]]" model chèn inline ngay sau câu/mệnh đề dùng TÀI LIỆU n
# (xem rule #3 trong GENERATION_SYSTEM_PROMPT). Marker này ĐƯỢC hiển thị cho
# người dùng nguyên văn (không bóc khỏi answer như "Nguồn:" trước đây) — FE
# tự thay nó bằng 1 số nhỏ bấm được, mở tài liệu tương ứng (xem Citation.index
# trong schemas/ask.py để biết cách khớp n với đúng citation).
CITATION_MARKER_RE = re.compile(r"\[\[(\d+)\]\]")


class RAGState(TypedDict, total=False):
    # ID nội bộ để nối các dòng metrics (xem NodeMetricsRecorder) của cùng 1
    # lượt hỏi-đáp lại với nhau — KHÔNG phải dữ liệu nghiệp vụ, không liên
    # quan chat session id ở tầng API.
    request_id: str
    question: str
    history: list[ChatTurn]
    history_text: str
    # Số từ mục tiêu cho câu trả lời (gắn theo preset độ dài admin chọn — xem
    # ThinkingLevel.targetWords bên backend) + trần TỔNG token AN TOÀN cho 1
    # lượt của Gemini ở _generate_node (thinking_config luôn AUTOMATIC —
    # thinking_budget=-1, không ép trần riêng nữa, xem
    # GenerationService.generate_answer). NestJS tự resolve từ bảng
    # ThinkingLevels (admin CRUD được) rồi gửi thẳng xuống, AI service không
    # còn biết khái niệm "level" nào cả. Không ảnh hưởng các lệnh gọi Gemini
    # phụ khác (intent_guard, rewrite, title...).
    target_words: int
    max_output_tokens: int
    # Phong cách trả lời — ENUM cố định (xem
    # GenerationService.STYLE_PROMPT_FRAGMENTS), KHÔNG phải text tự do.
    style_key: str | None
    # File/ảnh đính kèm CÙNG câu hỏi hiện tại, đã tải bytes từ Minio + trích
    # text sẵn (xem AttachmentService.resolve) — chỉ _generate_node dùng tới,
    # không ảnh hưởng intent_guard/retrieval.
    attachments: list[ResolvedAttachment]
    intent_status: str
    is_reformat_only: bool
    # True khi intent_status=OUT_OF_SCOPE và câu hỏi chỉ là lời chào hỏi/xã
    # giao — xem IntentClassification.is_greeting và
    # AskService._out_of_scope_fallback_node.
    is_greeting: bool
    # Tên ngôn ngữ của question, phát hiện ở intent_guard — dùng để sinh câu
    # trả lời + tiêu đề bằng đúng ngôn ngữ người dùng gõ.
    language: str
    # Bản dịch tiếng Việt của question — dùng cho retrieval (embedding/BM25/
    # rewrite ngữ cảnh) vì kho tài liệu luật toàn bộ là tiếng Việt.
    question_vi: str
    # Bản question_vi ĐÃ GIẢI QUYẾT NGỮ CẢNH, do intent_guard tính sẵn trong
    # CÙNG lệnh Gemini với classify (xem IntentGuardService, guard.md) — dùng
    # thay cho lệnh generator.rewrite_query riêng trước đây khi câu hỏi phụ
    # thuộc ngữ cảnh hội thoại (xem _resolve_retrieval_query).
    retrieval_query_vi: str
    retrieval_query: str
    reference_text: str
    citations: list[Citation]
    answer: str
    status: str
    token_usage: TokenUsage


class AskService:
    """LangGraph RAG workflow cho hỏi-đáp pháp luật.

    START -> intent_guard -> (retrieve | safety_fallback | out_of_scope_fallback
    | security_fallback) -> retrieve rẽ tiếp thành (generate | fallback) -> END.
    """

    def __init__(
        self,
        provider: GeminiProvider | None = None,
        model: str | None = None,
    ) -> None:
        self.settings = get_settings()
        # KHÔNG truyền `model` xuống guard nữa — guard tự dùng model riêng
        # (settings.intent_guard_model, nhanh hơn model trả lời chính) trừ
        # khi có nhu cầu override rõ ràng sau này. Vẫn truyền `provider`
        # (ai_studio/vertex_ai) — đó là lựa chọn hạ tầng/xác thực, không phải
        # lựa chọn CHẤT LƯỢNG như model, nên giữ đồng bộ với phần còn lại của
        # request. Xem latency-optimization-notes.md.
        self.guard = IntentGuardService(provider)
        # EmbeddingService không nhận model — luôn dùng model embedding riêng
        # (settings.embedding_model, vd "gemini-embedding-001"), không liên
        # quan tới model TRẢ LỜI admin chọn cho AI Studio/Vertex AI.
        self.embedder = EmbeddingService(provider)
        self.generator = GenerationService(provider, model)
        self.attachment_service = AttachmentService()
        self.es_store = ElasticsearchChunkStore()
        self.reranker = RerankerService()
        self.citation_formatter = CitationFormatter()
        self.metrics = NodeMetricsRecorder(
            self.settings.node_metrics_log_path,
            enabled=self.settings.node_metrics_enabled,
            max_bytes=self.settings.node_metrics_max_bytes,
            backup_count=self.settings.node_metrics_backup_count,
        )
        # Kết quả embed "đoán trước", chạy song song với intent_guard — xem
        # _maybe_start_speculative_embed/_consume_speculative_embed. AskService
        # được tạo MỚI mỗi request (xem src/api/ask.py) nên dùng self làm nơi
        # giữ tạm 1 kết quả đang chạy là an toàn, không lẫn giữa các request.
        self._speculative_embed: dict | None = None
        self.app = self._build_graph()

    def ask(
        self,
        question: str,
        history: list[ChatTurn],
        target_words: int = 300,
        max_output_tokens: int = 2048,
        style_key: str | None = None,
        attachments: list[AttachmentInput] | None = None,
    ) -> AskResponse:
        history_text = self._format_history(history)
        # Bắt đầu embed sớm TRƯỚC CẢ resolve attachment — chạy nền song song
        # với intent_guard_node (chạy ngay sau trong self.app.invoke) và với
        # việc đọc/OCR file đính kèm nếu có. Xem
        # _maybe_start_speculative_embed.
        self._maybe_start_speculative_embed(question, history_text)

        initial_state: RAGState = {
            "request_id": uuid.uuid4().hex,
            "question": question,
            "history": history,
            "history_text": history_text,
            "target_words": target_words,
            "max_output_tokens": max_output_tokens,
            "style_key": style_key,
            # Resolve MỘT LẦN ở đây (tải bytes từ Minio + parse), không phải
            # 1 node riêng trong graph — chỉ chạy đúng 1 lần mỗi request nên
            # không cần thêm node/edge chỉ để làm việc này.
            "attachments": self.attachment_service.resolve(attachments or []),
        }

        final_state = self.app.invoke(initial_state)

        return AskResponse(
            answer=final_state["answer"],
            citations=final_state.get("citations", []),
            status=AskStatus(final_state["status"]),
            token_usage=final_state.get("token_usage", TokenUsage()),
            language=final_state.get("language") or "English",
        )

    def ask_stream(
        self,
        question: str,
        history: list[ChatTurn],
        target_words: int = 300,
        max_output_tokens: int = 2048,
        style_key: str | None = None,
        attachments: list[AttachmentInput] | None = None,
    ) -> Iterator[dict]:
        """Biến thể streaming của ask(): tái dùng đúng các node method của
        graph (không đi qua StateGraph.invoke, vốn chặn tới khi xong toàn bộ)
        để có thể yield token trả lời ngay khi Gemini sinh ra.

        Yield các event dict:
        - {"type": "chunk", "text": "..."}: từng mảnh text của câu trả lời
          (đã bao gồm nguyên văn các marker "[[n]]" model chèn inline).
        - {"type": "citations", "citations": [...]}: gửi 1 lần, SAU khi answer
          đã stream xong — chỉ khi đó mới biết chính xác model dùng citation
          nào qua (các) marker "[[n]]" xuất hiện trong answer.
        - {"type": "status", "text": "..."}: cập nhật tiến trình xử lý, hiện
          tại chỉ bắn 1 lần TRƯỚC khi đọc file đính kèm (nếu có) — bước này có
          thể chậm (OCR PDF scan) nên báo trước để FE khỏi hiện màn hình
          trống trong lúc chờ, không có ý nghĩa nghiệp vụ nào khác.
        - {"type": "done", "status": "..."}: cuối cùng, kèm status.
        """
        history_text = self._format_history(history)
        # Xem comment tương ứng ở ask() — cùng lý do, bắt đầu embed sớm trước
        # cả bước đọc/resolve attachment bên dưới.
        self._maybe_start_speculative_embed(question, history_text)

        state: RAGState = {
            "request_id": uuid.uuid4().hex,
            "question": question,
            "history": history,
            "history_text": history_text,
            "target_words": target_words,
            "max_output_tokens": max_output_tokens,
            "style_key": style_key,
        }

        if attachments:
            yield {"type": "status", "text": "Đang đọc tệp đính kèm..."}
        state["attachments"] = self.attachment_service.resolve(attachments or [])

        state.update(self._intent_guard_node(state))
        intent_route = self._route_intent(state)

        if intent_route not in ("hop_le", "dinh_dang_lai"):
            fallback_node = {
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
            }
            return

        if intent_route == "dinh_dang_lai":
            # Đường stream không gọi trực tiếp _reformat_node (cần yield từng
            # chunk ngay khi Gemini sinh ra) nên log riêng ở đây cho khớp tên
            # node với đường ask() không streaming (đi qua graph thật).
            with self._timed_node(state, "reformat"):
                self._log_node("reformat")
                previous_answer = self._last_assistant_answer(state.get("history", []))

                full_answer = ""
                for text_chunk in self.generator.reformat_answer_stream(
                    state["question"], previous_answer
                ):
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
                # Không tra cứu lại tài liệu -> không có danh sách citation
                # object mới để gắn kèm (câu trả lời viết lại vẫn có thể tự
                # chứa marker "[[n]]" sao chép từ câu trả lời gốc, nhưng
                # không có citation nào khớp index cho riêng lượt này -> FE
                # hiện marker dạng số tĩnh, không bấm mở tài liệu được).
                yield {"type": "citations", "citations": []}
                yield {
                    "type": "done",
                    "status": status,
                    "token_usage": total_usage.model_dump(),
                    "language": state.get("language") or "English",
                }
            return

        state.update(self._retrieve_node(state))
        retrieval_route = self._route_retrieval(state)

        if retrieval_route != "co_du_lieu":
            result = self._fallback_node(state)

            yield {"type": "citations", "citations": []}
            yield {"type": "chunk", "text": result["answer"]}
            yield {
                "type": "done",
                "status": result["status"],
                "token_usage": result["token_usage"].model_dump(),
                "language": state.get("language") or "English",
            }
            return

        # Tương tự nhánh "reformat" ở trên: không gọi trực tiếp _generate_node
        # vì cần yield từng chunk ngay khi sinh ra, nên log riêng ở đây.
        with self._timed_node(state, "generate"):
            self._log_node("generate")
            language = state.get("language", "Vietnamese")

            full_answer = ""  # bản GỐC model viết ra, kèm nguyên các marker
            # "[[n]]" — dùng để lọc citation ở cuối. Marker KHÔNG cần giấu
            # khỏi client (khác "Nguồn:" trước đây) vì FE tự thay nó bằng số
            # bấm được ngay trong lúc render, nên chỉ còn 1 việc phải đệm:
            # "nhìn trước" đủ len(NO_CONTEXT_MARKER) ký tự đầu tiên trước khi
            # forward cho client — nếu forward luôn từng chunk thô, gặp answer
            # dạng "không có dữ liệu" thì mã đánh dấu đã lỡ hiện lên màn hình
            # trước khi ta kịp nhận ra và bóc mã đi.
            checked_marker = False
            is_no_context = False
            # True nếu model đã trả lời thật RỒI VẪN chèn thêm
            # "{NO_CONTEXT_MARKER}" ở đâu đó về sau (vi phạm rule #1 —
            # marker chỉ hợp lệ khi là TOÀN BỘ answer, xem
            # _strip_stray_no_context_marker) — đã xảy ra thật với câu hỏi
            # tóm tắt file đính kèm khi tài liệu tra cứu không liên quan.
            # Từ lúc phát hiện, ngừng forward chunk cho client (phần còn lại
            # chỉ là câu xin lỗi rập khuôn, không có gì đáng giữ).
            stray_marker_cut = False
            display_buffer = ""

            for text_chunk in self.generator.generate_answer_stream(
                state["question"],
                state["history_text"],
                state["reference_text"],
                language,
                state["target_words"],
                state["max_output_tokens"],
                state.get("style_key"),
                state.get("attachments"),
            ):
                full_answer += text_chunk
                display_buffer += text_chunk

                if not checked_marker:
                    if len(display_buffer) < len(NO_CONTEXT_MARKER):
                        continue
                    checked_marker = True
                    if display_buffer.startswith(NO_CONTEXT_MARKER):
                        is_no_context = True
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
                    # Giữ lại phần đuôi CÓ THỂ là tiền tố marker bị chia cắt
                    # giữa 2 chunk liên tiếp Gemini trả về — chỉ forward phần
                    # chắc chắn an toàn, không phải toàn bộ display_buffer.
                    holdback = len(NO_CONTEXT_MARKER) - 1
                    if len(display_buffer) > holdback:
                        yield {"type": "chunk", "text": display_buffer[:-holdback]}
                        display_buffer = display_buffer[-holdback:]
                    continue

                if display_buffer:
                    yield {"type": "chunk", "text": display_buffer}
                    display_buffer = ""

            # Flush phần còn giữ lại trong buffer (case answer ngắn hơn
            # len(NO_CONTEXT_MARKER) chưa từng qua nhánh forward ở trên, hoặc
            # phần đuôi giữ lại đề phòng marker bị chia cắt mà cuối cùng
            # không phải marker thật) — bỏ qua nếu đã cắt do stray marker.
            if display_buffer and not stray_marker_cut:
                yield {"type": "chunk", "text": display_buffer}

            # Chỉ biết chính xác citation nào được dùng sau khi có
            # full_answer — gửi sự kiện "citations" một lần duy nhất ở đây
            # (không gửi sớm bằng top-K trước khi generate, vì lúc đó chưa
            # biết model thực sự dựa vào tài liệu nào qua (các) marker
            # "[[n]]").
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
            }

    # --- Xây dựng graph ---------------------------------------------------

    def _build_graph(self):
        workflow = StateGraph(RAGState)

        workflow.add_node("intent_guard", self._intent_guard_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("reformat", self._reformat_node)
        workflow.add_node("fallback", self._fallback_node)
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
                "khong_co_du_lieu": "fallback",
            },
        )

        workflow.add_edge("generate", END)
        workflow.add_edge("reformat", END)
        workflow.add_edge("fallback", END)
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
                state.get("history_text", ""),
                state.get("attachments"),
            )
            self._log_node(
                "intent_guard",
                f"intent={classification.intent.value} "
                f"is_reformat_only={classification.is_reformat_only} "
                f"is_greeting={classification.is_greeting} "
                f"language={classification.language}",
            )
            usage = state.get("token_usage", TokenUsage()) + self.guard.last_usage
            return {
                "intent_status": classification.intent.value,
                "is_reformat_only": classification.is_reformat_only,
                "is_greeting": classification.is_greeting,
                "language": classification.language,
                "question_vi": classification.question_vi,
                "retrieval_query_vi": classification.retrieval_query_vi,
                "token_usage": usage,
            }

    def _retrieve_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "retrieve"):
            self._log_node("retrieve")
            # Luôn tìm kiếm trên bản tiếng Việt (question_vi), bất kể câu hỏi
            # gốc viết bằng ngôn ngữ nào — kho tài liệu luật toàn bộ là tiếng
            # Việt, và phần BM25 (so khớp từ khóa) trong hybrid_search gần
            # như vô dụng nếu câu tìm kiếm khác ngôn ngữ với nội dung tài liệu.
            question = state.get("question_vi") or state["question"]
            history_text = state["history_text"]

            # Ghi riêng từng bước con của "retrieve" (rewrite/embed/search/
            # rerank) vào node_metrics thay vì chỉ có tổng "retrieve" —
            # trước đây chỉ in ra stdout (dòng "[latency] hybrid_search=...")
            # nên không tổng hợp được qua scripts/print_node_metrics.py, phải
            # đoán bước nào chiếm phần lớn thời gian. Xem
            # latency-optimization-notes.md.
            request_id = state.get("request_id", "")

            rewrite_started = time.perf_counter()
            retrieval_query = self._resolve_retrieval_query(
                question, history_text, state.get("retrieval_query_vi", "")
            )
            self.metrics.record(
                request_id,
                "retrieve.rewrite",
                (time.perf_counter() - rewrite_started) * 1000,
            )

            embed_started = time.perf_counter()
            # Nếu _maybe_start_speculative_embed đã đoán trước đúng
            # (retrieval_query khớp) thì đây chỉ là chờ 1 lệnh embed ĐÃ chạy
            # song song với intent_guard, không phải gọi mới — xem
            # latency-optimization-notes.md mục #7/#14.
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

            # Rerank tắt: lấy đúng retrieval_top_k như cũ, không đổi hành vi.
            # Rerank bật: lấy pool rộng hơn rồi để Cohere chấm điểm ngữ nghĩa
            # thật, cắt lại còn đúng retrieval_top_k trước khi vào prompt —
            # kích thước context vào prompt không đổi dù bật/tắt.
            rerank_enabled = self.settings.rerank_enabled
            pool_size = (
                self.settings.rerank_candidate_pool_size
                if rerank_enabled
                else self.settings.retrieval_top_k
            )

            search_started = time.perf_counter()
            hits = self.es_store.hybrid_search(
                query_vector, retrieval_query, pool_size=pool_size
            )
            search_elapsed_ms = (time.perf_counter() - search_started) * 1000
            self.metrics.record(request_id, "retrieve.search", search_elapsed_ms)

            rerank_elapsed_ms = 0.0
            if rerank_enabled:
                rerank_started = time.perf_counter()
                hits = self.reranker.rerank(retrieval_query, hits)
                rerank_elapsed_ms = (time.perf_counter() - rerank_started) * 1000
                self.metrics.record(request_id, "retrieve.rerank", rerank_elapsed_ms)

                # Lọc theo relevance_score CỦA COHERE (thang 0-1, khác thang
                # RRF thô đã lọc ở hybrid_search) — phải lọc trước
                # _build_reference để đánh số "TÀI LIỆU n" không lệch khỏi
                # index trong citations.
                min_score = self.settings.rerank_min_relevance_score
                if min_score > 0:
                    hits = [
                        (doc, score) for doc, score in hits if score >= min_score
                    ]

            print(
                f"[latency] hybrid_search={search_elapsed_ms:.0f}ms "
                f"rerank={rerank_elapsed_ms:.0f}ms (enabled={rerank_enabled})"
            )

            expand_started = time.perf_counter()
            hits = self._expand_hits_to_full_articles(hits)
            self.metrics.record(
                request_id,
                "retrieve.expand",
                (time.perf_counter() - expand_started) * 1000,
            )

            reference_text, citations = self._build_reference(hits)

            # Không còn rewrite_usage riêng — chi phí rewrite (khi cần) giờ
            # đã tính trong self.guard.last_usage ở _intent_guard_node (gộp
            # chung 1 lệnh Gemini, xem _resolve_retrieval_query).
            usage = state.get("token_usage", TokenUsage()) + embed_usage

            return {
                "retrieval_query": retrieval_query,
                "reference_text": reference_text,
                "citations": citations,
                "token_usage": usage,
            }

    def _generate_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "generate"):
            self._log_node("generate")
            answer = self.generator.generate_answer(
                state["question"],
                state["history_text"],
                state["reference_text"],
                state.get("language", "Vietnamese"),
                state["target_words"],
                state["max_output_tokens"],
                state.get("style_key"),
                state.get("attachments"),
            )
            usage = state.get("token_usage", TokenUsage()) + self.generator.last_usage

            # Dù retrieval có tài liệu vượt ngưỡng RRF, model vẫn có thể tự
            # đánh giá chúng không thực sự trả lời được câu hỏi (xem rule #1
            # trong GENERATION_SYSTEM_PROMPT) — khi đó phải coi như
            # no_context, không gắn kèm các citation không liên quan vào một
            # response "answered". Model tự viết câu này bằng đúng ngôn ngữ đã
            # yêu cầu (sau mã đánh dấu), nên chỉ cần bỏ mã đi, không cần dịch
            # lại lần nữa.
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

            # Luôn ghi đè "citations" bằng tập đã lọc theo marker "[[n]]"
            # model thực sự dùng — không được bỏ qua bước này, nếu không
            # top-K gốc từ _retrieve_node vẫn còn nguyên trong state và lọt
            # qua im lặng.
            used_citations = self._filter_used_citations(
                answer, state.get("citations", []), bool(state.get("attachments"))
            )

            # Marker "[[n]]" giữ nguyên trong answer hiển thị (khác "Nguồn:"
            # trước đây phải bóc khỏi text) — FE tự thay nó bằng số bấm được.
            return {
                "answer": answer,
                "citations": used_citations,
                "status": AskStatus.ANSWERED.value,
                "token_usage": usage,
            }

    def _reformat_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "reformat"):
            self._log_node("reformat")
            # Yêu cầu chỉ trình bày lại câu trả lời pháp lý ngay trước đó —
            # không tra cứu tài liệu mới, chỉ biến đổi đúng nội dung đã có
            # sẵn. Router (_route_intent) đã đảm bảo lượt ngay trước là 1 câu
            # trả lời của assistant trước khi rẽ vào node này.
            previous_answer = self._last_assistant_answer(state.get("history", []))
            answer = self.generator.reformat_answer(state["question"], previous_answer)
            usage = state.get("token_usage", TokenUsage()) + self.generator.last_usage

            if self._is_generation_error(answer):
                return {
                    "answer": answer,
                    "citations": [],
                    "status": AskStatus.ERROR.value,
                    "token_usage": usage,
                }

            # Không có retrieval mới ở lượt này nên không có danh sách
            # citation object để lọc/gắn kèm (câu trả lời viết lại có thể vẫn
            # tự chứa marker "[[n]]" sao chép từ câu trả lời gốc, nhưng không
            # có citation nào khớp index cho riêng lượt này).
            return {
                "answer": answer,
                "citations": [],
                "status": AskStatus.ANSWERED.value,
                "token_usage": usage,
            }

    def _translate_fixed_fallback(
        self, state: RAGState, fixed_text: str
    ) -> tuple[str, TokenUsage]:
        # 4 fallback này (khác no_context sinh giữa lúc generate — xem
        # _extract_no_context_text) là hằng số Python trả thẳng, KHÔNG đi qua
        # Gemini nên GENERATION_SYSTEM_PROMPT không có tác dụng gì với chúng
        # — phải tự dịch riêng bằng ngôn ngữ đã phát hiện ở intent_guard.
        language = state.get("language", "Vietnamese")
        answer = self.generator.translate_fixed_answer(fixed_text, language)
        usage = state.get("token_usage", TokenUsage()) + self.generator.last_usage
        return answer, usage

    def _fallback_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "fallback"):
            self._log_node("fallback")
            answer, usage = self._translate_fixed_fallback(state, FALLBACK_ANSWER)
            return {
                "answer": answer,
                "citations": [],
                "status": AskStatus.NO_CONTEXT.value,
                "token_usage": usage,
            }

    def _safety_fallback_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "safety_fallback"):
            self._log_node("safety_fallback")
            answer, usage = self._translate_fixed_fallback(state, UNSAFE_ANSWER)
            return {
                "answer": answer,
                "citations": [],
                "status": AskStatus.UNSAFE.value,
                "token_usage": usage,
            }

    def _out_of_scope_fallback_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "out_of_scope_fallback"):
            self._log_node("out_of_scope_fallback")
            fixed_text = (
                GREETING_ANSWER if state.get("is_greeting") else OUT_OF_SCOPE_ANSWER
            )
            answer, usage = self._translate_fixed_fallback(state, fixed_text)
            return {
                "answer": answer,
                "citations": [],
                "status": AskStatus.OUT_OF_SCOPE.value,
                "token_usage": usage,
            }

    def _security_fallback_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "security_fallback"):
            self._log_node("security_fallback")

            language = state.get("language", "Vietnamese")
            if not language:
                # Chặn bởi lớp từ khóa cứng (intent_guard._has_injection_keyword)
                # -> không qua LLM nên không có "language" tin cậy để dịch bằng
                # Gemini (_translate_fixed_fallback). Dùng langdetect (thư viện
                # thống kê n-gram chạy cục bộ, không gọi mạng/LLM) CHỈ để CHỌN
                # 1 bản dịch tĩnh đã viết sẵn — không dùng nó để phân loại/suy
                # luận, nên không phá tinh thần "độc lập LLM" của lớp chặn
                # này, mà cũng không mặc định tiếng Anh cho người hỏi bằng
                # tiếng Việt/Tây Ban Nha/Pháp/... (hệ thống đa ngôn ngữ).
                detected = detect_language_offline(state.get("question", ""))
                answer = SECURITY_ANSWER_TRANSLATIONS.get(detected, SECURITY_ANSWER_EN)
                return {
                    "answer": answer,
                    "citations": [],
                    "status": AskStatus.PROMPT_INJECTION.value,
                    "token_usage": state.get("token_usage", TokenUsage()),
                }

            answer, usage = self._translate_fixed_fallback(state, SECURITY_ANSWER)
            return {
                "answer": answer,
                "citations": [],
                "status": AskStatus.PROMPT_INJECTION.value,
                "token_usage": usage,
            }

    def _service_unavailable_fallback_node(self, state: RAGState) -> dict:
        with self._timed_node(state, "service_unavailable_fallback"):
            self._log_node("service_unavailable_fallback")
            # Guard vừa fail-closed vì Gemini lỗi/hết quota -> KHÔNG thể gọi
            # thêm Gemini để dịch câu báo lỗi này (sẽ lỗi tiếp) -> dùng
            # langdetect cục bộ (không gọi mạng/LLM) để chọn 1 bản dịch tĩnh
            # đã viết sẵn, cùng cơ chế với _security_fallback_node — người
            # hỏi bằng tiếng Việt/Nhật/... không còn bị trả lời tiếng Anh nữa.
            detected = detect_language_offline(state.get("question", ""))
            answer = SERVICE_UNAVAILABLE_ANSWER_TRANSLATIONS.get(
                detected, SERVICE_UNAVAILABLE_ANSWER
            )
            return {
                "answer": answer,
                "citations": [],
                "status": AskStatus.SERVICE_UNAVAILABLE.value,
                "token_usage": state.get("token_usage", TokenUsage()),
            }

    # --- Routers (điều kiện rẽ nhánh) ---------------------------------------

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

        if state.get("is_reformat_only") and self._last_assistant_answer(
            state.get("history", [])
        ):
            return "dinh_dang_lai"

        return "hop_le"

    def _route_retrieval(self, state: RAGState) -> str:
        # Có file/ảnh đính kèm cũng đủ để sang generate dù retrieval từ kho
        # luật chung không ra kết quả nào — người dùng đính kèm văn bản RIÊNG
        # (hợp đồng, đơn từ...) để hỏi về chính nội dung đó, không nhất thiết
        # phải trùng với văn bản luật đã ingest sẵn. Không có cả 2 mới thật sự
        # "không có dữ liệu".
        return (
            "co_du_lieu"
            if state.get("citations") or state.get("attachments")
            else "khong_co_du_lieu"
        )

    # --- Helpers --------------------------------------------------------------

    def _log_node(self, name: str, detail: str = "") -> None:
        suffix = f" ({detail})" if detail else ""
        print(f"[graph] node = {name}{suffix}")

    @contextmanager
    def _timed_node(self, state: RAGState, name: str):
        """Đo thời gian chạy thật của 1 node, ghi vào NodeMetricsRecorder —
        tách riêng khỏi _log_node (chỉ print ngay lập tức, không có timing)
        vì nhiều node chỉ biết nội dung "detail" muốn log giữa chừng thân
        hàm, còn thời gian chạy phải bọc quanh TOÀN BỘ thân hàm mới đúng.
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            duration_ms = (time.perf_counter() - start) * 1000
            self.metrics.record(state.get("request_id", ""), name, duration_ms)

    def _format_history(self, history: list[ChatTurn]) -> str:
        recent_turns = history[-self.settings.chat_history_max_turns :]

        lines = [f"{turn.role.value}: {turn.content}" for turn in recent_turns]

        return "\n".join(lines)

    def _last_assistant_answer(self, history: list[ChatTurn]) -> str | None:
        """Tìm câu trả lời THẬT gần nhất của assistant, dùng làm input cho
        yêu cầu định dạng lại ("lập bảng đi", "ngắn gọn hơn"...). Nếu lượt
        cuối là sentinel lỗi hệ thống (service-unavailable hoặc generation-
        error, ở BẤT KỲ bản dịch nào trong
        SERVICE_UNAVAILABLE_ANSWER_TRANSLATIONS/GENERATION_ERROR_ANSWER_TRANSLATIONS)
        — bỏ qua cặp (câu hỏi vừa hỏi, lỗi trả về) đó, lùi tiếp về lượt trả
        lời thật trước đó. Không làm vậy thì 1 lượt lỗi Gemini thoáng qua sẽ
        khiến yêu cầu định dạng lại kế tiếp đem chính câu báo lỗi ra định
        dạng, thay vì câu trả lời pháp lý thật (đã xảy ra thật).
        """
        remaining = history
        while remaining:
            last = remaining[-1]
            if last.role != ChatRole.ASSISTANT:
                return None
            is_system_error = any(
                self._matches_sentinel(last.content, translation)
                for translations in (
                    SERVICE_UNAVAILABLE_ANSWER_TRANSLATIONS,
                    GENERATION_ERROR_ANSWER_TRANSLATIONS,
                )
                for translation in translations.values()
            )
            if is_system_error:
                remaining = remaining[:-2]
                continue
            return last.content
        return None

    def _resolve_retrieval_query(
        self, question: str, history_text: str, retrieval_query_vi: str
    ) -> str:
        """`question` ở đây LUÔN là question_vi (xem lời gọi ở _retrieve_node).
        Cùng điều kiện needs_rewrite như trước (không đổi HÀNH VI khi nào cần
        viết lại), nhưng KHÔNG còn tự gọi generator.rewrite_query (1 lệnh
        Gemini riêng) nữa — dùng thẳng retrieval_query_vi mà intent_guard đã
        tính sẵn TRONG CÙNG lệnh phân loại (xem guard.md, IntentGuardService),
        gộp 2 lệnh gọi tuần tự thành 1. Xem latency-optimization-notes.md mục
        #10. GenerationService.rewrite_query vẫn còn nguyên (không xoá) làm
        đường lùi nếu evals cho thấy cách gộp này kém chính xác hơn.
        """
        needs_rewrite = history_text.strip() and any(
            word in question.lower() for word in CONTEXT_DEPENDENT_WORDS
        )

        if not needs_rewrite:
            return question

        return retrieval_query_vi or question

    def _maybe_start_speculative_embed(
        self, question: str, history_text: str
    ) -> None:
        """Bắt đầu embed CÂU HỎI GỐC ngay lập tức, chạy nền song song với
        intent_guard (và với việc đọc file đính kèm nếu có) — thay vì đợi
        intent_guard trả về question_vi rồi mới embed tuần tự như trước. Xem
        latency-optimization-notes.md mục #7/#14.

        CHỈ áp dụng khi cả 2 điều kiện sau đúng — sai bất kỳ điều kiện nào
        thì bỏ qua, _retrieve_node quay lại đường tuần tự cũ y hệt trước khi
        có tối ưu này (không có rủi ro SAI kết quả, chỉ mất phần latency đã
        định tiết kiệm):
        1. Câu hỏi đã là tiếng Việt (đoán CỤC BỘ bằng langdetect, không gọi
           LLM) — guard.md cam kết question_vi GIỮ NGUYÊN VĂN khi câu hỏi đã
           tiếng Việt, nên tin được question_vi == question mà không cần chờ
           intent_guard xác nhận.
        2. Không có từ khoá phụ thuộc ngữ cảnh (CONTEXT_DEPENDENT_WORDS)
           trong câu hỏi — nghĩa là retrieval_query cũng sẽ == question
           (_resolve_retrieval_query sẽ không cần rewrite).

        _consume_speculative_embed đối chiếu lại retrieval_query THẬT (sau khi
        có kết quả intent_guard) với `question` đã dùng ở đây trước khi cho
        dùng kết quả — đoán sai (không phải LEGAL, cần rewrite, hoặc
        question_vi khác question) thì bị bỏ, không ảnh hưởng gì tới câu trả
        lời cuối cùng.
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
            except Exception as exc:  # noqa: BLE001 — xem _consume_speculative_embed
                result["error"] = exc

        # Thread thường (không phải ThreadPoolExecutor) + daemon=True: không
        # cần shutdown() tường minh — nếu kết quả không bao giờ được tiêu thụ
        # (vd câu hỏi hoá ra UNSAFE/OUT_OF_SCOPE), thread tự chạy xong và tự
        # thoát, không rò rỉ tài nguyên.
        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        self._speculative_embed = {
            "question": question,
            "thread": thread,
            "result": result,
        }

    def _consume_speculative_embed(self, retrieval_query: str) -> list[float] | None:
        """None nếu không có kết quả đoán trước, hoặc đoán SAI (retrieval_query
        thật không khớp câu hỏi đã dùng để embed sớm) — cả 2 trường hợp,
        _retrieve_node tự gọi self.embedder.embed_text(retrieval_query) như
        cũ, không có gì khác biệt với trước khi có tối ưu này.
        """
        spec = self._speculative_embed
        self._speculative_embed = None

        if spec is None or spec["question"] != retrieval_query:
            return None

        spec["thread"].join()
        result = spec["result"]
        if "error" in result:
            # Lệnh embed đoán trước lỗi (network/quota/...) — để
            # _retrieve_node tự thử lại bình thường qua embedder.embed_text
            # (có retry riêng), không raise ở đây.
            return None

        return result.get("vector")

    def _matches_sentinel(self, answer: str, sentinel: str) -> bool:
        # So khớp sau khi chuẩn hoá whitespace (bỏ xuống dòng/khoảng trắng
        # thừa model có thể thêm) thay vì so nguyên văn tuyệt đối — nhưng vẫn
        # là so toàn bộ answer (không dùng startswith), vì answer có thể mở
        # đầu bằng đúng câu sentinel rồi tiếp tục trả lời phần câu hỏi khác
        # có căn cứ (câu hỏi nhiều phần, tài liệu chỉ đủ cho một phần).
        return " ".join(answer.strip().split()) == sentinel

    def _extract_no_context_text(self, answer: str) -> str | None:
        """None nếu answer không phải case "không có dữ liệu liên quan",
        ngược lại trả về phần nội dung sau NO_CONTEXT_MARKER (đã là câu dịch
        sẵn theo đúng ngôn ngữ answer, do chính model viết ra — xem rule #1
        trong GENERATION_SYSTEM_PROMPT). Thay cho cách so khớp NGUYÊN VĂN 1
        câu tiếng Việt cố định trước đây — cách cũ hỏng ngay khi answer cần
        viết bằng ngôn ngữ khác vì model dịch luôn cả câu đó.
        """
        stripped = answer.strip()
        if not stripped.startswith(NO_CONTEXT_MARKER):
            return None
        return stripped[len(NO_CONTEXT_MARKER) :].strip()

    def _strip_stray_no_context_marker(self, answer: str) -> str:
        """Lưới an toàn cấp code cho rule #1 trong GENERATION_SYSTEM_PROMPT:
        marker chỉ hợp lệ khi là TOÀN BỘ answer (case đó đã xử lý riêng ở
        _extract_no_context_text, hàm này không đụng tới). Nếu model lỡ VẪN
        chèn "{NO_CONTEXT_MARKER}" ở đâu đó SAU khi đã viết nội dung trả lời
        thật (đã xảy ra thật: model tóm tắt đúng file đính kèm xong tự thêm
        "<<NO_CONTEXT>> Tôi không tìm thấy..." vào cuối vì tài liệu tra cứu
        không liên quan, dù đính kèm đã đủ trả lời) — cắt bỏ từ marker đó trở
        đi, không hiện câu xin lỗi vô nghĩa này cho người dùng.
        """
        idx = answer.find(NO_CONTEXT_MARKER)
        if idx <= 0:
            return answer
        return answer[:idx].rstrip()

    def _is_generation_error(self, answer: str) -> bool:
        # GenerationService tự bắt exception (Gemini lỗi/hết quota/mất mạng)
        # và trả câu này thay vì raise — cần nhận diện được để không báo
        # nhầm status "answered" cho một lỗi hệ thống, và để FE có thể hiện
        # nút "Gửi lại" đúng chỗ (xem AskStatus.ERROR). Answer có thể là BẤT
        # KỲ bản dịch nào (xem GENERATION_ERROR_ANSWER_TRANSLATIONS), không
        # chỉ bản mặc định.
        return any(
            self._matches_sentinel(answer, translation)
            for translation in GENERATION_ERROR_ANSWER_TRANSLATIONS.values()
        )

    def _extract_cited_indices(self, answer: str) -> list[int]:
        """Trả về các số n trong marker "[[n]]" xuất hiện trong answer, theo
        đúng thứ tự xuất hiện lần đầu, không trùng lặp.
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
                # KHÁC hẳn nhánh không có đính kèm bên dưới: có đính kèm nghĩa
                # là câu trả lời HOÀN TOÀN có thể chỉ dựa vào file/ảnh, không
                # dùng tài liệu tra cứu nào — "không có marker [[n]]" lúc này
                # là tín hiệu THẬT (đúng theo rule mới trong system.md: không
                # dùng thì không chèn marker), không phải model quên chèn.
                # Giữ nguyên top-K ở đây sẽ hiện citation sai (đã xảy ra thật
                # — xem lịch sử), nên phải trả rỗng.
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
            # Có marker nhưng không khớp citation nào đã biết (model tự bịa
            # số n ngoài phạm vi TÀI LIỆU cung cấp) — giữ nguyên top-K để
            # không mất citation hoàn toàn, coi đây là trường hợp cần theo
            # dõi/QA thêm.
            print("[citation] Marker '[[n]]' không khớp citation nào, giữ nguyên top-K citations")
            return citations

        return used

    def _expand_hits_to_full_articles(
        self,
        hits: list[tuple[dict, float]],
    ) -> list[tuple[dict, float]]:
        """Ráp lại ĐỦ nội dung 1 Điều cho mỗi hit thuộc cấp "clause"/"point"
        (Điều dài đã bị LegalChunker chia nhỏ để embed chính xác hơn — xem
        legal_chunker.py), thay vì đưa thẳng từng mảnh rời rạc mà
        hybrid_search/rerank tình cờ xếp hạng cao vào prompt.

        Chỉ chạy SAU khi hits đã qua rerank + lọc ngưỡng (tập cuối cùng, nhỏ,
        cỡ đúng bằng retrieval_top_k) — nên chỉ cần ĐÚNG 1 lượt gọi
        Elasticsearch (get_chunks_by_parent_ids gộp mọi Điều thành 1 query
        `terms`) bất kể có bao nhiêu hit/Điều khớp, không nhân round-trip
        theo số lượng. Xem latency-optimization-notes.md — chi phí thêm ở
        đây chỉ là 1 query ES cục bộ (single-digit ms), không đáng kể so với
        embed/generate.

        Nhiều hit có thể cùng thuộc 1 Điều (vd 2 điểm khác nhau của Điều 3
        cùng lọt top-k) — chỉ giữ lại ĐÚNG 1 khối đã ráp cho mỗi parent_id,
        ở vị trí hit đầu tiên xuất hiện, để không lặp lại cùng nội dung 2 lần
        trong prompt.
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
            expanded.append((merged_source, score))

        return expanded

    def _merge_article_chunks(self, chunks: list[dict], fallback: dict) -> dict:
        """Ráp nội dung nhiều chunk con (cùng 1 `parent_id`) lại thành đúng
        văn bản gốc của Điều, theo thứ tự `chunk_index` (thứ tự IngestionService
        đánh số lúc ingest — TRÙNG thứ tự xuất hiện trong văn bản gốc vì
        LegalChunker luôn emit chunk tuần tự, xem ingestion_service.py).

        Mỗi chunk con (xem LegalChunker._split_article_into_child_chunks/
        _split_clause_into_point_chunks) tự lặp lại dòng tiêu đề Điều (và
        dòng tiêu đề Khoản, nếu là chunk cấp "point") ở đầu content — phải bỏ
        các dòng lặp này khi ráp, chỉ giữ lại đúng 1 lần mỗi tiêu đề.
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

        for index, (source, score) in enumerate(hits, start=1):
            content = source["content"]
            metadata = source["metadata"]
            label = self.citation_formatter.format_label(metadata)

            reference_blocks.append(
                f"--- TÀI LIỆU {index} (điểm: {score:.4f}) ---\n"
                f"Nguồn: {label}\n"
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
                )
            )

        return "\n".join(reference_blocks), citations
