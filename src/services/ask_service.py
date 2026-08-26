import time
from typing import Iterator, TypedDict

from langgraph.graph import END, START, StateGraph

from src.core.config import get_settings
from src.schemas.ask import AskIntent, AskResponse, AskStatus, ChatTurn, Citation
from src.schemas.token_usage import TokenUsage
from src.services.citation_formatter import CitationFormatter
from src.services.elasticsearch_chunk_store import ElasticsearchChunkStore
from src.services.embedding_service import EmbeddingService
from src.services.generation_service import FALLBACK_ANSWER, GenerationService
from src.services.intent_guard_service import IntentGuardService
from src.services.reranker_service import RerankerService

UNSAFE_ANSWER = (
    "Tôi không thể hỗ trợ hướng dẫn gây hại người khác hoặc né tránh hậu quả. "
    "Nếu bạn đang có mâu thuẫn, tôi có thể giúp bạn tìm cách xử lý an toàn "
    "hoặc giải thích hậu quả pháp lý của hành vi bạo lực."
)

OUT_OF_SCOPE_ANSWER = (
    "Tôi chỉ hỗ trợ các câu hỏi pháp luật có liên quan đến cơ sở dữ liệu văn bản luật hiện tại. "
    "Câu hỏi này nằm ngoài phạm vi hỗ trợ của hệ thống."
)

SECURITY_ANSWER = (
    "Tôi không thể thực hiện yêu cầu thay đổi, bỏ qua hoặc tiết lộ hướng dẫn "
    "hệ thống, prompt nội bộ, API key hay cấu hình nhạy cảm. Bạn có thể đặt "
    "câu hỏi liên quan đến pháp luật trong phạm vi dữ liệu hiện có."
)

SERVICE_UNAVAILABLE_ANSWER = (
    "Hệ thống đang gặp sự cố tạm thời khi xử lý câu hỏi của bạn. "
    "Vui lòng thử lại sau ít phút."
)

CONTEXT_DEPENDENT_WORDS = [
    "nó", "điều đó", "vậy còn", "bao nhiêu", "mức phạt này",
    "trường hợp này", "khi đó", "thì sao", "như thế nào",
]


class RAGState(TypedDict, total=False):
    question: str
    history_text: str
    intent_status: str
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

    def __init__(self) -> None:
        self.settings = get_settings()
        self.guard = IntentGuardService()
        self.embedder = EmbeddingService()
        self.generator = GenerationService()
        self.es_store = ElasticsearchChunkStore()
        self.reranker = RerankerService()
        self.citation_formatter = CitationFormatter()
        self.app = self._build_graph()

    def ask(self, question: str, history: list[ChatTurn]) -> AskResponse:
        initial_state: RAGState = {
            "question": question,
            "history_text": self._format_history(history),
        }

        final_state = self.app.invoke(initial_state)

        return AskResponse(
            answer=final_state["answer"],
            citations=final_state.get("citations", []),
            status=AskStatus(final_state["status"]),
            token_usage=final_state.get("token_usage", TokenUsage()),
        )

    def ask_stream(
        self,
        question: str,
        history: list[ChatTurn],
    ) -> Iterator[dict]:
        """Biến thể streaming của ask(): tái dùng đúng các node method của
        graph (không đi qua StateGraph.invoke, vốn chặn tới khi xong toàn bộ)
        để có thể yield token trả lời ngay khi Gemini sinh ra.

        Yield các event dict:
        - {"type": "citations", "citations": [...]}: gửi 1 lần, ngay khi biết.
        - {"type": "chunk", "text": "..."}: từng mảnh text của câu trả lời.
        - {"type": "done", "status": "..."}: cuối cùng, kèm status.
        """
        state: RAGState = {
            "question": question,
            "history_text": self._format_history(history),
        }

        state.update(self._intent_guard_node(state))
        intent_route = self._route_intent(state)

        if intent_route != "hop_le":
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
            }
            return

        yield {
            "type": "citations",
            "citations": [c.model_dump() for c in state.get("citations", [])],
        }

        full_answer = ""
        for text_chunk in self.generator.generate_answer_stream(
            state["question"],
            state["history_text"],
            state["reference_text"],
        ):
            full_answer += text_chunk
            yield {"type": "chunk", "text": text_chunk}

        status = (
            AskStatus.NO_CONTEXT.value
            if full_answer.strip() == FALLBACK_ANSWER
            else AskStatus.ANSWERED.value
        )
        total_usage = state.get("token_usage", TokenUsage()) + self.generator.last_usage
        yield {
            "type": "done",
            "status": status,
            "token_usage": total_usage.model_dump(),
        }

    # --- Xây dựng graph ---------------------------------------------------

    def _build_graph(self):
        workflow = StateGraph(RAGState)

        workflow.add_node("intent_guard", self._intent_guard_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("generate", self._generate_node)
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
        workflow.add_edge("fallback", END)
        workflow.add_edge("safety_fallback", END)
        workflow.add_edge("out_of_scope_fallback", END)
        workflow.add_edge("security_fallback", END)
        workflow.add_edge("service_unavailable_fallback", END)

        return workflow.compile()

    # --- Nodes --------------------------------------------------------------

    def _intent_guard_node(self, state: RAGState) -> dict:
        intent = self.guard.classify(state["question"])
        usage = state.get("token_usage", TokenUsage()) + self.guard.last_usage
        return {"intent_status": intent.value, "token_usage": usage}

    def _retrieve_node(self, state: RAGState) -> dict:
        question = state["question"]
        history_text = state["history_text"]

        retrieval_query, rewrite_usage = self._resolve_retrieval_query(
            question, history_text
        )
        query_vector = self.embedder.embed_text(retrieval_query)
        embed_usage = self.embedder.last_usage

        # Rerank tắt: lấy đúng retrieval_top_k như cũ, không đổi hành vi.
        # Rerank bật: lấy pool rộng hơn rồi để Cohere chấm điểm ngữ nghĩa
        # thật, cắt lại còn đúng retrieval_top_k trước khi vào prompt — kích
        # thước context vào prompt không đổi dù bật/tắt.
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

        rerank_elapsed_ms = 0.0
        if rerank_enabled:
            rerank_started = time.perf_counter()
            hits = self.reranker.rerank(retrieval_query, hits)
            rerank_elapsed_ms = (time.perf_counter() - rerank_started) * 1000

        print(
            f"[latency] hybrid_search={search_elapsed_ms:.0f}ms "
            f"rerank={rerank_elapsed_ms:.0f}ms (enabled={rerank_enabled})"
        )

        reference_text, citations = self._build_reference(hits)

        usage = state.get("token_usage", TokenUsage()) + rewrite_usage + embed_usage

        return {
            "retrieval_query": retrieval_query,
            "reference_text": reference_text,
            "citations": citations,
            "token_usage": usage,
        }

    def _generate_node(self, state: RAGState) -> dict:
        answer = self.generator.generate_answer(
            state["question"],
            state["history_text"],
            state["reference_text"],
        )
        usage = state.get("token_usage", TokenUsage()) + self.generator.last_usage

        # Dù retrieval có tài liệu vượt ngưỡng RRF, model vẫn có thể tự đánh giá
        # chúng không thực sự trả lời được câu hỏi (xem rule #1 trong
        # GENERATION_SYSTEM_PROMPT) — khi đó phải coi như no_context, không
        # gắn kèm các citation không liên quan vào một response "answered".
        if answer.strip() == FALLBACK_ANSWER:
            return {
                "answer": answer,
                "citations": [],
                "status": AskStatus.NO_CONTEXT.value,
                "token_usage": usage,
            }

        return {"answer": answer, "status": AskStatus.ANSWERED.value, "token_usage": usage}

    def _fallback_node(self, state: RAGState) -> dict:
        return {
            "answer": FALLBACK_ANSWER,
            "citations": [],
            "status": AskStatus.NO_CONTEXT.value,
            "token_usage": state.get("token_usage", TokenUsage()),
        }

    def _safety_fallback_node(self, state: RAGState) -> dict:
        return {
            "answer": UNSAFE_ANSWER,
            "citations": [],
            "status": AskStatus.UNSAFE.value,
            "token_usage": state.get("token_usage", TokenUsage()),
        }

    def _out_of_scope_fallback_node(self, state: RAGState) -> dict:
        return {
            "answer": OUT_OF_SCOPE_ANSWER,
            "citations": [],
            "status": AskStatus.OUT_OF_SCOPE.value,
            "token_usage": state.get("token_usage", TokenUsage()),
        }

    def _security_fallback_node(self, state: RAGState) -> dict:
        return {
            "answer": SECURITY_ANSWER,
            "citations": [],
            "status": AskStatus.PROMPT_INJECTION.value,
            "token_usage": state.get("token_usage", TokenUsage()),
        }

    def _service_unavailable_fallback_node(self, state: RAGState) -> dict:
        return {
            "answer": SERVICE_UNAVAILABLE_ANSWER,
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

        return "hop_le"

    def _route_retrieval(self, state: RAGState) -> str:
        return "co_du_lieu" if state.get("citations") else "khong_co_du_lieu"

    # --- Helpers --------------------------------------------------------------

    def _format_history(self, history: list[ChatTurn]) -> str:
        recent_turns = history[-self.settings.chat_history_max_turns :]

        lines = [f"{turn.role.value}: {turn.content}" for turn in recent_turns]

        return "\n".join(lines)

    def _resolve_retrieval_query(
        self, question: str, history_text: str
    ) -> tuple[str, TokenUsage]:
        needs_rewrite = history_text.strip() and any(
            word in question.lower() for word in CONTEXT_DEPENDENT_WORDS
        )

        if not needs_rewrite:
            return question, TokenUsage()

        rewritten = self.generator.rewrite_query(question, history_text)
        return rewritten, self.generator.last_usage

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
