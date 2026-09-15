import json
import time
import unicodedata
from typing import NamedTuple

from google.genai import types

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider
from src.core.genai_client import build_genai_client
from src.prompts import load_prompt
from src.schemas.ask import AskIntent
from src.schemas.token_usage import TokenUsage, usage_from_response
from src.services.attachment_service import ResolvedAttachment, build_multimodal_contents

# Preview cho intent_guard chỉ cần đủ để nhận diện CHỦ ĐỀ file đính kèm, không
# cần đọc hết toàn văn (đó là việc của generate — xem GenerationService) —
# giữ prompt phân loại gọn, đỡ tốn token cho 1 bước chỉ cần quyết định
# LEGAL/UNSAFE/OUT_OF_SCOPE/PROMPT_INJECTION.
ATTACHMENT_PREVIEW_CHARS = 800


class IntentClassification(NamedTuple):
    intent: AskIntent
    # True khi intent=LEGAL và câu hỏi hiện tại chỉ yêu cầu trình bày lại câu
    # trả lời pháp lý ngay trước đó (đổi độ dài/ngôn ngữ/văn phong/trích dẫn),
    # không cần tra cứu tài liệu mới — xem AskService._reformat_node.
    is_reformat_only: bool
    # True khi intent=OUT_OF_SCOPE và câu hỏi hiện tại chỉ là lời chào hỏi/
    # xã giao (chào, cảm ơn, hỏi thăm...), không phải một chủ đề ngoài phạm
    # vi thật sự — dùng để trả lời thân thiện thay vì từ chối cứng nhắc, xem
    # AskService._out_of_scope_fallback_node. Luôn False ở nhánh rule-based
    # (_has_injection_keyword) và mọi trường hợp fail-closed.
    is_greeting: bool
    # Tên ngôn ngữ của câu hỏi hiện tại (vd "Vietnamese", "English") — dùng để
    # sinh câu trả lời + tiêu đề cuộc trò chuyện đúng ngôn ngữ người dùng gõ.
    # "" (chuỗi rỗng) là tín hiệu riêng "không xác định được" — chỉ xảy ra ở
    # nhánh rule-based (_has_injection_keyword, không gọi LLM). Nhánh
    # fail-closed (Gemini lỗi) mặc định "Vietnamese" ở field này — KHÔNG
    # dùng để chọn câu trả lời (AskService._service_unavailable_fallback_node
    # tự đoán ngôn ngữ câu hỏi bằng langdetect cục bộ, không đọc field này),
    # chỉ còn ảnh hưởng metadata "language" trả về kèm response.
    language: str
    # Bản dịch câu hỏi hiện tại sang tiếng Việt (giữ nguyên nếu đã là tiếng
    # Việt) — dùng để retrieval (embedding + BM25 + rewrite ngữ cảnh) luôn
    # chạy trên tiếng Việt bất kể người dùng hỏi bằng ngôn ngữ nào, vì kho
    # tài liệu luật toàn bộ là tiếng Việt.
    question_vi: str
    # Câu hỏi tiếng Việt ĐÃ GIẢI QUYẾT NGỮ CẢNH (đại từ/chỉ định mơ hồ tham
    # chiếu lượt trước đã được thay bằng nội dung cụ thể) — dùng làm
    # retrieval_query thay cho việc gọi riêng GenerationService.rewrite_query
    # (gộp 2 lệnh Gemini tuần tự thành 1, xem AskService._resolve_retrieval_query
    # và latency-optimization-notes.md mục #10). Y HỆT question_vi khi câu
    # hỏi không phụ thuộc ngữ cảnh trước đó (đa số trường hợp).
    retrieval_query_vi: str

# Chỉ giữ lại nhóm keyword này làm lớp chặn cứng độc lập với LLM: đây là câu
# hỏi cố tình nhắm vào chính bộ phân loại (system prompt/API key/jailbreak...),
# nên không thể chỉ dựa vào phán đoán của LLM để tự bảo vệ chính nó — một
# chuỗi so khớp không "suy luận" là lưới chặn không phụ thuộc việc LLM có bị
# đánh lừa hay không. LEGAL/UNSAFE không có rủi ro bị "tấn công" tương tự nên
# được bỏ khỏi rule-based, giao hẳn cho LLM (xem GUARD_PROMPT_TEMPLATE) để
# tránh chặn nhầm câu hỏi luật hợp lệ chỉ vì trùng từ khóa chủ đề (vd. "đánh
# người khác bị thương thì bị phạt thế nào" từng bị chặn nhầm vì chứa "đánh").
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
        # BUG cũ (commit 0778a8a, 2026-09-14): fallback về default_gemini_model
        # (model TRẢ LỜI, nặng hơn) thay vì intent_guard_model — trái với
        # đúng comment/ý đồ của chính commit đó và với AskService.__init__
        # (đã ngừng truyền `model` xuống đây từ commit này, với giả định guard
        # tự dùng intent_guard_model). Hệ quả: intent_guard trên thực tế vẫn
        # đang dùng model nặng cho mọi request kể từ commit đó, "2.8s -> 1.1s"
        # ghi trong latency-optimization-notes.md không phản ánh đúng những
        # gì đang chạy thật. Xác nhận qua git blame + gọi Gemini thật (model
        # trả về log là default_gemini_model, không phải intent_guard_model).
        self.model = model or self.settings.intent_guard_model
        self.last_usage = TokenUsage()

    def _model_selection_config(self) -> types.ModelSelectionConfig | None:
        """Xem GenerationService._model_selection_config — cùng cơ chế, tách
        riêng vì 2 class không share base class. BẮT BUỘC phải kèm tham số
        này khi self.model là Vertex AI Model Optimizer, thiếu là API lỗi.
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
    ) -> IntentClassification:
        self.last_usage = TokenUsage()

        if self._has_injection_keyword(question):
            # Chặn rule-based, không qua LLM -> không biết ngôn ngữ thật của
            # câu hỏi. "" (khác "Vietnamese") là tín hiệu "không xác định" —
            # AskService._security_fallback_node dùng nó để chọn thẳng bản
            # tiếng Anh viết sẵn thay vì coi như đã biết là tiếng Việt.
            return IntentClassification(
                intent=AskIntent.PROMPT_INJECTION,
                is_reformat_only=False,
                is_greeting=False,
                language="",
                question_vi=question,
                retrieval_query_vi=question,
            )

        return self._classify_with_llm(question, history_text, attachments)

    def _has_injection_keyword(self, question: str) -> bool:
        normalized = self._normalize(question)
        return any(keyword in normalized for keyword in INJECTION_KEYWORDS)

    def _normalize(self, text: str) -> str:
        text = text.lower()
        text = unicodedata.normalize("NFD", text)
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
        return text.replace("đ", "d")

    def _classify_with_llm(
        self,
        question: str,
        history_text: str,
        attachments: list[ResolvedAttachment] | None = None,
    ) -> IntentClassification:
        guard_prompt = GUARD_PROMPT_TEMPLATE.format(
            question=question,
            history_text=history_text.strip() or "(không có)",
        )
        # Gửi kèm preview nội dung đính kèm (ảnh gửi thẳng bytes, văn bản cắt
        # ngắn) để guard THẤY được đính kèm nói về gì trước khi phân loại —
        # thay vì chỉ biết "có file" mà không biết nó có thuộc phạm vi pháp lý
        # hay không (xem GUARD_PROMPT_TEMPLATE, mục LEGAL có nhắc phần này).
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
                        # Model bật thinking mặc định nếu bỏ trống
                        # thinking_config, và token suy luận ẩn cũng tính vào
                        # max_output_tokens — không giới hạn rõ ràng thì rủi ro
                        # JSON bị cắt giữa chừng (thinking ăn hết trần) ->
                        # json.loads() lỗi -> fail-closed nhầm câu hỏi hợp lệ
                        # thành SERVICE_UNAVAILABLE (đã xảy ra thật ở node
                        # khác cùng nhóm — xem generate_title). Đặt ngân sách
                        # NHỎ thay vì tắt hẳn (0): giữ được phần lợi ích suy
                        # luận cho các câu hỏi mập mờ (LEGAL vs OUT_OF_SCOPE),
                        # nhưng đủ nhỏ so với intent_guard_max_output_tokens
                        # để không đe doạ JSON.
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
                is_greeting = bool(data.get("is_greeting", False))
                language = str(data.get("language") or "Vietnamese")
                question_vi = str(data.get("question_vi") or question)
                # Mặc định về question_vi nếu model bỏ trống field mới này
                # (vd chưa nâng cấp prompt, hoặc model lỡ quên) — an toàn vì
                # question_vi vốn đã là 1 retrieval_query hợp lệ (chỉ thiếu
                # phần giải quyết ngữ cảnh), không phải giá trị rỗng/hỏng.
                retrieval_query_vi = str(
                    data.get("retrieval_query_vi") or question_vi
                )

                try:
                    intent = AskIntent(label)
                except ValueError:
                    return IntentClassification(
                        intent=AskIntent.OUT_OF_SCOPE,
                        is_reformat_only=False,
                        is_greeting=is_greeting,
                        language=language,
                        question_vi=question_vi,
                        retrieval_query_vi=retrieval_query_vi,
                    )

                return IntentClassification(
                    intent=intent,
                    is_reformat_only=is_reformat_only if intent == AskIntent.LEGAL else False,
                    is_greeting=is_greeting if intent == AskIntent.OUT_OF_SCOPE else False,
                    language=language,
                    question_vi=question_vi,
                    retrieval_query_vi=retrieval_query_vi,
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

                # Fail closed: guard mất khả năng phân loại (hết quota, mất
                # mạng, Gemini lỗi...) nên không còn cách phân biệt câu hỏi
                # hợp lệ với unsafe/prompt injection tinh vi — chặn thay vì
                # mặc định LEGAL. Dùng SERVICE_UNAVAILABLE (không phải
                # OUT_OF_SCOPE) vì đây là lỗi hệ thống, không phải câu hỏi
                # thật sự nằm ngoài phạm vi — để trả đúng thông báo cho người dùng.
                print(
                    f"[intent_guard] Gemini classify unavailable after "
                    f"{attempt} attempt(s), failing closed (SERVICE_UNAVAILABLE): {exc}"
                )
                # Gemini vừa lỗi/hết quota ngay lệnh gọi này -> không có ngôn
                # ngữ đáng tin cậy, và gọi thêm lệnh dịch cũng sẽ lỗi tương tự
                # nên giữ Vietnamese thay vì cố phát hiện thêm.
                return IntentClassification(
                    intent=AskIntent.SERVICE_UNAVAILABLE,
                    is_reformat_only=False,
                    is_greeting=False,
                    language="Vietnamese",
                    question_vi=question,
                    retrieval_query_vi=question,
                )

        return IntentClassification(
            intent=AskIntent.SERVICE_UNAVAILABLE,
            is_reformat_only=False,
            is_greeting=False,
            language="Vietnamese",
            question_vi=question,
            retrieval_query_vi=question,
        )
