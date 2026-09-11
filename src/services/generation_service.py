from typing import Iterator

from google.genai import types

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider
from src.core.genai_client import build_genai_client
from src.prompts import load_prompt, load_prompt_dir
from src.schemas.token_usage import TokenUsage, usage_from_response
from src.services.attachment_service import (
    ResolvedAttachment,
    build_multimodal_contents,
)
from src.services.language_detection import detect_language_offline

FALLBACK_ANSWER = load_prompt("messages/fallback_answer.md")

# Xảy ra đúng lúc gọi Gemini lỗi (mạng/quota/timeout...) nên KHÔNG thể gọi
# thêm Gemini để dịch câu báo lỗi này (sẽ lỗi tiếp) — bản dịch tĩnh viết sẵn
# theo mã ISO 639-1 + đoán ngôn ngữ câu hỏi bằng langdetect cục bộ (xem
# _pick_generation_error_answer), cùng cơ chế với
# AskService._service_unavailable_fallback_node/_security_fallback_node.
GENERATION_ERROR_ANSWER_TRANSLATIONS: dict[str, str] = load_prompt_dir(
    "messages/generation_error_translations"
)
# Hằng số gốc — giữ lại để AskService._is_generation_error nhận diện sentinel
# này trong lịch sử hội thoại cũ (lưu trước khi có bản dịch đa ngôn ngữ) và
# làm giá trị fallback khi không đoán được ngôn ngữ.
GENERATION_ERROR_ANSWER = GENERATION_ERROR_ANSWER_TRANSLATIONS["en"]

# Model luôn mở đầu bằng đúng mã này (không dịch, không thêm gì trước nó) khi
# rơi vào trường hợp "không có dữ liệu liên quan" — code chỉ cần kiểm tra
# tiền tố này, không quan tâm câu sau nó viết bằng ngôn ngữ gì. Trước đây
# code so khớp NGUYÊN VĂN cả câu tiếng Việt cố định, nên hỏng ngay khi câu
# trả lời cần viết bằng ngôn ngữ khác (model dịch luôn cả câu đó) — dùng 1
# mã cố định, ngôn ngữ nào cũng giữ nguyên được, giải quyết tận gốc, và còn
# an toàn cho streaming (phát hiện được ngay từ đầu, trước khi hiện chữ nào
# ra cho người dùng — xem AskService.ask_stream).
NO_CONTEXT_MARKER = "<<NO_CONTEXT>>"

# TỪNG quy đổi ngược từ (max_output_tokens - thinking_budget) — bỏ từ khi đổi
# sang thinking_budget=-1 (AUTOMATIC, để Gemini tự quyết định suy nghĩ bao
# nhiêu, không ép trần riêng cho thinking nữa — xem generate_answer). Lý do:
# đã benchmark thật, thinking_budget=-1 khiến model có thể dùng tới 95%+
# max_output_tokens cho suy nghĩ với câu hỏi khó, làm công thức trừ ra số âm/
# vô nghĩa. NestJS giờ gửi thẳng `target_words` (đã gắn cứng theo preset độ
# dài admin chọn — xem ThinkingLevel.targetWords bên backend), không cần quy
# đổi từ token nữa.
#
# Cũng đã benchmark: chỉ dẫn số từ CỤ THỂ (không phải chỉ dẫn định tính như
# "ngắn gọn") thực sự điều khiển được độ dài câu trả lời cuối, kể cả khi
# thinking không bị ép trần — model bám đúng hướng target (lệch ~20-30% dư,
# luôn hoàn chỉnh, không bị cắt) MIỄN LÀ max_output_tokens đủ rộng (xem
# ThinkingLevel.maxOutputTokens, đã nâng sàn lên >= 4096 cho mọi mức).
def _depth_guidance_for_words(target_words: int) -> str:
    """Câu hướng dẫn ĐỘ SÂU phân tích, chọn tự động theo target_words — nội
    dung y hệt promptGuidance dev đã viết tay tốt sẵn cho low/medium/high
    trước đây (xem lịch sử migration ThinkingLevels), nhưng giờ suy ra TỰ
    ĐỘNG từ 1 số nguyên (targetWords) thay vì admin gõ tay — không mở lại rủi
    ro tiêm prompt qua text tự do. Cùng mục đích với STYLE_PROMPT_FRAGMENTS
    (enum cố định) nhưng khác trục: style là VĂN PHONG, đây là ĐỘ SÂU phân
    tích — 2 trục cộng dồn, không thay thế nhau.

    Ngưỡng 200/600 GIỮ NGUYÊN như bản gốc (khớp đúng 3 mức seed sẵn cũ:
    150/300/1200 từ) — không đụng vào 2 nhánh đầu vì đã benchmark thật từ
    trước. Chỉ thêm 1 ngưỡng mới 900 (xem preset "Chuyên sâu" —
    frontend/app/admin/(protected)/thinking-levels/page.tsx) để tách nó khỏi
    nhánh cuối (>600, trước đây dùng chung cho cả 900 lẫn 1200) — mục tiêu
    giảm mức độ "đối chiếu toàn diện" yêu cầu ở 900 từ so với 1200, qua đó hạ
    bớt lượng thinking tự động Gemini dùng (đã benchmark thật: câu hỏi 1200
    từ từng ghi nhận thinking ăn 15728/16384 token — 96% trần cũ, gây đứt
    đoạn câu trả lời mức "Cao"/1200 — xem finish_reason=MAX_TOKENS trong log
    thực tế). Mức nào admin tự thêm ngoài 5 preset chuẩn vẫn tự rơi đúng 1
    trong 4 nhóm theo target_words của nó, không cần cấu hình thêm.
    """
    if target_words <= 200:
        return (
            "Suy nghĩ đơn giản, đi thẳng vào trọng tâm — nêu ngay quy định "
            "pháp luật áp dụng và kết luận, không cần liệt kê ngoại lệ hiếm "
            "gặp hay phân tích nhiều tình huống phụ."
        )
    if target_words <= 600:
        return (
            "Cân bằng giữa ngắn gọn và đầy đủ căn cứ — giải thích rõ điều "
            "khoản áp dụng và lý do, có thể nêu thêm 1-2 ngoại lệ quan trọng "
            "nếu liên quan trực tiếp đến câu hỏi, không cần đi sâu mọi "
            "trường hợp hiếm gặp."
        )
    if target_words <= 900:
        return (
            "Phân tích khá đầy đủ, tập trung vào các điều khoản áp dụng "
            "trực tiếp — có thể đối chiếu thêm 1-2 điều khoản liên quan "
            "hoặc ngoại lệ quan trọng nếu thực sự cần thiết cho câu hỏi, "
            "giải thích ngắn gọn lập luận dẫn tới kết luận, KHÔNG cần rà "
            "soát toàn diện mọi điều khoản liên quan hay mọi trường hợp đặc "
            "biệt hiếm gặp."
        )
    return (
        "Phân tích sâu, đầy đủ nhiều khía cạnh — đối chiếu các điều khoản "
        "liên quan nếu có, nêu rõ ngoại lệ hoặc trường hợp đặc biệt, giải "
        "thích lập luận pháp lý dẫn tới kết luận thay vì chỉ nêu kết quả."
    )


def _build_length_guidance(target_words: int, style_key: str | None) -> str:
    """Sinh câu hướng dẫn độ dài + độ sâu phân tích + phong cách trả lời,
    chèn vào GENERATION_SYSTEM_PROMPT. Luôn có phần định lượng (target_words,
    dev/admin set sẵn theo preset độ dài) và phần độ sâu (tự suy ra từ cùng
    target_words, xem _depth_guidance_for_words) — không tắt được. `style_key`
    (enum cố định, KHÔNG phải text tự do — xem STYLE_PROMPT_FRAGMENTS) chỉ
    CỘNG THÊM, không bao giờ thay thế 2 phần trên.
    """
    words_low = max(round(target_words * 0.8), 1)
    words_high = max(round(target_words * 1.3), words_low + 1)

    guidance = (
        f"Trả lời trong khoảng {words_low}-{words_high} từ, đủ ý, ưu tiên kết "
        f"thúc trọn vẹn thay vì kể lan man. {_depth_guidance_for_words(target_words)}"
    )
    style_fragment = STYLE_PROMPT_FRAGMENTS.get(style_key or "neutral", "")
    if style_fragment:
        guidance = f"{guidance} {style_fragment}"
    return guidance


# Phong cách trả lời — ENUM CỐ ĐỊNH do dev viết (không phải text tự do từ
# admin) để tránh rủi ro tiêm prompt qua field này (xem thảo luận đổi
# promptGuidance free-text -> enum). "neutral" cố tình để rỗng — không thêm
# gì ngoài phần định lượng ở trên.
STYLE_PROMPT_FRAGMENTS: dict[str, str] = {
    "neutral": "",
    "formal": (
        "Dùng văn phong trang trọng, chuẩn mực, đúng thuật ngữ pháp lý — "
        "phù hợp văn bản hành chính."
    ),
    "friendly": (
        "Dùng văn phong gần gũi, dễ hiểu — giải thích thuật ngữ pháp lý bằng "
        "ngôn ngữ đời thường khi có thể, vẫn giữ chính xác về nội dung."
    ),
}


GENERATION_SYSTEM_PROMPT = load_prompt("generation/system.md")

# Dịch nhanh 1 câu cố định (không phải do model tự sinh ra trong lúc trả lời
# chính) sang ngôn ngữ đã phát hiện — dùng cho các fallback trả thẳng bằng
# Python, không đi qua GENERATION_SYSTEM_PROMPT (an toàn/ngoài phạm vi/không
# có citation nào). Không có "mã đánh dấu" nào ở đây vì đây không phải câu
# model tự quyết định sinh ra, không cần code nhận diện lại nó.
TRANSLATE_FIXED_ANSWER_PROMPT_TEMPLATE = load_prompt(
    "generation/translate_fixed_answer.md"
)

REWRITE_PROMPT_TEMPLATE = load_prompt("generation/rewrite_query.md")

ANSWER_PROMPT_TEMPLATE = load_prompt("generation/answer.md")

TITLE_PROMPT_TEMPLATE = load_prompt("generation/title.md")

# Dùng khi người dùng chỉ yêu cầu trình bày lại câu trả lời pháp lý NGAY
# TRƯỚC ĐÓ (đổi độ dài/ngôn ngữ/văn phong/có trích nguồn hay không) — không
# tra cứu tài liệu mới, chỉ biến đổi đúng nội dung đã có sẵn trong lịch sử.
REFORMAT_PROMPT_TEMPLATE = load_prompt("generation/reformat.md")


class GenerationService:
    def __init__(
        self,
        provider: GeminiProvider | None = None,
        model: str | None = None,
    ) -> None:
        self.settings = get_settings()
        self.client = build_genai_client(
            self.settings, provider or self.settings.default_gemini_provider
        )
        # Model dùng cho MỌI lệnh gọi Gemini của instance này (generate_answer,
        # rewrite_query, generate_title...) — admin chọn riêng theo từng
        # provider (xem GeminiProviderSettings.aiStudioModel/vertexAiModel
        # bên NestJS), gửi kèm mỗi request, không cần redeploy để đổi model.
        self.model = model or self.settings.default_gemini_model
        # Usage của lệnh gọi Gemini gần nhất trên instance này — caller đọc
        # ngay sau khi gọi method tương ứng (single-threaded, không có race).
        self.last_usage = TokenUsage()

    def _log_finish_reason(self, node: str, candidates) -> None:
        """Ghi lại lý do Gemini dừng sinh chữ (finish_reason) cho node — CHỈ
        quan sát (print), không đổi hành vi/lưu DB. Dùng để phân biệt câu trả
        lời bị cắt vì hết max_output_tokens (finish_reason=MAX_TOKENS) với các
        lý do khác (SAFETY, RECITATION, model tự dừng=STOP...) — token_usage
        hiện có không phân biệt được các trường hợp này (vd đã thấy thật: câu
        trả lời mức Thấp bị cắt dù answer_tokens còn cách xa trần).
        """
        try:
            finish_reason = candidates[0].finish_reason
        except (IndexError, TypeError, AttributeError):
            finish_reason = None
        print(f"[{node}] finish_reason={finish_reason}")

    def _log_model_version(self, node: str, model_version: str | None) -> None:
        """Ghi lại model THẬT SỰ đã trả lời (response.model_version) — CHỈ
        quan sát (print). Bình thường trùng với self.model (tên cố định admin
        chọn), nhưng khi self.model là Vertex AI Model Optimizer (endpoint tự
        chọn model theo từng câu hỏi, xem _model_selection_config) thì đây là
        CÁCH DUY NHẤT biết được model nào thực sự được dùng cho câu hỏi đó.
        """
        print(f"[{node}] model={self.model} model_version={model_version}")

    def _model_selection_config(self) -> types.ModelSelectionConfig | None:
        """Chỉ áp dụng khi self.model là Vertex AI Model Optimizer — endpoint
        đặc biệt (model id bắt đầu "model-optimizer", vd
        "model-optimizer-exp-04-09") tự chọn model Gemini phù hợp nhất
        (Pro/Flash...) cho TỪNG câu hỏi thay vì dùng 1 model cố định — xem
        admin chọn "Tự động" cho Vertex AI ở trang Quản lý AI
        (GeminiProviderSettings.vertexAiModel). BẮT BUỘC phải kèm tham số
        này trong MỌI request dùng model-optimizer (thiếu thì API lỗi) —
        None cho mọi model cố định bình thường, vô hại vì field này mặc định
        None trong GenerateContentConfig.

        Google hiện chỉ hỗ trợ Model Optimizer qua Vertex AI, không có trên
        AI Studio — FE chỉ hiện lựa chọn "Tự động" trong dropdown của thẻ
        Vertex AI, không hiện ở AI Studio.
        """
        if not self.model.startswith("model-optimizer"):
            return None
        return types.ModelSelectionConfig(
            feature_selection_preference=types.FeatureSelectionPreference.BALANCED
        )

    def _pick_generation_error_answer(self, question: str) -> str:
        detected = detect_language_offline(question)
        return GENERATION_ERROR_ANSWER_TRANSLATIONS.get(
            detected, GENERATION_ERROR_ANSWER
        )

    def rewrite_query(self, question: str, history_text: str) -> str:
        self.last_usage = TokenUsage()
        prompt = REWRITE_PROMPT_TEMPLATE.format(
            history_text=history_text,
            question=question,
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    # Tắt hẳn thinking (không phải chỉ giới hạn ngân sách) —
                    # model có "thinking" BẬT MẶC ĐỊNH nếu bỏ trống
                    # thinking_config, và token suy luận ẩn cũng tính vào
                    # max_output_tokens. Việc viết lại câu hỏi không cần suy
                    # luận nhiều bước, để mặc định sẽ ăn hết trần vừa thêm ở
                    # trên trước khi kịp sinh chữ hiển thị (từng gây bug thật:
                    # title bị cắt còn đúng 1 từ, xem generate_title).
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=self.settings.rewrite_max_output_tokens,
                ),
            )
            self.last_usage = usage_from_response(response.usage_metadata)
            rewritten = response.text.strip()
            return rewritten or question
        except Exception as exc:
            print(f"Lỗi rewrite câu hỏi: {exc}")
            return question

    def _build_generation_system_prompt(
        self,
        language: str,
        target_words: int,
        style_key: str | None,
    ) -> str:
        return GENERATION_SYSTEM_PROMPT.format(
            language=language,
            no_context_marker=NO_CONTEXT_MARKER,
            length_guidance=_build_length_guidance(target_words, style_key),
        )

    def generate_answer(
        self,
        question: str,
        history_text: str,
        reference_text: str,
        language: str = "Vietnamese",
        target_words: int = 300,
        max_output_tokens: int = 2048,
        style_key: str | None = None,
        attachments: list[ResolvedAttachment] | None = None,
    ) -> str:
        self.last_usage = TokenUsage()
        prompt = ANSWER_PROMPT_TEMPLATE.format(
            history_text=history_text,
            reference_text=reference_text,
            question=question,
        )
        contents = build_multimodal_contents(prompt, attachments)

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    system_instruction=self._build_generation_system_prompt(
                        language, target_words, style_key
                    ),
                    temperature=self.settings.generation_temperature,
                    # AUTOMATIC — không ép trần riêng cho thinking nữa, xem
                    # comment ở _build_length_guidance. max_output_tokens vẫn
                    # là trần AN TOÀN duy nhất, phải đủ rộng (>= 4096, xem
                    # ThinkingLevel bên backend) để không bị cắt cụt.
                    thinking_config=types.ThinkingConfig(thinking_budget=-1),
                    max_output_tokens=max_output_tokens,
                ),
            )
            self._log_finish_reason("generate_answer", response.candidates)
            self._log_model_version("generate_answer", response.model_version)
            self.last_usage = usage_from_response(response.usage_metadata)
            return response.text
        except Exception as exc:
            print(f"Lỗi generate answer: {exc}")
            return self._pick_generation_error_answer(question)

    def translate_fixed_answer(self, text: str, language: str) -> str:
        """Dịch 1 câu fallback cố định (an toàn/ngoài phạm vi/không có dữ
        liệu) sang ngôn ngữ đã phát hiện được từ câu hỏi. Bỏ qua, trả về y
        nguyên nếu ngôn ngữ đích đã là tiếng Việt — đỡ tốn 1 lệnh gọi Gemini
        cho phần lớn lưu lượng thực tế (đa số câu hỏi vẫn bằng tiếng Việt).
        """
        if language.strip().lower() in ("vietnamese", "tiếng việt", "vi"):
            # Phải reset last_usage dù không gọi Gemini — nếu không, caller
            # đọc last_usage ngay sau lời gọi này sẽ nhặt nhầm usage của lần
            # gọi Gemini TRƯỚC ĐÓ (không liên quan) trên cùng instance, cộng
            # hai lần vào tổng token_usage của request.
            self.last_usage = TokenUsage()
            return text

        self.last_usage = TokenUsage()
        prompt = TRANSLATE_FIXED_ANSWER_PROMPT_TEMPLATE.format(
            language=language, text=text
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    temperature=0,
                    # Tắt thinking — xem comment ở rewrite_query, dịch 1 câu
                    # cố định không cần suy luận, để mặc định sẽ ăn hết trần.
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=self.settings.translate_fixed_answer_max_output_tokens,
                ),
            )
            self.last_usage = usage_from_response(response.usage_metadata)
            translated = response.text.strip()
            return translated or text
        except Exception as exc:
            print(f"Lỗi dịch câu fallback: {exc}")
            return text

    def generate_title(
        self, question: str, answer: str, language: str = "Vietnamese"
    ) -> str:
        self.last_usage = TokenUsage()
        prompt = TITLE_PROMPT_TEMPLATE.format(
            question=question, answer=answer, language=language
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    temperature=0.3,
                    # Tắt thinking — xem comment ở rewrite_query. Đặt tiêu đề
                    # 6 từ không cần suy luận; đây chính là node từng bị bug
                    # thật: "Nhiệm" (cắt còn 1 từ) vì thinking ăn hết 64 token
                    # trần trước khi tắt thinking.
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=self.settings.title_max_output_tokens,
                ),
            )
            self.last_usage = usage_from_response(response.usage_metadata)
            title = response.text.strip().strip('"').strip("'").strip()
            return title or question[:60]
        except Exception as exc:
            print(f"Lỗi generate title: {exc}")
            return question[:60]

    def generate_answer_stream(
        self,
        question: str,
        history_text: str,
        reference_text: str,
        language: str = "Vietnamese",
        target_words: int = 300,
        max_output_tokens: int = 2048,
        style_key: str | None = None,
        attachments: list[ResolvedAttachment] | None = None,
    ) -> Iterator[str]:
        self.last_usage = TokenUsage()
        prompt = ANSWER_PROMPT_TEMPLATE.format(
            history_text=history_text,
            reference_text=reference_text,
            question=question,
        )
        contents = build_multimodal_contents(prompt, attachments)

        try:
            stream = self.client.models.generate_content_stream(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    system_instruction=self._build_generation_system_prompt(
                        language, target_words, style_key
                    ),
                    temperature=self.settings.generation_temperature,
                    # AUTOMATIC — xem comment ở generate_answer.
                    thinking_config=types.ThinkingConfig(thinking_budget=-1),
                    max_output_tokens=max_output_tokens,
                ),
            )
            # Gemini gửi usage_metadata TÍCH LŨY trên mỗi chunk (không phải
            # delta) — chunk cuối cùng có usage_metadata là số liệu đầy đủ.
            # finish_reason/model_version tương tự — chỉ chunk cuối mới có
            # giá trị thật (model_version đặc biệt quan trọng khi self.model
            # là Vertex AI Model Optimizer — xem _model_selection_config).
            last_usage_metadata = None
            last_candidates = None
            last_model_version = None
            for chunk in stream:
                if chunk.usage_metadata is not None:
                    last_usage_metadata = chunk.usage_metadata
                if chunk.candidates:
                    last_candidates = chunk.candidates
                if chunk.model_version:
                    last_model_version = chunk.model_version
                if chunk.text:
                    yield chunk.text
            self._log_finish_reason("generate_answer_stream", last_candidates)
            self._log_model_version("generate_answer_stream", last_model_version)
            self.last_usage = usage_from_response(last_usage_metadata)
        except Exception as exc:
            print(f"Lỗi generate answer stream: {exc}")
            yield self._pick_generation_error_answer(question)

    def generate_title_stream(
        self, question: str, answer: str, language: str = "Vietnamese"
    ) -> Iterator[str]:
        self.last_usage = TokenUsage()
        prompt = TITLE_PROMPT_TEMPLATE.format(
            question=question, answer=answer, language=language
        )

        try:
            stream = self.client.models.generate_content_stream(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    temperature=0.3,
                    # Tắt thinking — xem comment ở rewrite_query/generate_title.
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=self.settings.title_max_output_tokens,
                ),
            )
            has_output = False
            last_usage_metadata = None
            for chunk in stream:
                if chunk.usage_metadata is not None:
                    last_usage_metadata = chunk.usage_metadata
                if chunk.text:
                    has_output = True
                    yield chunk.text
            self.last_usage = usage_from_response(last_usage_metadata)
            if not has_output:
                yield question[:60]
        except Exception as exc:
            print(f"Lỗi generate title stream: {exc}")
            yield question[:60]

    def reformat_answer(self, question: str, previous_answer: str) -> str:
        self.last_usage = TokenUsage()
        prompt = REFORMAT_PROMPT_TEMPLATE.format(
            question=question, previous_answer=previous_answer
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    temperature=self.settings.generation_temperature,
                    # Tắt thinking — xem comment ở rewrite_query. Reformat chỉ
                    # biến đổi câu trả lời có sẵn (đổi độ dài/ngôn ngữ/văn
                    # phong), không cần suy luận pháp lý mới.
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=self.settings.reformat_max_output_tokens,
                ),
            )
            self.last_usage = usage_from_response(response.usage_metadata)
            return response.text
        except Exception as exc:
            print(f"Lỗi reformat answer: {exc}")
            return self._pick_generation_error_answer(question)

    def reformat_answer_stream(
        self, question: str, previous_answer: str
    ) -> Iterator[str]:
        self.last_usage = TokenUsage()
        prompt = REFORMAT_PROMPT_TEMPLATE.format(
            question=question, previous_answer=previous_answer
        )

        try:
            stream = self.client.models.generate_content_stream(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    model_selection_config=self._model_selection_config(),
                    temperature=self.settings.generation_temperature,
                    # Tắt thinking — xem comment ở reformat_answer.
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    max_output_tokens=self.settings.reformat_max_output_tokens,
                ),
            )
            last_usage_metadata = None
            for chunk in stream:
                if chunk.usage_metadata is not None:
                    last_usage_metadata = chunk.usage_metadata
                if chunk.text:
                    yield chunk.text
            self.last_usage = usage_from_response(last_usage_metadata)
        except Exception as exc:
            print(f"Lỗi reformat answer stream: {exc}")
            yield self._pick_generation_error_answer(question)
