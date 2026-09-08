from typing import Iterator

from google import genai
from google.genai import types

from src.core.config import get_settings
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

# Hệ số quy đổi TOKEN -> TỪ cho tiếng Việt — dùng để dặn model trong prompt
# nên viết dài cỡ nào, vì model không có cách nào tự đếm token đang sinh ra
# theo thời gian thực (chỉ "cảm nhận" được số từ, không phải số token — xem
# _build_length_guidance). Dùng khoảng (không phải 1 số cố định) vì tỉ lệ
# token/từ thật dao động tuỳ nội dung (thuật ngữ pháp lý dài, số liệu, tên
# riêng có dấu...); Gemini tách token theo SentencePiece (âm tiết/mảnh từ),
# không theo từ hoàn chỉnh như tiếng Anh, nên 1 token thường < 1 từ.
TOKEN_TO_WORD_RATIO_LOW = 0.4
TOKEN_TO_WORD_RATIO_HIGH = 0.6


def _build_length_guidance(
    thinking_budget: int,
    max_output_tokens: int,
    prompt_guidance: str | None,
) -> str:
    """Sinh câu hướng dẫn độ dài + phong cách trả lời, chèn vào
    GENERATION_SYSTEM_PROMPT. Luôn có phần định lượng (quy đổi từ config
    token) — không tắt được, vì đây là thứ trực tiếp ngăn câu trả lời bị cắt
    cụt. `prompt_guidance` (admin tự viết, vd "Suy nghĩ đơn giản, đi thẳng
    vào trọng tâm") chỉ CỘNG THÊM, không bao giờ thay thế phần định lượng.

    maxOutputTokens là quỹ CHUNG cho cả thinking + câu trả lời — đã kiểm
    chứng bằng test gọi Gemini API thật (ép thinking_budget=2000 với
    max_output_tokens=60 ra response.text RỖNG HOÀN TOÀN), KHÔNG PHẢI 2 quỹ
    cộng dồn riêng biệt. Coi thinking dùng HẾT ngân sách được cấp (trường hợp
    xấu nhất) để tính ra phần CHẮC CHẮN còn lại cho câu trả lời, thay vì dặn
    model một con số lớn hơn thực tế nó có thể có.
    """
    answer_token_budget = max(max_output_tokens - thinking_budget, 1)
    words_low = max(round(answer_token_budget * TOKEN_TO_WORD_RATIO_LOW), 1)
    words_high = max(
        round(answer_token_budget * TOKEN_TO_WORD_RATIO_HIGH), words_low + 1
    )

    guidance = (
        f"Trả lời trong khoảng {words_low}-{words_high} từ, đủ ý, ưu tiên kết "
        "thúc trọn vẹn thay vì kể lan man."
    )
    if prompt_guidance and prompt_guidance.strip():
        guidance = f"{guidance} {prompt_guidance.strip()}"
    return guidance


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
    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = genai.Client(api_key=self.settings.gemini_api_key)
        # Usage của lệnh gọi Gemini gần nhất trên instance này — caller đọc
        # ngay sau khi gọi method tương ứng (single-threaded, không có race).
        self.last_usage = TokenUsage()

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
                model=self.settings.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(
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
        thinking_budget: int,
        max_output_tokens: int,
        prompt_guidance: str | None,
    ) -> str:
        return GENERATION_SYSTEM_PROMPT.format(
            language=language,
            no_context_marker=NO_CONTEXT_MARKER,
            length_guidance=_build_length_guidance(
                thinking_budget, max_output_tokens, prompt_guidance
            ),
        )

    def generate_answer(
        self,
        question: str,
        history_text: str,
        reference_text: str,
        language: str = "Vietnamese",
        thinking_budget: int = 1024,
        max_output_tokens: int = 2048,
        prompt_guidance: str | None = None,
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
                model=self.settings.generation_model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=self._build_generation_system_prompt(
                        language, thinking_budget, max_output_tokens, prompt_guidance
                    ),
                    temperature=self.settings.generation_temperature,
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=thinking_budget
                    ),
                    max_output_tokens=max_output_tokens,
                ),
            )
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
                model=self.settings.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(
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
                model=self.settings.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(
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
        thinking_budget: int = 1024,
        max_output_tokens: int = 2048,
        prompt_guidance: str | None = None,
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
                model=self.settings.generation_model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=self._build_generation_system_prompt(
                        language, thinking_budget, max_output_tokens, prompt_guidance
                    ),
                    temperature=self.settings.generation_temperature,
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=thinking_budget
                    ),
                    max_output_tokens=max_output_tokens,
                ),
            )
            # Gemini gửi usage_metadata TÍCH LŨY trên mỗi chunk (không phải
            # delta) — chunk cuối cùng có usage_metadata là số liệu đầy đủ.
            last_usage_metadata = None
            for chunk in stream:
                if chunk.usage_metadata is not None:
                    last_usage_metadata = chunk.usage_metadata
                if chunk.text:
                    yield chunk.text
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
                model=self.settings.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(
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
                model=self.settings.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(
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
                model=self.settings.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(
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
