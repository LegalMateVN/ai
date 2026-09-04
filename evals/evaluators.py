"""3 evaluator cho LangSmith eval của AskService — xem evals/run_eval.py và
evals/dataset.py.

status_matches_expected và citations_are_grounded là code thuần, không gọi
LLM. answer_addresses_question dùng chính Gemini (client google.genai có
sẵn trong codebase, KHÔNG qua LangChain — nhất quán với generation_service.py)
để chấm nội dung câu trả lời so với tóm tắt đáp án đúng.
"""

from google import genai
from google.genai import types

from src.core.config import get_settings

_JUDGE_PROMPT = """
Bạn là người chấm điểm chất lượng câu trả lời pháp lý. So sánh CÂU TRẢ LỜI
THỰC TẾ với TÓM TẮT ĐÁP ÁN ĐÚNG bên dưới, chỉ xét nội dung pháp lý cốt lõi,
không xét văn phong hay độ dài. Trả lời ĐÚNG 1 từ, không giải thích gì thêm:
"dat" nếu câu trả lời thực tế truyền tải đúng nội dung cốt lõi của tóm tắt
đáp án đúng, "khong" nếu thiếu sót hoặc sai nội dung đó.

[TÓM TẮT ĐÁP ÁN ĐÚNG]
{expected_summary}

[CÂU TRẢ LỜI THỰC TẾ]
{actual_answer}
""".strip()


def status_matches_expected(outputs: dict, reference_outputs: dict) -> dict:
    """Rẽ nhánh đúng: status trả về có khớp status kỳ vọng không (answered/
    no_context/out_of_scope/unsafe/prompt_injection) — so khớp trực tiếp,
    không cần LLM chấm.
    """
    is_correct = outputs.get("status") == reference_outputs.get("expected_status")
    return {"key": "status_matches_expected", "score": is_correct}


def citations_are_grounded(outputs: dict, reference_outputs: dict) -> dict:
    """Trích dẫn đúng nguồn: nếu kỳ vọng có 1 điều luật cụ thể, câu trả lời
    phải trích đúng điều đó; nếu không kỳ vọng trích dẫn nào (fallback/an
    toàn/ngoài phạm vi/không đủ dữ liệu), câu trả lời không được tự bịa ra
    citation nào.
    """
    citations = outputs.get("citations") or []
    expected_article = reference_outputs.get("expected_article")

    if expected_article is None:
        is_correct = len(citations) == 0
    else:
        is_correct = any(c.get("article") == expected_article for c in citations)

    return {"key": "citations_are_grounded", "score": is_correct}


def answer_addresses_question(outputs: dict, reference_outputs: dict) -> dict:
    """LLM-as-judge: chỉ áp dụng case có expected_answer_summary (câu hỏi hợp
    lệ, kỳ vọng trả lời được nội dung cụ thể) — score=None (không áp dụng)
    cho các case fallback/an toàn/ngoài phạm vi, tránh làm nhiễu điểm trung
    bình của tiêu chí này.
    """
    expected_summary = reference_outputs.get("expected_answer_summary")
    if not expected_summary:
        return {"key": "answer_addresses_question", "score": None}

    settings = get_settings()
    prompt = _JUDGE_PROMPT.format(
        expected_summary=expected_summary,
        actual_answer=outputs.get("answer", ""),
    )

    try:
        client = genai.Client(api_key=settings.gemini_api_key)
        response = client.models.generate_content(
            model=settings.generation_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0),
        )
        verdict = response.text.strip().lower()
        return {"key": "answer_addresses_question", "score": verdict.startswith("dat")}
    except Exception as exc:
        # Lỗi khi CHẤM (không phải lỗi hệ thống đang test) không được phép
        # làm hỏng cả đợt eval — trả None kèm lý do để soát lại thủ công.
        return {
            "key": "answer_addresses_question",
            "score": None,
            "comment": f"Lỗi khi chấm bằng LLM: {exc}",
        }
