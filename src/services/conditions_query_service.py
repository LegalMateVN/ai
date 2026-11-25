"""The search query for a condition about the PERSON a question is about
(age of criminal responsibility, retirement age, criminal or civil
capacity), for AskService's conditions search.

The main search query follows the act or benefit asked about, so the
article in the general part of a law that the conclusion turns on — e.g.
Điều 12 BLHS for "em trai tôi lấy trộm xe máy, có bị truy cứu không" —
rarely makes the top results. This is its own call to the lite model,
started alongside the intent guard: as a guard field it made the guard
rewrite its main query differently and lose articles it found before
(LegalMateVN/ai, branch feat/retrieval-general-conditions).
"""

import json

from google.genai import types

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider
from src.core.genai_client import build_genai_client
from src.prompts import load_prompt
from src.schemas.token_usage import TokenUsage, usage_from_response

CONDITIONS_QUERY_PROMPT = load_prompt("retrieval/conditions_query.md")
CONDITIONS_QUERY_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={"query": types.Schema(type=types.Type.STRING)},
    required=["query"],
)
# The last part of the conversation is enough to resolve a follow-up.
MAX_HISTORY_CHARS = 2000


class ConditionsQueryService:
    def __init__(self, provider: GeminiProvider | None = None) -> None:
        self.settings = get_settings()
        self.client = build_genai_client(provider or self.settings.default_gemini_provider)

    def write(self, question: str, history_text: str = "") -> tuple[str, TokenUsage]:
        """The query ("" when the question needs none) and the call's
        usage. Any failure means "": the conditions search is an extra,
        never something a turn waits on or fails for. Thread-safe (no
        state kept)."""
        history = (history_text or "").strip()[-MAX_HISTORY_CHARS:] or "(không có)"
        usage = TokenUsage()
        try:
            response = self.client.models.generate_content(
                model=self.settings.intent_guard_model,
                contents=f"[LỊCH SỬ HỘI THOẠI]\n{history}\n\n[CÂU HỎI HIỆN TẠI]\n{question}",
                config=types.GenerateContentConfig(
                    system_instruction=CONDITIONS_QUERY_PROMPT,
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=CONDITIONS_QUERY_SCHEMA,
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=self.settings.conditions_query_thinking_budget
                    ),
                    max_output_tokens=256,
                    http_options=types.HttpOptions(
                        timeout=int(self.settings.conditions_query_timeout_seconds * 1000)
                    ),
                ),
            )
            usage = usage_from_response(response.usage_metadata)
            data = json.loads(response.text or "")
            return " ".join(str(data.get("query") or "").split()), usage
        except Exception as exc:
            print(f"[conditions_query] no query: {exc}")
            return "", usage
