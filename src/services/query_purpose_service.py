"""What the user asks for, for AskService._is_case_query: "tra_tin" (news
of a case that is not theirs: the web query is built from what may leave,
event_query) or "xu_ly" (the law, or their own or their family's situation:
the query keeps its topic and no person's name).

Its own call to the lite model, made only once the web is searched (after
the intent guard, not alongside it): as a guard field it changed how the
guard gave names their roles (ai#68), as the conditions query once changed
its main query (conditions_query_service).

Any failure, or an answer that is neither, is "loi": AskService then builds
the query from what may leave, as for "tra_tin". "xu_ly" would not be the
safe side: there a name the guard did not list leaves with the topic.
"""

import json

from google.genai import types

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider
from src.core.genai_client import build_genai_client
from src.prompts import load_prompt
from src.schemas.token_usage import TokenUsage, usage_from_response

QUERY_PURPOSE_PROMPT = load_prompt("intent_guard/query_purpose.md")
QUERY_PURPOSES = ("tra_tin", "xu_ly")
QUERY_PURPOSE_FAILED = "loi"
QUERY_PURPOSE_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "query_purpose": types.Schema(type=types.Type.STRING, enum=list(QUERY_PURPOSES))
    },
    required=["query_purpose"],
)
MAX_HISTORY_CHARS = 2000


class QueryPurposeService:
    def __init__(self, provider: GeminiProvider | None = None) -> None:
        self.settings = get_settings()
        self.client = build_genai_client(provider or self.settings.default_gemini_provider)

    def classify(self, question: str, history_text: str = "") -> tuple[str, TokenUsage]:
        history = (history_text or "").strip()[-MAX_HISTORY_CHARS:] or "(không có)"
        usage = TokenUsage()
        try:
            response = self.client.models.generate_content(
                model=self.settings.intent_guard_model,
                contents=f"[LỊCH SỬ HỘI THOẠI]\n{history}\n\n[CÂU HỎI HIỆN TẠI]\n{question}",
                config=types.GenerateContentConfig(
                    system_instruction=QUERY_PURPOSE_PROMPT,
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=QUERY_PURPOSE_SCHEMA,
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=self.settings.query_purpose_thinking_budget
                    ),
                    max_output_tokens=64,
                    http_options=types.HttpOptions(
                        timeout=int(self.settings.query_purpose_timeout_seconds * 1000)
                    ),
                ),
            )
            usage = usage_from_response(response.usage_metadata)
            purpose = json.loads(response.text or "").get("query_purpose")
            if purpose in QUERY_PURPOSES:
                return purpose, usage
            print(f"[query_purpose] {QUERY_PURPOSE_FAILED}: answered {purpose!r}")
            return QUERY_PURPOSE_FAILED, usage
        except Exception as exc:
            print(f"[query_purpose] {QUERY_PURPOSE_FAILED}: {exc}")
            return QUERY_PURPOSE_FAILED, usage
