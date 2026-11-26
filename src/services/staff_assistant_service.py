from datetime import datetime, timezone
from typing import Any, NamedTuple

import httpx
from google.genai import types

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider
from src.core.genai_client import build_genai_client
from src.prompts import load_prompt
from src.schemas.ask import AskLink, AskStatus
from src.schemas.token_usage import TokenUsage, usage_from_response
from src.services.generation_service import (
    GENERATION_ERROR_ANSWER,
    GENERATION_ERROR_ANSWER_TRANSLATIONS,
)
from src.services.language_detection import detect_language_offline
from src.services.lawyer_assistant_service import _vietnam_now_text
from src.services.staff_admin_tools import ADMIN_TOOLS, admin_tool_declarations
from src.services.staff_data_client import StaffDataClient

LAWYER_SYSTEM_PROMPT = load_prompt("staff_assistant/lawyer_system.md")
ADMIN_SYSTEM_PROMPT = load_prompt("staff_assistant/admin_system.md")

# The current time goes in the user turn, not the system prompt, as in
# LawyerAssistantService: the system prompt (and the tool declarations)
# stay byte-for-byte the same across requests so Gemini's implicit cache
# can reuse them.
USER_PROMPT_TEMPLATE = """[BÂY GIỜ LÀ]
{now}

[LỊCH SỬ HỘI THOẠI]
{history_text}

[CÂU HỎI HIỆN TẠI]
{question}"""

# At most this many "Xem chi tiết" cards under one answer (the backend keeps
# the same cap).
MAX_LINKS = 4

DATE_PARAM = {"type": "string", "description": "Ngày YYYY-MM-DD (giờ Việt Nam)"}
RANGE_PROPERTIES = {
    "from": {**DATE_PARAM, "description": "Ngày đầu, YYYY-MM-DD, tính cả ngày này"},
    "to": {**DATE_PARAM, "description": "Ngày cuối, YYYY-MM-DD, tính cả ngày này"},
}

# Mirrors fe-be's ConsultationStatus.
CONSULTATION_STATUSES = [
    "requested",
    "confirmed",
    "in_progress",
    "awaiting_summary",
    "rejected",
    "expired",
    "cancelled",
    "completed",
    "disputed",
]

# Each tool: the route it reads, how its arguments become query parameters,
# and the portal page an answer built on it links to.
TOOLS: dict[str, dict[str, Any]] = {
    "get_my_schedule": {
        "path": "/consultations",
        "params": {"from": "from", "to": "to", "status": "status", "limit": "limit"},
        "page": ("Lịch hẹn", "Consultations", "/lawyer/consultations"),
    },
    "get_my_pending": {
        "path": "/pending",
        "params": {},
        "page": ("Lịch hẹn", "Consultations", "/lawyer/consultations"),
    },
    "get_my_earnings": {
        "path": "/earnings",
        "params": {"from": "from", "to": "to", "group_by": "groupBy"},
        "page": ("Thu nhập", "Earnings", "/lawyer/earnings"),
    },
    "get_my_clients": {
        "path": "/clients",
        "params": {"from": "from", "to": "to", "limit": "limit", "sort": "sort"},
        "page": ("Lịch hẹn", "Consultations", "/lawyer/consultations"),
    },
    "get_client_history": {
        "path": "/clients/history",
        "params": {"name": "name"},
        "page": None,
    },
    "get_my_reviews": {
        "path": "/reviews",
        "params": {"from": "from", "to": "to"},
        "page": None,
    },
    "get_my_service_stats": {
        "path": "/services",
        "params": {"from": "from", "to": "to"},
        "page": ("Dịch vụ", "Services", "/lawyer/services"),
    },
    "get_my_wallet": {
        "path": "/wallet",
        "params": {},
        "page": ("Ví", "Wallet", "/lawyer/wallet"),
    },
    "get_my_free_slots": {
        "path": "/free-slots",
        "params": {"days": "days"},
        "page": ("Lịch rảnh", "Schedule", "/lawyer/schedule"),
    },
}


class ToolSet(NamedTuple):
    """What one persona's assistant can read: its system prompt, its tools
    (route, parameters, cards) and their declarations for Gemini."""

    system_prompt: str
    tools: dict[str, dict[str, Any]]
    declarations: list[types.FunctionDeclaration]


class StaffAnswer(NamedTuple):
    answer: str
    status: str
    token_usage: TokenUsage
    links: list[AskLink]


def _tool_declarations() -> list[types.FunctionDeclaration]:
    limit = {"type": "integer", "description": "Số dòng tối đa (1-50)"}
    return [
        types.FunctionDeclaration(
            name="get_my_schedule",
            description=(
                "Các phiên tư vấn của tôi BẮT ĐẦU trong khoảng ngày, sớm nhất "
                "trước: giờ, trạng thái, khách, dịch vụ, mô tả vấn đề; kèm số "
                "phiên theo từng trạng thái."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    **RANGE_PROPERTIES,
                    "status": {"type": "string", "enum": CONSULTATION_STATUSES},
                    "limit": limit,
                },
            },
        ),
        types.FunctionDeclaration(
            name="get_my_pending",
            description=(
                "Việc đang chờ tôi: yêu cầu cần nhận/từ chối (kèm hạn), phiên "
                "đã kết thúc chưa nộp kết quả, khiếu nại đang mở."
            ),
            parameters_json_schema={"type": "object", "properties": {}},
        ),
        types.FunctionDeclaration(
            name="get_my_earnings",
            description=(
                "Số dư hiện tại (rút được, đang chờ đối soát, phiên sắp tới) và "
                "thu nhập + phí nền tảng theo từng kỳ trong khoảng ngày (theo "
                "ngày tiền được giải ngân)."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    **RANGE_PROPERTIES,
                    "group_by": {
                        "type": "string",
                        "enum": ["day", "week", "month"],
                        "description": "Gom theo ngày, tuần (từ thứ Hai) hay tháng",
                    },
                },
            },
        ),
        types.FunctionDeclaration(
            name="get_my_clients",
            description=(
                "Khách hàng của tôi có phiên bắt đầu trong khoảng ngày, gần "
                "nhất trước: số phiên, số phiên hoàn thành, tiền, điểm chấm."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    **RANGE_PROPERTIES,
                    "limit": limit,
                    "sort": {
                        "type": "string",
                        "enum": ["recent", "consultations"],
                        "description": (
                            "recent = phiên gần nhất trước; consultations = "
                            "nhiều phiên nhất trước (ai quay lại nhiều)"
                        ),
                    },
                },
            },
        ),
        types.FunctionDeclaration(
            name="get_client_history",
            description=(
                "Mọi phiên giữa tôi và khách có tên này (không dấu cũng được), "
                "mới nhất trước: vấn đề, kết quả tư vấn tôi đã nộp, đánh giá."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Tên khách"}},
                "required": ["name"],
            },
        ),
        types.FunctionDeclaration(
            name="get_my_reviews",
            description=(
                "Điểm đánh giá chung của tôi và các đánh giá viết trong khoảng "
                "ngày; kèm hồ sơ hoạt động: tổng từ trước tới nay số phiên hoàn "
                "thành, số lịch tôi đã nhận rồi huỷ, số lần vắng mặt, và số lần "
                "vắng mặt của các phiên bắt đầu trong khoảng ngày."
            ),
            parameters_json_schema={"type": "object", "properties": RANGE_PROPERTIES},
        ),
        types.FunctionDeclaration(
            name="get_my_service_stats",
            description=(
                "Từng gói dịch vụ của tôi trong khoảng ngày: số lần đặt, số "
                "phiên theo trạng thái, thu nhập ước tính."
            ),
            parameters_json_schema={"type": "object", "properties": RANGE_PROPERTIES},
        ),
        types.FunctionDeclaration(
            name="get_my_wallet",
            description="Số dư ví của tôi và 10 lệnh rút tiền gần nhất.",
            parameters_json_schema={"type": "object", "properties": {}},
        ),
        types.FunctionDeclaration(
            name="get_my_free_slots",
            description="Giờ còn trống (chưa ai đặt) của tôi trong vài ngày tới.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "days": {"type": "integer", "description": "Số ngày tới (1-14)"}
                },
            },
        ),
    ]


def _tool_set(persona: str) -> ToolSet:
    if persona == "admin":
        return ToolSet(ADMIN_SYSTEM_PROMPT, ADMIN_TOOLS, admin_tool_declarations())
    return ToolSet(LAWYER_SYSTEM_PROMPT, TOOLS, _tool_declarations())


class StaffAssistantService:
    """Answers a lawyer's questions about their own work (schedule, clients,
    earnings, reviews, wallet), or an admin's about the whole platform
    (finance, queues, top lawyers, one consultation or account), with Gemini
    function calling over fe-be's /assistant-data routes (fe-be
    staff-ai-assistant.md §5 and §11).

    Same shape as LawyerAssistantService: tool rounds are not streamed, the
    final text comes in one piece. The routes only ever return the data of
    the account the data token was signed for, so nothing here decides who
    may see what — the prompt only keeps the model from promising it.
    """

    def __init__(
        self,
        provider: GeminiProvider | None = None,
        model: str | None = None,
    ) -> None:
        self.settings = get_settings()
        self.client = build_genai_client(
            provider or self.settings.default_gemini_provider
        )
        self.model = model or self.settings.default_gemini_model

    def _model_selection_config(self) -> types.ModelSelectionConfig | None:
        """See GenerationService._model_selection_config — same mechanism."""
        if not self.model.startswith("model-optimizer"):
            return None
        return types.ModelSelectionConfig(
            feature_selection_preference=types.FeatureSelectionPreference.BALANCED
        )

    def answer(
        self,
        question: str,
        history_text: str,
        language: str,
        max_output_tokens: int,
        data: StaffDataClient,
        now: datetime | None = None,
        persona: str = "lawyer",
    ) -> StaffAnswer:
        tool_set = _tool_set(persona)
        usage = TokenUsage()
        # Pages of the tools that answered, in the order they were used.
        links: list[AskLink] = []
        config = types.GenerateContentConfig(
            model_selection_config=self._model_selection_config(),
            system_instruction=tool_set.system_prompt.format(language=language),
            temperature=0.2,
            tools=[types.Tool(function_declarations=tool_set.declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            max_output_tokens=max_output_tokens,
        )
        final_config = config.model_copy(
            update={
                "tool_config": types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode=types.FunctionCallingConfigMode.NONE
                    )
                )
            }
        )
        contents: list[types.Content] = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=USER_PROMPT_TEMPLATE.format(
                            now=_vietnam_now_text(now or datetime.now(timezone.utc)),
                            history_text=history_text.strip() or "(không có)",
                            question=question,
                        )
                    )
                ],
            )
        ]
        rounds = self.settings.staff_assistant_max_tool_rounds

        try:
            for round_no in range(rounds):
                is_last = round_no == rounds - 1
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=final_config if is_last else config,
                )
                usage = usage + usage_from_response(response.usage_metadata)
                calls = response.function_calls or []
                if calls and is_last:
                    break
                if not calls:
                    answer = (response.text or "").strip()
                    if not answer:
                        break
                    return StaffAnswer(
                        answer=answer,
                        status=AskStatus.STAFF_DATA.value,
                        token_usage=usage,
                        links=links[:MAX_LINKS],
                    )
                contents.append(response.candidates[0].content)
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=call.name,
                                response=self._run_tool(
                                    call.name,
                                    call.args or {},
                                    data,
                                    language,
                                    links,
                                    tool_set.tools,
                                ),
                            )
                            for call in calls
                        ],
                    )
                )
            print("[staff_assistant] no final answer within the tool-round limit")
        except Exception as exc:
            print(f"[staff_assistant] Gemini call failed: {exc}")

        return StaffAnswer(
            answer=GENERATION_ERROR_ANSWER_TRANSLATIONS.get(
                detect_language_offline(question), GENERATION_ERROR_ANSWER
            ),
            status=AskStatus.ERROR.value,
            token_usage=usage,
            links=[],
        )

    def _run_tool(
        self,
        name: str,
        args: dict[str, Any],
        data: StaffDataClient,
        language: str,
        links: list[AskLink],
        tools: dict[str, dict[str, Any]] = TOOLS,
    ) -> dict[str, Any]:
        print(f"[staff_assistant] tool={name} args={args}")
        tool = tools.get(name)
        if tool is None:
            return {"error": f"Không có công cụ {name}."}
        params = {
            param: args.get(arg) for arg, param in tool["params"].items()
        }
        try:
            # A path built from the arguments (one consultation) refuses a
            # malformed one before anything is sent.
            path = tool["path"](args) if callable(tool["path"]) else tool["path"]
        except ValueError as exc:
            return {"error": str(exc)}
        try:
            result = data.get(path, params)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == 400:
                # A date or range the backend refused: the model can fix the
                # arguments and call again.
                return {"error": _backend_message(exc.response)}
            if status in (401, 403):
                return {"error": "Phiên làm việc đã hết hạn, hãy hỏi lại."}
            if status == 404:
                return {"error": "Không tìm thấy."}
            return {"error": "Không đọc được dữ liệu, hãy thử lại sau."}
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            print(f"[staff_assistant] tool {name} failed: {exc}")
            return {"error": "Không đọc được dữ liệu, hãy thử lại sau."}

        self._add_links(name, tool, result, language, links, args)
        return result if isinstance(result, dict) else {"result": result}

    def _add_links(
        self,
        name: str,
        tool: dict[str, Any],
        result: Any,
        language: str,
        links: list[AskLink],
        args: dict[str, Any] | None = None,
    ) -> None:
        english = language != "Vietnamese"
        # The admin's tools say themselves which cards they add.
        if "links" in tool:
            self._keep_new(tool["links"](result, english, args or {}), links)
            return
        found: list[AskLink] = []
        page = tool["page"]
        if page:
            label_vi, label_en, href = page
            found.append(AskLink(label=label_en if english else label_vi, href=href))
        if name == "get_client_history":
            for client in result.get("clients", []):
                items = client.get("items") or []
                if items:
                    label = (
                        f"Latest with {client['client']}"
                        if english
                        else f"Phiên gần nhất với {client['client']}"
                    )
                    found.append(AskLink(label=label, href=items[0]["link"]))
        if name == "get_my_reviews" and result.get("link"):
            found.append(
                AskLink(
                    label="Public page" if english else "Trang công khai",
                    href=result["link"],
                )
            )
        self._keep_new(found, links)

    @staticmethod
    def _keep_new(found: list[AskLink], links: list[AskLink]) -> None:
        for link in found:
            if all(existing.href != link.href for existing in links):
                links.append(link)


def _backend_message(response: httpx.Response) -> str:
    try:
        message = response.json().get("message")
    except ValueError:
        message = None
    if isinstance(message, list):
        message = "; ".join(str(item) for item in message)
    return str(message or "Tham số không hợp lệ.")
