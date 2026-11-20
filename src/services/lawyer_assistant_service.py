from datetime import datetime, timezone
from typing import Any, NamedTuple

import httpx
from google.genai import types

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider
from src.core.genai_client import build_genai_client
from src.prompts import load_prompt
from src.schemas.ask import AskStatus, BookingDraft, PracticeAreaOption
from src.schemas.token_usage import TokenUsage, usage_from_response
from src.services.generation_service import (
    GENERATION_ERROR_ANSWER,
    GENERATION_ERROR_ANSWER_TRANSLATIONS,
)
from src.services.language_detection import detect_language_offline
from src.services.lawyer_directory_client import VIETNAM_TZ, LawyerDirectoryClient

SYSTEM_PROMPT_TEMPLATE = load_prompt("lawyer_assistant/system.md")
# Added when a lawyer asks about the platform's lawyers, see AskingLawyer.
ASKER_LAWYER_PROMPT = load_prompt("lawyer_assistant/asker_lawyer.md")
# Added when an admin asks: they look after the lawyers, they don't hire one.
ASKER_ADMIN_PROMPT = load_prompt("lawyer_assistant/asker_admin.md")


class AskingLawyer(NamedTuple):
    """The lawyer asking, when it isn't a client (read from the backend's
    /assistant-data/lawyer/me with the question's data token): they get no
    booking tool, are talked to as a colleague, and are left out of the
    search results. Both fields are None when /me couldn't be read — the
    rest still applies."""

    name: str | None
    slug: str | None

# The current time goes in the user turn, not the system prompt: the
# system prompt stays byte-for-byte the same across requests so Gemini's
# implicit cache can reuse it (a timestamp near its top changed the prefix
# every minute).
USER_PROMPT_TEMPLATE = """[BÂY GIỜ LÀ]
{now}

[LỊCH SỬ HỘI THOẠI]
{history_text}

[CÂU HỎI HIỆN TẠI]
{question}"""

WEEKDAYS_VI = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]

# Mirrors fe-be's LawyerDirectorySort.
SORT_OPTIONS = ["rating", "reviews", "experience", "price_asc", "price_desc"]


class LawyerAnswer(NamedTuple):
    answer: str
    # Slugs of the lawyers the answer actually names, in the order they
    # first appear — the chat shows a card for each under the answer.
    lawyers: list[str]
    status: str
    token_usage: TokenUsage
    # The booking the answer pre-filled (the last prepare_booking that
    # succeeded this turn), or None — see BookingDraft.
    booking: BookingDraft | None = None


def _vietnam_now_text(now: datetime) -> str:
    local = now.astimezone(VIETNAM_TZ)
    return f"{WEEKDAYS_VI[local.weekday()]}, {local:%d/%m/%Y %H:%M}"


def _tool_declarations(
    practice_areas: list[PracticeAreaOption],
    provinces: list[str],
    allow_booking: bool = True,
) -> list[types.FunctionDeclaration]:
    # Areas and provinces go in as enums so the model can only ask for
    # values the backend's filters actually match (both are exact-match
    # filters there).
    search_properties: dict[str, Any] = {
        "name": {"type": "string", "description": "Một phần họ tên luật sư"},
        "available_now": {
            "type": "boolean",
            "description": "Chỉ lấy luật sư đang sẵn sàng tư vấn ngay",
        },
        "min_rating": {
            "type": "number",
            "description": "Điểm đánh giá trung bình tối thiểu (1-5)",
        },
        "max_price": {
            "type": "integer",
            "description": "Có dịch vụ giá không quá số này (VND)",
        },
        "sort": {"type": "string", "enum": SORT_OPTIONS},
    }
    if practice_areas:
        search_properties["practice_area"] = {
            "type": "string",
            "enum": [area.slug for area in practice_areas],
            "description": "Mã lĩnh vực hành nghề",
        }
    if provinces:
        search_properties["province"] = {
            "type": "string",
            "enum": provinces,
            "description": "Tỉnh/thành nơi luật sư hành nghề",
        }

    declarations = [
        types.FunctionDeclaration(
            name="search_lawyers",
            description=(
                "Tìm luật sư đã kiểm duyệt trên LegalMateVN (tối đa 5 người, mặc "
                "định đánh giá cao nhất trước)."
            ),
            parameters_json_schema={"type": "object", "properties": search_properties},
        ),
        types.FunctionDeclaration(
            name="get_lawyer_profile",
            description="Chi tiết một luật sư: giới thiệu, nơi đang công tác (kèm địa chỉ) và các dịch vụ kèm giá.",
            parameters_json_schema={
                "type": "object",
                "properties": {"slug": {"type": "string"}},
                "required": ["slug"],
            },
        ),
        types.FunctionDeclaration(
            name="get_free_times",
            description=(
                "Giờ còn trống để đặt lịch của một luật sư (giờ Việt Nam). Không "
                "truyền date thì trả vài ngày gần nhất còn trống."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "service_id": {
                        "type": "integer",
                        "description": "Dịch vụ cần đặt; bỏ trống thì lấy dịch vụ ngắn nhất",
                    },
                    "date": {"type": "string", "description": "Ngày dạng YYYY-MM-DD"},
                },
                "required": ["slug"],
            },
        ),
        types.FunctionDeclaration(
            name="prepare_booking",
            description=(
                "Kiểm tra và điền sẵn form đặt lịch cho người dùng (KHÔNG đặt lịch, "
                "không trừ tiền — người dùng tự xác nhận). Gọi khi đã đủ luật sư, "
                "dịch vụ, cách tư vấn, ngày giờ (với đặt lịch) và mô tả vấn đề."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "service_id": {"type": "integer"},
                    "mode": {
                        "type": "string",
                        "enum": ["scheduled", "instant"],
                        "description": "scheduled = đặt lịch; instant = tư vấn ngay",
                    },
                    "date": {
                        "type": "string",
                        "description": "Ngày hẹn YYYY-MM-DD (giờ Việt Nam), bắt buộc khi scheduled",
                    },
                    "time": {
                        "type": "string",
                        "description": "Giờ bắt đầu HH:MM (giờ Việt Nam), bắt buộc khi scheduled",
                    },
                    "problem_description": {
                        "type": "string",
                        "description": (
                            "Mô tả vấn đề gửi luật sư, viết ở ngôi thứ nhất từ những gì "
                            "người dùng đã kể"
                        ),
                    },
                },
                "required": ["slug", "service_id", "mode", "problem_description"],
            },
        ),
    ]
    # A lawyer asking about other lawyers (persona "lawyer") can't book one:
    # the booking tool is left out rather than refused after the fact.
    if not allow_booking:
        declarations = [d for d in declarations if d.name != "prepare_booking"]
    return declarations


class LawyerAssistantService:
    """Answers questions ABOUT the platform's lawyers (who practises X, who
    is online, ratings, prices, free times) with Gemini function calling
    over fe-be's public lawyer endpoints (fe-be phase2-data-model.md step 9)
    — the data is fetched live per question, never pre-loaded into the
    prompt, since presence and free times change by the minute.

    Tool rounds are NOT streamed: each round's model turn must be sent back
    whole (thought signatures included) before the next, so the final text
    arrives in one piece and the caller relays it as a single chunk.
    """

    def __init__(
        self,
        provider: GeminiProvider | None = None,
        model: str | None = None,
        directory: LawyerDirectoryClient | None = None,
    ) -> None:
        self.settings = get_settings()
        self.client = build_genai_client(
            provider or self.settings.default_gemini_provider
        )
        self.model = model or self.settings.default_gemini_model
        self.directory = directory or LawyerDirectoryClient()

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
        practice_areas: list[PracticeAreaOption],
        max_output_tokens: int,
        now: datetime | None = None,
        allow_booking: bool = True,
        asker: AskingLawyer | None = None,
        persona: str = "client",
    ) -> LawyerAnswer:
        usage = TokenUsage()
        # slug -> name of every lawyer a tool returned this turn, to map the
        # names in the final answer back to cards.
        seen: dict[str, str] = {}
        # A one-item box so _run_tool can hand back the draft of a
        # prepare_booking that succeeded.
        booking: list[BookingDraft] = []
        try:
            provinces = self.directory.provinces()
        except httpx.HTTPError as exc:
            print(f"[lawyer_assistant] provinces unavailable: {exc}")
            provinces = []

        if asker is not None or persona == "admin":
            allow_booking = False
        system_instruction = SYSTEM_PROMPT_TEMPLATE.format(
            language=language,
            practice_areas_text="\n".join(
                f"- {area.slug}: {area.name}" for area in practice_areas
            )
            or "(không có)",
        )
        if asker is not None:
            system_instruction += "\n\n" + ASKER_LAWYER_PROMPT.format(
                name=f"LS. {asker.name}" if asker.name else ""
            )
        elif persona == "admin":
            system_instruction += "\n\n" + ASKER_ADMIN_PROMPT
        config = types.GenerateContentConfig(
            model_selection_config=self._model_selection_config(),
            system_instruction=system_instruction,
            temperature=0.2,
            tools=[
                types.Tool(
                    function_declarations=_tool_declarations(
                        practice_areas, provinces, allow_booking
                    )
                )
            ],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            max_output_tokens=max_output_tokens,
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

        # The last round may not call tools, so the model has to answer from
        # what it already fetched instead of running out of rounds (a booking
        # takes 4-5 calls: search, profile, free times, prepare_booking).
        final_config = config.model_copy(
            update={
                "tool_config": types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode=types.FunctionCallingConfigMode.NONE
                    )
                )
            }
        )
        rounds = self.settings.lawyer_assistant_max_tool_rounds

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
                    draft = booking[-1] if booking else None
                    return LawyerAnswer(
                        answer=answer,
                        # The booking card already shows the lawyer it is for.
                        lawyers=[
                            slug
                            for slug in self._named_lawyers(answer, seen)
                            if draft is None or slug != draft.lawyer_slug
                        ],
                        status=AskStatus.LAWYER_INFO.value,
                        token_usage=usage,
                        booking=draft,
                    )
                # The model's turn goes back unchanged (it carries the
                # thought signatures Gemini needs to continue).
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
                                    seen,
                                    booking,
                                    asker.slug if asker else None,
                                ),
                            )
                            for call in calls
                        ],
                    )
                )
            print("[lawyer_assistant] no final answer within the tool-round limit")
        except Exception as exc:
            print(f"[lawyer_assistant] Gemini call failed: {exc}")

        return LawyerAnswer(
            answer=GENERATION_ERROR_ANSWER_TRANSLATIONS.get(
                detect_language_offline(question), GENERATION_ERROR_ANSWER
            ),
            lawyers=[],
            status=AskStatus.ERROR.value,
            token_usage=usage,
        )

    def _run_tool(
        self,
        name: str,
        args: dict[str, Any],
        seen: dict[str, str],
        booking: list[BookingDraft],
        own_slug: str | None = None,
    ) -> dict[str, Any]:
        print(f"[lawyer_assistant] tool={name} args={args}")
        try:
            if name == "search_lawyers":
                lawyers = self.directory.search(
                    practice_area=args.get("practice_area"),
                    province=args.get("province"),
                    name=args.get("name"),
                    available_now=args.get("available_now"),
                    min_rating=args.get("min_rating"),
                    max_price=args.get("max_price"),
                    sort=args.get("sort"),
                )
                # A lawyer asking "who is good at X" isn't shown themselves.
                lawyers = [lawyer for lawyer in lawyers if lawyer["slug"] != own_slug]
                seen.update({lawyer["slug"]: lawyer["name"] for lawyer in lawyers})
                return {"lawyers": lawyers}
            if name == "get_lawyer_profile":
                profile = self.directory.profile(str(args["slug"]))
                seen[profile["slug"]] = profile["name"]
                return profile
            if name == "get_free_times":
                return self.directory.free_times(
                    str(args["slug"]),
                    service_id=args.get("service_id"),
                    date=args.get("date"),
                )
            if name == "prepare_booking":
                result = self.directory.prepare_booking(
                    str(args["slug"]),
                    service_id=int(args["service_id"]),
                    mode=str(args.get("mode") or "scheduled"),
                    problem_description=str(args.get("problem_description") or ""),
                    date=args.get("date"),
                    time=args.get("time"),
                )
                if "error" in result:
                    return result
                booking.append(BookingDraft(**result))
                return {
                    "ok": True,
                    "note": "Form đã được điền sẵn; người dùng tự kiểm tra và bấm đặt.",
                    **result,
                }
            return {"error": f"Không có công cụ {name}."}
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return {"error": "Không tìm thấy luật sư này."}
            return {"error": "Không đọc được dữ liệu luật sư, hãy thử lại sau."}
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            print(f"[lawyer_assistant] tool {name} failed: {exc}")
            return {"error": "Không đọc được dữ liệu luật sư, hãy thử lại sau."}

    def _named_lawyers(self, answer: str, seen: dict[str, str]) -> list[str]:
        positions = [
            (answer.find(name), slug)
            for slug, name in seen.items()
            if name and name in answer
        ]
        return [slug for _, slug in sorted(positions)]
