from typing import Any, NamedTuple

import httpx
from google.genai import types

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider
from src.core.genai_client import build_genai_client
from src.prompts import load_prompt
from src.schemas.ask import AskStatus
from src.schemas.token_usage import TokenUsage, usage_from_response
from src.services.asker_context import asker_block
from src.services.generation_service import (
    GENERATION_ERROR_ANSWER,
    GENERATION_ERROR_ANSWER_TRANSLATIONS,
)
from src.services.language_detection import detect_language_offline

GUIDE_TEMPLATE = load_prompt("platform_guide/guide.md")
SYSTEM_PROMPT_TEMPLATE = load_prompt("platform_guide/system.md")
# Added when a lawyer asks (AskRequest.persona): only their part of the
# guide, only portal links.
ASKER_LAWYER_PROMPT = load_prompt("platform_guide/asker_lawyer.md")
# Added when an admin asks: the admin portal's part, which the client and
# lawyer guide doesn't have.
ASKER_ADMIN_PROMPT = load_prompt("platform_guide/asker_admin.md")

# Put in place of every number when fe-be's rules can't be read — the system
# prompt tells the model not to state a figure there.
UNKNOWN_VALUE = "(chưa lấy được)"

USER_PROMPT_TEMPLATE = """[LỊCH SỬ HỘI THOẠI]
{history_text}

[CÂU HỎI HIỆN TẠI]
{question}"""


# Hour settings stay in hours ("72 giờ"), as the screens and admin word them.
def _minutes(value: int) -> str:
    if value % 60 == 0:
        return f"{value // 60} giờ"
    return f"{value} phút"


def _vnd(value: int) -> str:
    return f"{value:,}".replace(",", ".") + " ₫"


def _percent(value: float) -> str:
    return f"{value:g}".replace(".", ",") + "%"


def guide_values(rules: dict[str, Any] | None) -> dict[str, str]:
    """The guide's placeholders filled from fe-be's GET /platform-settings
    (PlatformSettings plus a few fixed limits), worded the way the guide
    reads. Admins tune these without a redeploy, so they are read on every
    guide answer rather than written into the guide.
    """
    keys = [
        "platform_fee",
        "min_service_price",
        "max_service_price",
        "request_response",
        "instant_response",
        "cancel_cutoff",
        "slot_step",
        "reminder_before",
        "schedule_horizon",
        "join_early",
        "room_grace",
        "no_show_cancel",
        "earning_hold",
        "min_withdrawal",
        "daily_withdrawal_limit",
        "deletion_grace",
        "min_topup",
        "max_topup",
    ]
    if rules is None:
        return dict.fromkeys(keys, UNKNOWN_VALUE)
    seconds = rules["instantResponseSeconds"]
    return {
        "platform_fee": _percent(rules["platformFeePercent"]),
        "min_service_price": _vnd(rules["minServicePrice"]),
        "max_service_price": _vnd(rules["maxServicePrice"]),
        "request_response": f"{rules['requestResponseHours']} giờ",
        "instant_response": (
            _minutes(seconds // 60) if seconds % 60 == 0 else f"{seconds} giây"
        ),
        "cancel_cutoff": _minutes(rules["cancelCutoffMinutes"]),
        "slot_step": _minutes(rules["slotStepMinutes"]),
        "reminder_before": _minutes(rules["reminderBeforeMinutes"]),
        "schedule_horizon": f"{rules['scheduleHorizonDays']} ngày",
        "join_early": _minutes(rules["joinEarlyMinutes"]),
        # Newer than the other rules: a backend without it leaves it unsaid.
        "room_grace": (
            _minutes(rules["roomGraceMinutes"])
            if "roomGraceMinutes" in rules
            else UNKNOWN_VALUE
        ),
        "no_show_cancel": (
            _minutes(rules["noShowCancelMinutes"])
            if "noShowCancelMinutes" in rules
            else UNKNOWN_VALUE
        ),
        "earning_hold": f"{rules['earningHoldHours']} giờ",
        "min_withdrawal": _vnd(rules["minWithdrawalAmount"]),
        "daily_withdrawal_limit": _vnd(rules["dailyWithdrawalLimit"]),
        "deletion_grace": f"{rules['accountDeletionGraceDays']} ngày",
        "min_topup": _vnd(rules["minTopupAmount"]),
        "max_topup": _vnd(rules["maxTopupAmount"]),
    }


class GuideAnswer(NamedTuple):
    answer: str
    status: str
    token_usage: TokenUsage


class PlatformGuideService:
    """Answers HOW to use LegalMateVN (sign up, top up, book, cancel, review,
    withdraw, become a lawyer...) from the hand-written guide in
    prompts/platform_guide/guide.md (fe-be phase2-data-model.md step 9).

    The guide is a few KB, so it goes into the system prompt whole instead of
    being chunked and retrieved like the legal corpus. Keep it in step with
    fe-be's screens when those change; its numbers (deadlines, fee, limits)
    are placeholders filled from fe-be's public GET /platform-settings on
    every answer (see guide_values).
    """

    def __init__(
        self,
        provider: GeminiProvider | None = None,
        model: str | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        self.settings = get_settings()
        self.client = build_genai_client(
            provider or self.settings.default_gemini_provider
        )
        self.model = model or self.settings.default_gemini_model
        # Public endpoint, no auth header — same as LawyerDirectoryClient.
        self.http = http or httpx.Client(
            base_url=self.settings.backend_api_url,
            timeout=self.settings.backend_api_timeout_seconds,
        )

    def _guide(self) -> str:
        try:
            response = self.http.get("/platform-settings")
            response.raise_for_status()
            values = guide_values(response.json()["data"])
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            print(f"[platform_guide] platform rules unavailable: {exc}")
            values = guide_values(None)
        return GUIDE_TEMPLATE.format_map(values)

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
        persona: str = "client",
        asker_name: str | None = None,
    ) -> GuideAnswer:
        system_instruction = SYSTEM_PROMPT_TEMPLATE.format(
            language=language,
            unknown=UNKNOWN_VALUE,
            guide=self._guide(),
        )
        if persona == "lawyer":
            system_instruction += "\n\n" + ASKER_LAWYER_PROMPT
        elif persona == "admin":
            system_instruction += "\n\n" + ASKER_ADMIN_PROMPT
        system_instruction += asker_block(asker_name, persona)
        config = types.GenerateContentConfig(
            model_selection_config=self._model_selection_config(),
            system_instruction=system_instruction,
            temperature=0.2,
            max_output_tokens=max_output_tokens,
        )
        prompt = USER_PROMPT_TEMPLATE.format(
            history_text=history_text.strip() or "(không có)",
            question=question,
        )
        usage = TokenUsage()
        try:
            response = self.client.models.generate_content(
                model=self.model, contents=prompt, config=config
            )
            usage = usage_from_response(response.usage_metadata)
            answer = (response.text or "").strip()
            if answer:
                return GuideAnswer(
                    answer=answer, status=AskStatus.GUIDE.value, token_usage=usage
                )
            print("[platform_guide] empty answer")
        except Exception as exc:
            print(f"[platform_guide] Gemini call failed: {exc}")

        return GuideAnswer(
            answer=GENERATION_ERROR_ANSWER_TRANSLATIONS.get(
                detect_language_offline(question), GENERATION_ERROR_ANSWER
            ),
            status=AskStatus.ERROR.value,
            token_usage=usage,
        )
