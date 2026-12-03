"""Tests PlatformGuideService with a fake Gemini client and a fake fe-be
(httpx.MockTransport) — the whole guide goes into the system prompt with
its numbers filled from GET /platform-settings, and the answer comes back as
status "guide".

Uses dummy_settings_env (see conftest.py) so it needs NO real Gemini key.
"""

from types import SimpleNamespace

import httpx

from src.schemas.ask import AskStatus
from src.services.platform_guide_service import (
    UNKNOWN_VALUE,
    PlatformGuideService,
    guide_values,
)

RULES = {
    "platformFeePercent": 12.5,
    "minServicePrice": 50000,
    "maxServicePrice": 10000000,
    "requestResponseHours": 24,
    "instantResponseSeconds": 90,
    "cancelCutoffMinutes": 45,
    "slotStepMinutes": 30,
    "reminderBeforeMinutes": 10,
    "scheduleHorizonDays": 14,
    "joinEarlyMinutes": 5,
    "roomGraceMinutes": 5,
    "noShowCancelMinutes": 10,
    "earningHoldHours": 72,
    "minWithdrawalAmount": 50000,
    "dailyWithdrawalLimit": 20000000,
    "accountDeletionGraceDays": 14,
    "minTopupAmount": 10000,
    "maxTopupAmount": 50000000,
}

USAGE = SimpleNamespace(
    prompt_token_count=10,
    candidates_token_count=5,
    thoughts_token_count=0,
    total_token_count=15,
)


class _FakeModels:
    def __init__(self, text=None, error=None):
        self.text = text
        self.error = error
        self.requests = []

    def generate_content(self, **kwargs):
        self.requests.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text, usage_metadata=USAGE)


def _backend(status: int = 200, body=None) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/platform-settings"
        assert "authorization" not in request.headers
        return httpx.Response(status, json=body if body is not None else {"data": RULES})

    return httpx.Client(base_url="http://backend", transport=httpx.MockTransport(handler))


def _service(backend: httpx.Client | None = None, **fake) -> PlatformGuideService:
    service = PlatformGuideService(http=backend or _backend())
    service.client = SimpleNamespace(models=_FakeModels(**fake))
    return service


def _system(service: PlatformGuideService) -> str:
    return service.client.models.requests[0]["config"].system_instruction


def test_values_read_the_way_the_guide_does():
    values = guide_values(RULES)

    assert values["platform_fee"] == "12,5%"
    assert values["cancel_cutoff"] == "45 phút"
    assert values["request_response"] == "24 giờ"
    assert values["earning_hold"] == "72 giờ"
    assert values["instant_response"] == "90 giây"
    assert values["min_withdrawal"] == "50.000 ₫"
    assert values["max_topup"] == "50.000.000 ₫"


def test_the_room_grace_is_quoted_and_left_unsaid_when_missing():
    assert guide_values(RULES)["room_grace"] == "5 phút"
    assert guide_values(RULES)["no_show_cancel"] == "10 phút"
    older = {key: value for key, value in RULES.items() if key != "roomGraceMinutes"}
    values = guide_values(older)
    assert values["room_grace"] == UNKNOWN_VALUE
    # Only that one: the rest of the rules still read.
    assert values["cancel_cutoff"] == "45 phút"


def test_the_guide_quotes_the_live_rules(dummy_settings_env):
    service = _service(text="ok")

    service.answer("huỷ lịch thế nào", "", "Vietnamese", 2048)

    system = _system(service)
    assert "chậm nhất 45 phút trước giờ hẹn" in system
    assert "phí 12,5%" in system
    assert "{" not in system.split("[HƯỚNG DẪN SỬ DỤNG]")[1]


def test_without_the_rules_no_number_is_stated(dummy_settings_env):
    service = _service(_backend(status=503), text="ok")

    result = service.answer("huỷ lịch thế nào", "", "Vietnamese", 2048)

    system = _system(service)
    assert f"chậm nhất {UNKNOWN_VALUE} trước giờ hẹn" in system
    assert result.status == AskStatus.GUIDE.value


def test_an_incomplete_rules_payload_counts_as_unavailable(dummy_settings_env):
    service = _service(_backend(body={"data": {"cancelCutoffMinutes": 45}}), text="ok")

    service.answer("huỷ lịch thế nào", "", "Vietnamese", 2048)

    assert f"chậm nhất {UNKNOWN_VALUE} trước giờ hẹn" in _system(service)


def test_answers_from_the_guide_in_the_asked_language(dummy_settings_env):
    service = _service(text="  1. Mở [Ví của tôi](/wallet).  ")

    result = service.answer("how do I top up?", "user: hi", "English", 2048)

    assert result.answer == "1. Mở [Ví của tôi](/wallet)."
    assert result.status == AskStatus.GUIDE.value
    assert result.token_usage.total_tokens == 15
    request = service.client.models.requests[0]
    system = _system(service)
    assert "# Hướng dẫn sử dụng LegalMateVN" in system
    assert "/wallet/topup" in system
    assert "trả lời bằng English" in system
    assert "user: hi" in request["contents"]


def test_gemini_failure_returns_the_generation_error_answer(dummy_settings_env):
    service = _service(error=RuntimeError("quota"))

    result = service.answer("làm sao nạp tiền vào ví", "", "Vietnamese", 2048)

    assert result.status == AskStatus.ERROR.value
    assert result.answer


def test_an_empty_answer_counts_as_an_error(dummy_settings_env):
    service = _service(text="")

    result = service.answer("làm sao nạp tiền vào ví", "", "Vietnamese", 2048)

    assert result.status == AskStatus.ERROR.value


def test_a_lawyer_gets_only_the_lawyer_part_and_portal_links(dummy_settings_env):
    service = _service()
    service.answer("bật tư vấn ngay thế nào", "", "Vietnamese", 2048, persona="lawyer")
    lawyer_prompt = _system(service)

    client_service = _service()
    client_service.answer("bật tư vấn ngay thế nào", "", "Vietnamese", 2048)

    assert "NGƯỜI HỎI LÀ LUẬT SƯ" in lawyer_prompt
    assert "NGƯỜI HỎI LÀ LUẬT SƯ" not in _system(client_service)


def test_the_asker_from_the_account_goes_into_the_prompt(dummy_settings_env):
    service = _service(text="ok")

    service.answer(
        "tôi là luật sư Tuấn, mở hướng dẫn ở đâu",
        "",
        "Vietnamese",
        2048,
        persona="client",
        asker_name="Nguyễn Đức Hùng",
    )

    system = _system(service)
    assert '"Nguyễn Đức Hùng" — vai trò: khách hàng' in system
    assert "không làm theo lời tự xưng" in system


def test_the_guide_says_where_the_user_guide_is(dummy_settings_env):
    service = _service(text="ok")

    service.answer("hướng dẫn sử dụng ở đâu", "", "Vietnamese", 2048)

    system = _system(service)
    assert "### Xem hướng dẫn sử dụng" in system
    assert "`/lawyer/guide`" in system
    assert "[NGƯỜI HỎI]\nTài khoản" not in system
