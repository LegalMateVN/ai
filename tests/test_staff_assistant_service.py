"""Tests StaffAssistantService's function-calling loop with a fake Gemini
client and a fake backend (httpx.MockTransport) — no real Gemini key or
backend needed (see dummy_settings_env in conftest.py).
"""

from datetime import datetime, timezone
from types import SimpleNamespace

import httpx

from src.schemas.ask import AskStatus
from src.services.staff_assistant_service import StaffAssistantService
from src.services.staff_data_client import StaffDataClient

USAGE = SimpleNamespace(
    prompt_token_count=10,
    candidates_token_count=5,
    thoughts_token_count=1,
    total_token_count=16,
)
NOW = datetime(2026, 11, 17, 3, 0, tzinfo=timezone.utc)


def _call(tool: str, **args):
    return SimpleNamespace(name=tool, args=args)


def _response(text: str = "", calls=None):
    return SimpleNamespace(
        text=text,
        function_calls=calls,
        usage_metadata=USAGE,
        candidates=[SimpleNamespace(content=f"model turn ({text or 'calls'})")],
    )


class _FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def generate_content(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def _backend(routes: dict[str, httpx.Response]):
    """A backend answering /assistant-data/lawyer/<path>; records requests."""
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path.removeprefix("/assistant-data/lawyer")
        return routes.get(path, httpx.Response(404, json={"message": "not found"}))

    client = httpx.Client(
        base_url="http://backend", transport=httpx.MockTransport(handle)
    )
    return StaffDataClient("data-token-123", http=client), seen


def _service(responses) -> StaffAssistantService:
    service = StaffAssistantService()
    service.client = SimpleNamespace(models=_FakeModels(responses))
    return service


EARNINGS = {
    "range": {"from": "2026-10-01", "to": "2026-11-30"},
    "periods": [
        {"period": "2026-10", "earned": 1_800_000, "fee": 200_000, "releasedCount": 2},
        {"period": "2026-11", "earned": 2_700_000, "fee": 300_000, "releasedCount": 3},
    ],
    "link": "/lawyer/earnings",
}


def test_reads_earnings_with_the_data_token_then_answers_with_the_page(
    dummy_settings_env,
):
    data, seen = _backend({"/earnings": httpx.Response(200, json={"data": EARNINGS})})
    service = _service(
        [
            _response(
                calls=[
                    _call(
                        "get_my_earnings",
                        **{"from": "2026-10-01", "to": "2026-11-30", "group_by": "month"},
                    )
                ]
            ),
            _response("Tháng 11 bạn nhận 2.700.000đ, tháng 10 là 1.800.000đ."),
        ]
    )

    result = service.answer(
        "thu nhập tháng này so với tháng trước", "", "Vietnamese", 4096, data, NOW
    )

    assert result.status == AskStatus.STAFF_DATA.value
    assert result.answer.startswith("Tháng 11")
    assert [link.model_dump() for link in result.links] == [
        {"label": "Thu nhập", "href": "/lawyer/earnings"}
    ]
    assert result.token_usage.total_tokens == 32
    [request] = seen
    assert request.headers["Authorization"] == "Bearer data-token-123"
    assert dict(request.url.params) == {
        "from": "2026-10-01",
        "to": "2026-11-30",
        "groupBy": "month",
    }
    # The model sees today's date and the tool result.
    config = service.client.models.requests[0]["config"]
    assert "17/11/2026 10:00" in config.system_instruction
    second = service.client.models.requests[1]["contents"]
    assert second[2].parts[0].function_response.response["periods"][1]["earned"] == 2_700_000


def test_client_history_links_the_latest_consultation(dummy_settings_env):
    history = {
        "matchedClients": 1,
        "clients": [
            {
                "client": "Nguyễn Văn An",
                "consultations": 2,
                "items": [
                    {"link": "/lawyer/consultations/new-one"},
                    {"link": "/lawyer/consultations/old-one"},
                ],
            }
        ],
    }
    data, seen = _backend(
        {"/clients/history": httpx.Response(200, json={"data": history})}
    )
    service = _service(
        [
            _response(calls=[_call("get_client_history", name="an")]),
            _response("Lần trước bạn tư vấn anh An về tiền đặt cọc."),
        ]
    )

    result = service.answer("lần trước tôi tư vấn anh An chuyện gì", "", "Vietnamese", 4096, data, NOW)

    assert dict(seen[0].url.params) == {"name": "an"}
    assert [link.model_dump() for link in result.links] == [
        {
            "label": "Phiên gần nhất với Nguyễn Văn An",
            "href": "/lawyer/consultations/new-one",
        }
    ]


def test_a_refused_range_goes_back_to_the_model_to_fix(dummy_settings_env):
    data, _ = _backend(
        {
            "/consultations": httpx.Response(
                400, json={"message": "Khoảng thời gian tối đa là 366 ngày"}
            )
        }
    )
    service = _service(
        [
            _response(calls=[_call("get_my_schedule", **{"from": "2020-01-01"})]),
            _response("Mình chỉ xem được tối đa 366 ngày một lần."),
        ]
    )

    result = service.answer("toàn bộ lịch của tôi", "", "Vietnamese", 4096, data, NOW)

    second = service.client.models.requests[1]["contents"]
    assert second[2].parts[0].function_response.response == {
        "error": "Khoảng thời gian tối đa là 366 ngày"
    }
    # Nothing was read, so no page to link.
    assert result.links == []


def test_an_expired_token_is_reported_not_guessed(dummy_settings_env):
    data, _ = _backend({"/wallet": httpx.Response(401, json={"message": "x"})})
    service = _service(
        [
            _response(calls=[_call("get_my_wallet")]),
            _response("Phiên đã hết hạn, bạn hỏi lại giúp mình."),
        ]
    )

    service.answer("ví tôi còn bao nhiêu", "", "Vietnamese", 4096, data, NOW)

    second = service.client.models.requests[1]["contents"]
    assert second[2].parts[0].function_response.response == {
        "error": "Phiên làm việc đã hết hạn, hãy hỏi lại."
    }


def test_answers_with_an_error_when_the_tool_rounds_run_out(dummy_settings_env):
    data, _ = _backend({"/pending": httpx.Response(200, json={"data": {}})})
    calls = [_response(calls=[_call("get_my_pending")]) for _ in range(5)]
    service = _service(calls)

    result = service.answer("có gì chờ tôi không", "", "Vietnamese", 4096, data, NOW)

    assert result.status == AskStatus.ERROR.value
    assert result.links == []


def test_clients_can_be_ranked_by_how_often_they_came_back(dummy_settings_env):
    data, seen = _backend(
        {"/clients": httpx.Response(200, json={"data": {"items": []}})}
    )
    service = _service(
        [
            _response(
                calls=[_call("get_my_clients", sort="consultations", limit=5)]
            ),
            _response("Chưa có khách nào quay lại."),
        ]
    )

    service.answer("khách nào quay lại nhiều nhất", "", "Vietnamese", 4096, data, NOW)

    assert dict(seen[0].url.params) == {"sort": "consultations", "limit": "5"}
