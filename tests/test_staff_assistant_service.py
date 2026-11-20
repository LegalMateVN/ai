"""Tests StaffAssistantService's function-calling loop with a fake Gemini
client and a fake backend (httpx.MockTransport) — no real Gemini key or
backend needed (see dummy_settings_env in conftest.py).
"""

from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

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
    # The model sees today's date — in the user turn, so the system prompt
    # stays cacheable — and the tool result.
    first = service.client.models.requests[0]
    assert "17/11/2026 10:00" not in first["config"].system_instruction
    user_text = first["contents"][0].parts[0].text
    assert user_text.startswith("[BÂY GIỜ LÀ]\n")
    assert "17/11/2026 10:00" in user_text
    second = service.client.models.requests[1]["contents"]
    assert second[2].parts[0].function_response.response["periods"][1]["earned"] == 2_700_000


@pytest.mark.parametrize("persona", ["lawyer", "admin"])
def test_system_prompt_does_not_change_with_the_time(dummy_settings_env, persona):
    # Same as test_prompt_cache_prefix.py for the lawyer search: Gemini's
    # implicit cache reuses a prefix only while it is byte-for-byte the same.
    data, _ = _backend({})
    service = _service([_response("Chào anh/chị"), _response("Chào anh/chị")])
    for hour in (2, 9):
        service.answer(
            "xin chào",
            "",
            "Vietnamese",
            4096,
            data,
            datetime(2026, 11, 18, hour, 5, tzinfo=timezone.utc),
            persona=persona,
        )

    first, second = service.client.models.requests
    assert first["config"].system_instruction == second["config"].system_instruction
    assert "16:05" in second["contents"][0].parts[0].text  # 09:05 UTC in Vietnam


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


def _admin_backend(routes: dict[str, httpx.Response]):
    """A backend answering /assistant-data/admin/<path>; records requests."""
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path.removeprefix("/assistant-data/admin")
        return routes.get(path, httpx.Response(404, json={"message": "not found"}))

    client = httpx.Client(
        base_url="http://backend", transport=httpx.MockTransport(handle)
    )
    return StaffDataClient("admin-token", http=client, persona="admin"), seen


PENDING = {
    "lawyerProfiles": {"count": 2, "items": []},
    "credentialUpdates": {"count": 0, "items": []},
    "withdrawals": {"count": 0, "amount": 0, "processingCount": 0, "items": []},
    "reports": {"count": 1, "countByCategory": {"dispute_refund": 1}, "items": []},
    "overdueConsultations": {"count": 3, "heldAmount": 900_000, "items": []},
}


def test_an_admin_gets_the_admin_tools_and_a_card_per_busy_queue(dummy_settings_env):
    data, seen = _admin_backend({"/pending": httpx.Response(200, json={"data": PENDING})})
    service = _service(
        [
            _response(calls=[_call("get_pending_queues")]),
            _response("Có 2 hồ sơ chờ duyệt, 1 khiếu nại và 3 phiên quá giờ."),
        ]
    )

    result = service.answer(
        "hôm nay cần xử lý gì", "", "Vietnamese", 4096, data, NOW, persona="admin"
    )

    assert result.status == AskStatus.STAFF_DATA.value
    assert [request.url.path for request in seen] == ["/assistant-data/admin/pending"]
    assert seen[0].headers["Authorization"] == "Bearer admin-token"
    # Empty queues (withdrawals, credential updates) get no card.
    assert [link.model_dump() for link in result.links] == [
        {"label": "Duyệt hồ sơ luật sư", "href": "/admin/lawyers"},
        {"label": "Báo cáo, khiếu nại", "href": "/admin/reports"},
        {"label": "Phiên quá giờ", "href": "/admin/consultations?tab=overdue"},
    ]
    config = service.client.models.requests[0]["config"]
    assert "QUẢN TRỊ VIÊN" in config.system_instruction
    names = {d.name for d in config.tools[0].function_declarations}
    assert "get_pending_queues" in names
    assert not any(name.startswith("get_my_") for name in names)


def test_a_consultation_is_looked_up_from_a_pasted_page_address(dummy_settings_env):
    slug = "3f2b8c1e-9a4d-4e7f-8b21-5c6d7e8f9a0b"
    detail = {
        "client": "Trần Thị B",
        "lawyer": "Nguyễn Minh Tuấn",
        "status": "in_progress",
        "reports": [{"category": "dispute_refund", "link": "/admin/reports/12"}],
        "link": f"/admin/consultations/{slug}",
    }
    data, seen = _admin_backend(
        {f"/consultations/{slug}": httpx.Response(200, json={"data": detail})}
    )
    service = _service(
        [
            # A malformed one first: refused without calling the backend.
            _response(calls=[_call("lookup_consultation", slug="phiên hôm qua")]),
            _response(
                calls=[
                    _call(
                        "lookup_consultation",
                        slug=f"http://localhost:3001/admin/consultations/{slug.upper()}",
                    )
                ]
            ),
            _response("Phiên giữa Trần Thị B và LS. Tuấn đang diễn ra, có khiếu nại."),
        ]
    )

    result = service.answer(
        "phiên này sao rồi", "", "Vietnamese", 4096, data, NOW, persona="admin"
    )

    assert [request.url.path for request in seen] == [
        f"/assistant-data/admin/consultations/{slug}"
    ]
    refused = service.client.models.requests[1]["contents"][2].parts[0]
    assert "UUID" in refused.function_response.response["error"]
    assert [link.model_dump() for link in result.links] == [
        {"label": "Chi tiết phiên", "href": f"/admin/consultations/{slug}"},
        {"label": "Báo cáo", "href": "/admin/reports/12"},
    ]


def test_an_account_not_found_is_said_not_guessed(dummy_settings_env):
    data, _ = _admin_backend(
        {"/users": httpx.Response(200, json={"data": {"query": "x@y.vn", "items": []}})}
    )
    service = _service(
        [
            _response(calls=[_call("lookup_user", query="x@y.vn")]),
            _response("Không có tài khoản nào với email x@y.vn."),
        ]
    )

    result = service.answer(
        "tra x@y.vn", "", "English", 4096, data, NOW, persona="admin"
    )

    assert result.status == AskStatus.STAFF_DATA.value
    assert result.links == []


def test_no_data_client_for_a_client():
    import pytest

    with pytest.raises(ValueError):
        StaffDataClient("tok", persona="client")


def test_the_queue_asked_about_gets_its_card_even_when_empty(dummy_settings_env):
    data, _ = _admin_backend({"/pending": httpx.Response(200, json={"data": PENDING})})
    service = _service(
        [
            _response(calls=[_call("get_pending_queues", queue="withdrawals")]),
            _response("Không có lệnh rút nào chờ duyệt; tôi chỉ xem được."),
        ]
    )

    result = service.answer(
        "duyệt giúp các lệnh rút đang chờ", "", "Vietnamese", 4096, data, NOW,
        persona="admin",
    )

    assert [link.href for link in result.links] == [
        "/admin/withdrawals",
        "/admin/lawyers",
        "/admin/reports",
        "/admin/consultations?tab=overdue",
    ]
