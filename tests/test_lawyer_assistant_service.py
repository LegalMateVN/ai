"""Tests LawyerAssistantService's function-calling loop with a fake Gemini
client and a fake directory — no real Gemini key or backend needed (see
dummy_settings_env in conftest.py).
"""

from types import SimpleNamespace

import httpx

from src.schemas.ask import AskStatus, PracticeAreaOption
from src.services.lawyer_assistant_service import AskingLawyer, LawyerAssistantService

AREAS = [PracticeAreaOption(slug="dat-dai", name="Đất đai")]
USAGE = SimpleNamespace(
    prompt_token_count=10,
    candidates_token_count=5,
    thoughts_token_count=1,
    total_token_count=16,
)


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


class _FakeDirectory:
    def __init__(self):
        self.calls = []

    def provinces(self):
        return ["Hà Nội", "TP. Hồ Chí Minh"]

    def search(self, **filters):
        self.calls.append(("search", filters))
        return [
            {"slug": "tuan", "name": "Nguyễn Minh Tuấn"},
            {"slug": "huong", "name": "Đặng Thanh Hương"},
            {"slug": "phuc", "name": "Ngô Văn Phúc"},
        ]

    def profile(self, slug):
        raise httpx.HTTPStatusError(
            "404", request=httpx.Request("GET", "http://b"), response=httpx.Response(404)
        )

    def free_times(self, slug, service_id=None, date=None):
        self.calls.append(("free_times", slug, date))
        return {"free_times_vietnam": {date: ["09:00"]}}

    def prepare_booking(self, slug, service_id, mode, problem_description, date=None, time=None):
        self.calls.append(("prepare_booking", slug, service_id, mode, date, time))
        if time == "23:00":
            return {"error": "Giờ này không còn trống cho dịch vụ đã chọn."}
        return {
            "lawyer_slug": slug,
            "lawyer_name": "Nguyễn Minh Tuấn",
            "service_id": service_id,
            "service_name": "Hỏi nhanh",
            "allows_call": False,
            "duration_minutes": 30,
            "price": 280000,
            "mode": mode,
            "start_at": "2026-11-05T02:00:00.000Z",
            "problem_description": problem_description,
        }


def _service(responses) -> tuple[LawyerAssistantService, _FakeDirectory]:
    directory = _FakeDirectory()
    service = LawyerAssistantService(directory=directory)
    service.client = SimpleNamespace(models=_FakeModels(responses))
    return service, directory


def test_searches_then_answers_and_lists_the_named_lawyers_in_order(dummy_settings_env):
    service, directory = _service(
        [
            _response(calls=[_call("search_lawyers", practice_area="dat-dai")]),
            _response(
                "Có 2 luật sư phù hợp:\n- LS. Đặng Thanh Hương\n- LS. Nguyễn Minh Tuấn"
            ),
        ]
    )

    result = service.answer("luật sư đất đai nào giỏi", "", "Vietnamese", AREAS, 4096)

    assert directory.calls == [
        (
            "search",
            {
                "practice_area": "dat-dai",
                "province": None,
                "name": None,
                "available_now": None,
                "min_rating": None,
                "max_price": None,
                "sort": None,
            },
        )
    ]
    assert result.status == AskStatus.LAWYER_INFO.value
    assert result.lawyers == ["huong", "tuan"]
    assert result.token_usage.total_tokens == 32
    # The second round sees the model's own turn and the tool's answer.
    second = service.client.models.requests[1]["contents"]
    assert second[1] == "model turn (calls)"
    assert second[2].parts[0].function_response.name == "search_lawyers"


def test_tool_declarations_restrict_areas_and_provinces(dummy_settings_env):
    service, _ = _service([_response("Chào bạn")])

    service.answer("có luật sư nào không", "", "Vietnamese", AREAS, 4096)

    config = service.client.models.requests[0]["config"]
    search = config.tools[0].function_declarations[0]
    properties = search.parameters_json_schema["properties"]
    assert properties["practice_area"]["enum"] == ["dat-dai"]
    assert properties["province"]["enum"] == ["Hà Nội", "TP. Hồ Chí Minh"]


def test_a_missing_lawyer_is_reported_to_the_model_not_raised(dummy_settings_env):
    service, _ = _service(
        [
            _response(calls=[_call("get_lawyer_profile", slug="ghost")]),
            _response("Không tìm thấy luật sư này."),
        ]
    )

    result = service.answer("LS ghost là ai", "", "Vietnamese", AREAS, 4096)

    tool_turn = service.client.models.requests[1]["contents"][2]
    assert tool_turn.parts[0].function_response.response == {
        "error": "Không tìm thấy luật sư này."
    }
    assert result.lawyers == []


def test_gemini_failure_returns_the_generation_error_answer(dummy_settings_env):
    service, _ = _service([])

    result = service.answer("luật sư nào đang online", "", "Vietnamese", AREAS, 4096)

    assert result.status == AskStatus.ERROR.value
    assert result.lawyers == []
    assert result.answer


def test_the_last_round_forbids_tools_so_the_model_must_answer(dummy_settings_env):
    service, directory = _service([])
    rounds = service.settings.lawyer_assistant_max_tool_rounds
    service.client.models.responses = [
        _response(calls=[_call("get_free_times", slug="tuan", date="2026-11-05")])
        for _ in range(rounds - 1)
    ] + [_response("Thứ 5 LS. Nguyễn Minh Tuấn rảnh lúc 09:00.")]

    result = service.answer("thứ 5 rảnh không", "", "Vietnamese", AREAS, 4096)

    configs = [request["config"] for request in service.client.models.requests]
    assert all(config.tool_config is None for config in configs[:-1])
    assert configs[-1].tool_config.function_calling_config.mode == "NONE"
    assert len(directory.calls) == rounds - 1
    assert result.status == AskStatus.LAWYER_INFO.value


def test_tool_calls_in_the_last_round_are_not_run(dummy_settings_env):
    service, directory = _service([])
    rounds = service.settings.lawyer_assistant_max_tool_rounds
    service.client.models.responses = [
        _response(calls=[_call("get_free_times", slug="tuan", date="2026-11-05")])
        for _ in range(rounds)
    ]

    result = service.answer("thứ 5 rảnh không", "", "Vietnamese", AREAS, 4096)

    assert len(directory.calls) == rounds - 1
    assert result.status == AskStatus.ERROR.value


def test_a_prepared_booking_comes_back_as_the_draft_not_as_a_lawyer_card(
    dummy_settings_env,
):
    booking_call = _call(
        "prepare_booking",
        slug="tuan",
        service_id=6,
        mode="scheduled",
        date="2026-11-05",
        time="09:00",
        problem_description="Hàng xóm lấn đất nhà tôi.",
    )
    service, _ = _service(
        [
            _response(calls=[_call("search_lawyers", name="Tuấn")]),
            _response(calls=[booking_call]),
            _response("Đã điền sẵn form đặt lịch với LS. Nguyễn Minh Tuấn lúc 09:00."),
        ]
    )

    result = service.answer("đặt LS Tuấn 9h thứ 5", "", "Vietnamese", AREAS, 4096)

    assert result.booking is not None
    assert result.booking.lawyer_slug == "tuan"
    assert result.booking.start_at == "2026-11-05T02:00:00.000Z"
    assert result.lawyers == []


def test_a_refused_booking_leaves_no_draft(dummy_settings_env):
    service, _ = _service(
        [
            _response(
                calls=[
                    _call(
                        "prepare_booking",
                        slug="tuan",
                        service_id=6,
                        mode="scheduled",
                        date="2026-11-05",
                        time="23:00",
                        problem_description="Lấn đất.",
                    )
                ]
            ),
            _response("Giờ đó đã kín, bạn chọn 09:00 nhé?"),
        ]
    )

    result = service.answer("đặt LS Tuấn 23h", "", "Vietnamese", AREAS, 4096)

    tool_turn = service.client.models.requests[1]["contents"][2]
    assert "error" in tool_turn.parts[0].function_response.response
    assert result.booking is None


def test_a_lawyer_asking_gets_colleagues_without_themselves_or_booking(dummy_settings_env):
    service, _ = _service(
        [
            _response(calls=[_call("search_lawyers", practice_area="dat-dai")]),
            _response("- LS. Đặng Thanh Hương\n- LS. Ngô Văn Phúc"),
        ]
    )

    service.answer(
        "luật sư đất đai nào giỏi",
        "",
        "Vietnamese",
        AREAS,
        4096,
        asker=AskingLawyer(name="Nguyễn Minh Tuấn", slug="tuan"),
    )

    first = service.client.models.requests[0]["config"]
    tools = [d.name for d in first.tools[0].function_declarations]
    assert "prepare_booking" not in tools
    assert "NGƯỜI HỎI LÀ LUẬT SƯ LS. Nguyễn Minh Tuấn" in first.system_instruction
    found = service.client.models.requests[1]["contents"][2].parts[0]
    slugs = [lawyer["slug"] for lawyer in found.function_response.response["lawyers"]]
    assert slugs == ["huong", "phuc"]


def test_a_client_gets_no_lawyer_note(dummy_settings_env):
    service, _ = _service([_response("Chào bạn")])

    service.answer("chào", "", "Vietnamese", AREAS, 4096)

    assert "NGƯỜI HỎI LÀ LUẬT SƯ" not in service.client.models.requests[0][
        "config"
    ].system_instruction
