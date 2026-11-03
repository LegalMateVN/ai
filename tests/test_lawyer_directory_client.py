"""Tests LawyerDirectoryClient — the lawyer assistant's view of fe-be's
public lawyer endpoints — against a fake backend (httpx.MockTransport), and
free_start_times, which must offer exactly the start times fe-be's booking
panel lists (frontend/lib/booking-slots.ts::buildBookingDays).
"""

from datetime import datetime, timezone

import httpx

from src.services.lawyer_directory_client import LawyerDirectoryClient, free_start_times

RULES = {"slotStepMinutes": 30, "scheduleHorizonDays": 14}
# 2026-11-03 09:00 in Vietnam = 02:00 UTC.
NOW = datetime(2026, 11, 3, 1, 50, tzinfo=timezone.utc)


def _utc(text: str) -> str:
    return f"2026-11-{text}:00.000Z"


def test_start_times_follow_the_grid_and_skip_booked_time():
    availability = {
        "rules": RULES,
        # 09:10–11:00 Vietnam: the first grid point is 09:30.
        "windows": [{"startAt": _utc("03T02:10"), "endAt": _utc("03T04:00")}],
        # 10:00–10:30 is taken.
        "busy": [{"startAt": _utc("03T03:00"), "endAt": _utc("03T03:30")}],
    }

    starts = free_start_times(availability, 30, NOW)

    assert [s.strftime("%H:%M") for s in starts] == ["02:30", "03:30"]


def test_a_longer_service_must_end_inside_the_window():
    availability = {
        "rules": RULES,
        "windows": [{"startAt": _utc("03T02:00"), "endAt": _utc("03T03:30")}],
        "busy": [],
    }

    starts = free_start_times(availability, 60, NOW)

    assert [s.strftime("%H:%M") for s in starts] == ["02:00", "02:30"]


def test_past_time_is_never_offered():
    availability = {
        "rules": RULES,
        "windows": [{"startAt": _utc("03T01:00"), "endAt": _utc("03T03:00")}],
        "busy": [],
    }

    starts = free_start_times(availability, 30, NOW)

    assert starts[0] == datetime(2026, 11, 3, 2, 0, tzinfo=timezone.utc)


PROFILE = {
    "slug": "tuan",
    "name": "Nguyễn Minh Tuấn",
    "bio": "x" * 400,
    "lawFirm": "VP Minh Tuấn",
    "province": "TP. Hồ Chí Minh",
    "practiceAreas": [{"id": 4, "name": "Đất đai", "nameEn": "Land law", "slug": "dat-dai"}],
    "yearsOfExperience": 18,
    "avgRating": 4.904,
    "reviewCount": 128,
    "completedCount": 300,
    "availabilityStatus": "available_now",
    "priceFrom": 280000,
    "barAssociation": "Đoàn LS TP.HCM",
    "experiences": [
        {
            "type": "work",
            "title": "Luật sư điều hành",
            "organization": "VP Minh Tuấn",
            "address": "45 Nguyễn Thị Minh Khai, Quận 1, TP. Hồ Chí Minh",
            "fromDate": "2010-01-01",
            "toDate": None,
        },
        {
            "type": "work",
            "title": "Chuyên viên pháp lý",
            "organization": "Công ty cũ",
            "address": None,
            "fromDate": "2006-01-01",
            "toDate": "2009-12-31",
        },
        {
            "type": "education",
            "title": "Cử nhân Luật",
            "organization": "ĐH Luật TP.HCM",
            "address": None,
            "fromDate": None,
            "toDate": None,
        },
    ],
    "isAcceptingRequests": True,
    "services": [
        {
            "id": 7,
            "name": "Tư vấn chuyên sâu",
            "allowsCall": True,
            "durationMinutes": 60,
            "price": 560000,
            "allowScheduled": True,
            "allowInstant": False,
            "practiceArea": {"name": "Đất đai"},
        },
        {
            "id": 6,
            "name": "Hỏi nhanh",
            "allowsCall": False,
            "durationMinutes": 30,
            "price": 280000,
            "allowScheduled": True,
            "allowInstant": True,
            "practiceArea": {"name": "Đất đai"},
        },
    ],
}

AVAILABILITY = {
    "rules": RULES,
    "windows": [
        {"startAt": _utc("03T02:00"), "endAt": _utc("03T03:00")},
        {"startAt": _utc("04T02:00"), "endAt": _utc("04T02:30")},
    ],
    "busy": [],
}


def _client(seen: list[httpx.Request]) -> LawyerDirectoryClient:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path == "/lawyers":
            return httpx.Response(200, json={"data": [PROFILE]})
        if path == "/lawyers/provinces":
            return httpx.Response(200, json={"data": [{"province": "Hà Nội", "count": 3}]})
        if path == "/lawyers/tuan":
            return httpx.Response(200, json={"data": PROFILE})
        if path == "/lawyers/tuan/availability":
            return httpx.Response(200, json={"data": AVAILABILITY})
        return httpx.Response(404, json={"message": "not found"})

    return LawyerDirectoryClient(
        httpx.Client(base_url="http://backend", transport=httpx.MockTransport(handler))
    )


def test_search_maps_filters_to_the_backend_query(dummy_settings_env):
    seen: list[httpx.Request] = []

    lawyers = _client(seen).search(
        practice_area="dat-dai", province="Hà Nội", available_now=True, sort="price_asc"
    )

    params = dict(seen[0].url.params)
    assert params == {
        "page": "1",
        "limit": "5",
        "practiceArea": "dat-dai",
        "province": "Hà Nội",
        "availableNow": "true",
        "sort": "price_asc",
    }
    assert lawyers[0]["slug"] == "tuan"
    assert lawyers[0]["status"] == "sẵn sàng tư vấn ngay"
    assert lawyers[0]["avg_rating"] == 4.9


def test_profile_lists_services_and_trims_the_bio(dummy_settings_env):
    profile = _client([]).profile("tuan")

    assert len(profile["bio"]) == 301
    assert [s["service_id"] for s in profile["services"]] == [7, 6]
    assert profile["services"][1]["can_be_a_call"] is False
    assert profile["current_workplaces"] == [
        {
            "position": "Luật sư điều hành",
            "organization": "VP Minh Tuấn",
            "address": "45 Nguyễn Thị Minh Khai, Quận 1, TP. Hồ Chí Minh",
        }
    ]


def test_free_times_default_to_the_shortest_service_in_vietnam_time(dummy_settings_env):
    result = _client([]).free_times("tuan", now=NOW)

    assert result["service_id"] == 6
    assert result["free_times_vietnam"] == {
        "2026-11-03": ["09:00", "09:30"],
        "2026-11-04": ["09:00"],
    }


def test_free_times_for_a_day_without_any(dummy_settings_env):
    result = _client([]).free_times("tuan", service_id=7, date="2026-11-05", now=NOW)

    assert result["service_id"] == 7
    assert result["free_times_vietnam"] == {"2026-11-05": []}
    assert result["days_with_free_times"] == ["2026-11-03"]


def _book(**overrides):
    args = {
        "slug": "tuan",
        "service_id": 6,
        "mode": "scheduled",
        "problem_description": "  Hàng xóm xây tường lấn sang đất nhà tôi.  ",
        "date": "2026-11-03",
        "time": "09:30",
        "now": NOW,
    }
    args.update(overrides)
    return _client([]).prepare_booking(**args)


def test_prepare_booking_returns_a_draft_starting_in_utc(dummy_settings_env):
    draft = _book()

    assert draft == {
        "lawyer_slug": "tuan",
        "lawyer_name": "Nguyễn Minh Tuấn",
        "service_id": 6,
        "service_name": "Hỏi nhanh",
        "allows_call": False,
        "duration_minutes": 30,
        "price": 280000,
        "mode": "scheduled",
        "start_at": "2026-11-03T02:30:00.000Z",
        "problem_description": "Hàng xóm xây tường lấn sang đất nhà tôi.",
    }


def test_prepare_booking_refuses_a_taken_time_and_offers_that_day(dummy_settings_env):
    # The 60-minute service no longer fits at 09:30 (the window ends 10:00).
    result = _book(service_id=7, time="09:30")

    assert result == {
        "error": "Giờ này không còn trống cho dịch vụ đã chọn.",
        "free_times_that_day": ["09:00"],
    }


def test_prepare_booking_needs_a_date_and_time_when_scheduled(dummy_settings_env):
    assert "error" in _book(date=None, time=None)


def test_prepare_booking_instant_needs_an_instant_service(dummy_settings_env):
    assert _book(service_id=7, mode="instant")["error"].startswith("Dịch vụ này")
    draft = _book(mode="instant", date=None, time=None)
    assert draft["mode"] == "instant"
    assert draft["start_at"] is None


def test_prepare_booking_refuses_an_unknown_service_or_empty_problem(dummy_settings_env):
    unknown = _book(service_id=99)
    assert [s["service_id"] for s in unknown["services"]] == [7, 6]
    assert "error" in _book(problem_description="   ")
