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
