from datetime import datetime, timedelta, timezone
from math import ceil
from typing import Any

import httpx

from src.core.config import get_settings

# Times are shown to (and asked about by) Vietnamese users — every "day"
# and "HH:MM" the lawyer assistant handles is Vietnam time, matching what
# the booking panel shows (fe-be frontend/lib/booking-slots.ts).
VIETNAM_TZ = timezone(timedelta(hours=7))

# How many lawyers one search hands to the model — enough to compare,
# small enough to keep the prompt lean.
SEARCH_LIMIT = 5
# A free-times answer lists at most this many days and start times per day
# (the model only needs a few options to offer; the booking panel shows
# the rest).
FREE_TIME_DAYS = 3
FREE_TIMES_PER_DAY = 8
BIO_CHARS = 300
# Same limit as fe-be's booking panel textarea and
# CreateConsultationDto.problemDescription (MAX_PROBLEM_LENGTH).
MAX_PROBLEM_CHARS = 2000

# Spelled out for the model: only "available_now" can take an instant
# consultation (fe-be phase2-data-model.md §4, "Luồng tư vấn ngay") — a bare
# "online" was once read as "can consult right now".
AVAILABILITY_LABELS = {
    "available_now": "sẵn sàng tư vấn ngay",
    "online": "đang online, chưa nhận tư vấn ngay (chỉ đặt lịch)",
    "busy": "đang bận một phiên tư vấn",
    "offline": "offline (chỉ đặt lịch)",
}


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def free_start_times(
    availability: dict[str, Any],
    duration_minutes: int,
    now: datetime,
) -> list[datetime]:
    """Start times a service of `duration_minutes` can be booked at — the
    same rule as buildBookingDays in fe-be frontend/lib/booking-slots.ts:
    inside an open window, on the slotStepMinutes grid counted from the
    epoch, ending by the window's end, not overlapping booked time, and in
    the future. Keep the two in sync: the backend re-checks on booking, but
    a time offered here that the panel doesn't list would confuse the user.
    """
    step = availability["rules"]["slotStepMinutes"] * 60
    duration = duration_minutes * 60
    now_ts = now.timestamp()
    busy = [
        (_parse_iso(r["startAt"]).timestamp(), _parse_iso(r["endAt"]).timestamp())
        for r in availability.get("busy", [])
    ]

    starts: list[datetime] = []
    for window in availability.get("windows", []):
        window_start = max(_parse_iso(window["startAt"]).timestamp(), now_ts)
        window_end = _parse_iso(window["endAt"]).timestamp()
        start = ceil(window_start / step) * step
        while start + duration <= window_end:
            end = start + duration
            if not any(start < b_end and b_start < end for b_start, b_end in busy):
                starts.append(datetime.fromtimestamp(start, tz=timezone.utc))
            start += step
    return sorted(starts)


class LawyerDirectoryClient:
    """Reads fe-be's PUBLIC lawyer endpoints (what any visitor sees) and
    shapes them into small, model-friendly dicts — the lawyer assistant's
    tools. Never sees private data: no auth header is ever sent.
    """

    def __init__(self, http: httpx.Client | None = None) -> None:
        settings = get_settings()
        self.http = http or httpx.Client(
            base_url=settings.backend_api_url,
            timeout=settings.backend_api_timeout_seconds,
        )

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        response = self.http.get(path, params=params)
        response.raise_for_status()
        return response.json()["data"]

    def provinces(self) -> list[str]:
        return [row["province"] for row in self._get("/lawyers/provinces")]

    def search(
        self,
        practice_area: str | None = None,
        province: str | None = None,
        name: str | None = None,
        available_now: bool | None = None,
        min_rating: float | None = None,
        max_price: int | None = None,
        sort: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"page": 1, "limit": SEARCH_LIMIT}
        if practice_area:
            params["practiceArea"] = practice_area
        if province:
            params["province"] = province
        if name:
            params["search"] = name
        if available_now:
            params["availableNow"] = "true"
        if min_rating:
            params["minRating"] = min_rating
        if max_price:
            params["maxPrice"] = max_price
        if sort:
            params["sort"] = sort
        return [self._card(item) for item in self._get("/lawyers", params)]

    def profile(self, slug: str) -> dict[str, Any]:
        data = self._get(f"/lawyers/{slug}")
        card = self._card(data)
        bio = data.get("bio") or ""
        card.update(
            {
                "bio": bio[:BIO_CHARS] + ("…" if len(bio) > BIO_CHARS else ""),
                "bar_association": data.get("barAssociation"),
                # Where the lawyer works now; the address was checked by
                # fe-be's admin with the rest of the profile.
                "current_workplaces": [
                    {
                        "position": item["title"],
                        "organization": item["organization"],
                        "address": item.get("address"),
                    }
                    for item in data.get("experiences", [])
                    if item["type"] == "work" and item.get("toDate") is None
                ],
                "accepting_requests": data.get("isAcceptingRequests"),
                "services": [
                    {
                        "service_id": service["id"],
                        "name": service["name"],
                        # A service no longer dictates how it is held: every
                        # consultation has its chat room, and this says whether
                        # it may also be held as a call. The client picks when
                        # they book.
                        "can_be_a_call": service["allowsCall"],
                        "duration_minutes": service["durationMinutes"],
                        "price_vnd": service["price"],
                        "can_book_scheduled": service["allowScheduled"],
                        "can_book_instant": service["allowInstant"],
                        "practice_area": (service.get("practiceArea") or {}).get("name"),
                    }
                    for service in data.get("services", [])
                ],
            }
        )
        return card

    def free_times(
        self,
        slug: str,
        service_id: int | None = None,
        date: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Free start times of one of the lawyer's scheduled services (the
        cheapest/shortest one when not given) — for `date` (YYYY-MM-DD,
        Vietnam time) or the first few days that have any.
        """
        profile = self._get(f"/lawyers/{slug}")
        services = [s for s in profile.get("services", []) if s["allowScheduled"]]
        if not services:
            return {"error": "Luật sư này chưa có dịch vụ nào nhận đặt lịch."}
        service = next((s for s in services if s["id"] == service_id), None)
        if service is None:
            service = min(services, key=lambda s: (s["durationMinutes"], s["price"]))

        availability = self._get(f"/lawyers/{slug}/availability")
        starts = free_start_times(
            availability,
            service["durationMinutes"],
            now or datetime.now(timezone.utc),
        )
        days: dict[str, list[str]] = {}
        for start in starts:
            local = start.astimezone(VIETNAM_TZ)
            days.setdefault(local.strftime("%Y-%m-%d"), []).append(local.strftime("%H:%M"))

        if date:
            picked = {date: days.get(date, [])}
        else:
            picked = dict(list(days.items())[:FREE_TIME_DAYS])
        return {
            "lawyer": profile["name"],
            "service_id": service["id"],
            "service": service["name"],
            "duration_minutes": service["durationMinutes"],
            "price_vnd": service["price"],
            "schedule_horizon_days": availability["rules"]["scheduleHorizonDays"],
            "free_times_vietnam": {
                day: times[:FREE_TIMES_PER_DAY] for day, times in picked.items()
            },
            "days_with_free_times": list(days.keys()),
        }

    def prepare_booking(
        self,
        slug: str,
        service_id: int,
        mode: str,
        problem_description: str,
        date: str | None = None,
        time: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Checks a booking the user asked for against the live data — the
        service exists and allows this mode, the start time (Vietnam
        `date` + `time`) is still free, or the lawyer is available now —
        and returns the draft the chat turns into a pre-filled booking form
        (step 9c). Books nothing and holds no money: the user still
        confirms in the booking panel, where the backend checks it all
        again. Returns {"error": ...} (with alternatives when it can) when
        the draft isn't bookable.
        """
        profile = self._get(f"/lawyers/{slug}")
        if not profile.get("isAcceptingRequests"):
            return {"error": "Luật sư này đang tạm ngừng nhận lịch hẹn."}
        service = next(
            (s for s in profile.get("services", []) if s["id"] == service_id), None
        )
        if service is None:
            return {
                "error": "Luật sư không có dịch vụ này.",
                "services": [
                    {"service_id": s["id"], "name": s["name"]}
                    for s in profile.get("services", [])
                ],
            }
        problem = problem_description.strip()[:MAX_PROBLEM_CHARS]
        if not problem:
            return {"error": "Chưa có mô tả vấn đề — hãy hỏi người dùng trước."}

        start_at: str | None = None
        if mode == "instant":
            if not service["allowInstant"]:
                return {"error": "Dịch vụ này không nhận tư vấn ngay, chỉ đặt lịch."}
            if profile.get("availabilityStatus") != "available_now":
                return {"error": "Luật sư hiện không sẵn sàng tư vấn ngay, chỉ đặt lịch được."}
        else:
            if not service["allowScheduled"]:
                return {"error": "Dịch vụ này chỉ nhận tư vấn ngay, không đặt lịch."}
            try:
                wanted = datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M").replace(
                    tzinfo=VIETNAM_TZ
                )
            except (TypeError, ValueError):
                return {"error": "Cần ngày (YYYY-MM-DD) và giờ (HH:MM) để đặt lịch."}
            availability = self._get(f"/lawyers/{slug}/availability")
            starts = free_start_times(
                availability,
                service["durationMinutes"],
                now or datetime.now(timezone.utc),
            )
            if wanted not in starts:
                same_day = [
                    start.astimezone(VIETNAM_TZ).strftime("%H:%M")
                    for start in starts
                    if start.astimezone(VIETNAM_TZ).strftime("%Y-%m-%d") == date
                ]
                return {
                    "error": "Giờ này không còn trống cho dịch vụ đã chọn.",
                    "free_times_that_day": same_day[:FREE_TIMES_PER_DAY],
                }
            start_at = wanted.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")

        return {
            "lawyer_slug": profile["slug"],
            "lawyer_name": profile["name"],
            "service_id": service["id"],
            "service_name": service["name"],
            "allows_call": service["allowsCall"],
            "duration_minutes": service["durationMinutes"],
            "price": service["price"],
            "mode": "instant" if mode == "instant" else "scheduled",
            "start_at": start_at,
            "problem_description": problem,
        }

    def _card(self, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "slug": item["slug"],
            "name": item["name"],
            "law_firm": item.get("lawFirm"),
            "province": item.get("province"),
            "practice_areas": [area["name"] for area in item.get("practiceAreas", [])],
            "years_of_experience": item.get("yearsOfExperience"),
            "avg_rating": round(item.get("avgRating") or 0, 2),
            "review_count": item.get("reviewCount", 0),
            "completed_consultations": item.get("completedCount", 0),
            "status": AVAILABILITY_LABELS.get(
                item.get("availabilityStatus", "offline"), "offline"
            ),
            "price_from_vnd": item.get("priceFrom"),
        }
