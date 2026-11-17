from typing import Any

import httpx

from src.core.config import get_settings


class StaffDataClient:
    """Reads one lawyer's own data from fe-be's /assistant-data routes for
    StaffAssistantService (fe-be staff-ai-assistant.md §5).

    Every call carries the data token the backend signed for this question:
    it names the account, so no route takes an id, and it opens nothing but
    /assistant-data. The token is never logged.
    """

    def __init__(self, data_token: str, http: httpx.Client | None = None) -> None:
        settings = get_settings()
        self.http = http or httpx.Client(
            base_url=settings.backend_api_url,
            timeout=settings.backend_api_timeout_seconds,
        )
        self.headers = {"Authorization": f"Bearer {data_token}"}

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        clean = {key: value for key, value in (params or {}).items() if value is not None}
        response = self.http.get(
            f"/assistant-data/lawyer{path}", params=clean, headers=self.headers
        )
        response.raise_for_status()
        return response.json()["data"]
