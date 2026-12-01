from typing import Any

import httpx

from src.core.config import get_settings

# The personas with data routes, each under its own prefix on fe-be.
DATA_PERSONAS = ("lawyer", "admin")


class StaffDataClient:
    """Reads fe-be's /assistant-data routes for StaffAssistantService (fe-be
    staff-ai-assistant.md): a lawyer's own data (§5) or an admin's platform
    figures (§11).

    Every call carries the data token the backend signed for this question:
    it names the account and its role, so no route takes an id, and it opens
    nothing but /assistant-data/<role>. The token is never logged.
    """

    def __init__(
        self,
        data_token: str,
        http: httpx.Client | None = None,
        persona: str = "lawyer",
    ) -> None:
        if persona not in DATA_PERSONAS:
            raise ValueError(f"No data routes for persona {persona!r}")
        settings = get_settings()
        self.http = http or httpx.Client(
            base_url=settings.backend_api_url,
            timeout=settings.backend_api_timeout_seconds,
        )
        self.headers = {"Authorization": f"Bearer {data_token}"}
        self.prefix = f"/assistant-data/{persona}"

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        clean = {key: value for key, value in (params or {}).items() if value is not None}
        response = self.http.get(
            f"{self.prefix}{path}", params=clean, headers=self.headers
        )
        response.raise_for_status()
        return response.json()["data"]
