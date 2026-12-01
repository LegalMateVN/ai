"""Web search used when the legal document store has nothing that answers
a LEGAL question (see AskService._web_search_node and ai-upgrade-plan.md,
part 3).

Calls the Tavily Search API directly over HTTP (httpx is already a
dependency of google-genai), in two steps:
1. Search ONLY the official / well-known Vietnamese legal sites
   (web_search_official_domains) — for legal answers a government source
   matters more than coverage.
2. Only if that leaves fewer than web_search_min_results results above
   web_search_min_score, run one general search and append its results.

Never raises: a missing key, a timeout or an API error returns [] so the
caller falls back to the generated "no data" reply.
"""

import threading
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from src.core.config import get_settings

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

# Process-wide cache (AskService is built fresh per request): the same
# question asked again within web_search_cache_ttl_seconds reuses the
# results instead of spending another Tavily credit.
_CACHE: dict[str, tuple[float, list["WebResult"]]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX_ENTRIES = 512


@dataclass(frozen=True)
class WebResult:
    title: str
    url: str
    content: str
    score: float
    # Host name without "www." (e.g. "thuvienphapluat.vn"), shown next to
    # the citation so the user sees where it came from.
    site: str
    # True when the result came from the official-domain search (step 1).
    official: bool


def _site_of(url: str) -> str:
    host = urlparse(url).hostname or ""
    return host[4:] if host.startswith("www.") else host


class WebSearchService:
    def __init__(self, http_client: httpx.Client | None = None) -> None:
        self.settings = get_settings()
        self._http = http_client

    @property
    def enabled(self) -> bool:
        return bool(self.settings.web_search_enabled and self.settings.tavily_api_key)

    def search(self, query: str) -> list[WebResult]:
        query = " ".join(query.split())
        if not self.enabled or not query:
            return []

        cached = self._cache_get(query)
        if cached is not None:
            print(f"[web_search] cache hit ({len(cached)} results)")
            return cached

        settings = self.settings
        results = self._call(
            query,
            include_domains=settings.web_search_official_domains,
            official=True,
        )
        if len(results) < settings.web_search_min_results:
            seen = {result.url for result in results}
            results += [
                result
                for result in self._call(query, include_domains=None, official=False)
                if result.url not in seen
            ]

        results = results[: settings.web_search_max_results]
        print(
            f"[web_search] {len(results)} results "
            f"({sum(r.official for r in results)} official)"
        )
        self._cache_put(query, results)
        return results

    def _call(
        self, query: str, include_domains: list[str] | None, official: bool
    ) -> list[WebResult]:
        settings = self.settings
        payload: dict = {
            "query": query,
            "search_depth": settings.web_search_depth,
            "max_results": settings.web_search_max_results,
            "include_answer": False,
            "include_raw_content": False,
        }
        if include_domains:
            payload["include_domains"] = include_domains

        try:
            client = self._http or httpx.Client(timeout=settings.web_search_timeout_seconds)
            try:
                response = client.post(
                    TAVILY_SEARCH_URL,
                    json=payload,
                    headers={"Authorization": f"Bearer {settings.tavily_api_key}"},
                    timeout=settings.web_search_timeout_seconds,
                )
            finally:
                if self._http is None:
                    client.close()
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            print(f"[web_search] Tavily call failed (official={official}): {exc}")
            return []

        results: list[WebResult] = []
        for item in data.get("results") or []:
            url = str(item.get("url") or "").strip()
            content = " ".join(str(item.get("content") or "").split())
            score = float(item.get("score") or 0.0)
            if not url or not content or score < settings.web_search_min_score:
                continue
            results.append(
                WebResult(
                    title=str(item.get("title") or url).strip(),
                    url=url,
                    content=content[: settings.web_search_content_chars],
                    score=score,
                    site=_site_of(url),
                    official=official,
                )
            )
        return results

    def _cache_get(self, query: str) -> list[WebResult] | None:
        ttl = self.settings.web_search_cache_ttl_seconds
        if ttl <= 0:
            return None
        with _CACHE_LOCK:
            entry = _CACHE.get(query)
            if entry is None:
                return None
            stored_at, results = entry
            if time.time() - stored_at > ttl:
                del _CACHE[query]
                return None
            return results

    def _cache_put(self, query: str, results: list[WebResult]) -> None:
        # Don't cache an empty result: it may come from a transient error.
        if self.settings.web_search_cache_ttl_seconds <= 0 or not results:
            return
        with _CACHE_LOCK:
            if len(_CACHE) >= _CACHE_MAX_ENTRIES:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[query] = (time.time(), results)
