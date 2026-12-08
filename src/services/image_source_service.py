"""Where a news photo was published: Google Cloud Vision web detection
("reverse image search"), kept to the press and state sites.

Used only for a photo of people or a scene (a courtroom, an arrest) that the
user asks about as a case in the news, when nothing in it names anyone
(AskService._image_sources). What leaves is the photo itself, so the caller
decides when; this service only looks the photo up and keeps:

- the pages that published it, on a news or state domain only (social
  networks, video sites, shops are dropped);
- their titles, which say what the case is and often whom it is about.

It never uses Vision's own guesses (webEntities, bestGuessLabels): those may
come from a face. A name reaches the web query only from a newspaper's own
title, and is then judged like any name in an article (WebQueryService).
"""

import base64
import hashlib
import re
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from src.core.config import get_settings

VISION_URL = "https://vision.googleapis.com/v1/images:annotate"
# Vision marks the matched words in a title with <b>...</b>.
_TAGS = re.compile(r"</?[^>]+>")


@dataclass(frozen=True)
class ImageSource:
    title: str
    site: str
    url: str


# Shared by every AskService (one is built per request): the photo's pages
# by its hash, this month's count of calls, and the service account's token.
_CACHE: dict[str, tuple[float, list["ImageSource"]]] = {}
_USAGE = {"month": "", "calls": 0}
_CREDENTIALS: dict = {}
_LOCK = threading.Lock()


def _site(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _allowed(site: str, domains: list[str]) -> bool:
    """A state site (.gov.vn) or one of the press domains, subdomains
    included (thanhnien.vn, m.thanhnien.vn)."""
    if site.endswith(".gov.vn"):
        return True
    return any(site == d or site.endswith("." + d) for d in domains)


class ImageSourceService:
    def __init__(self, http_client: httpx.Client | None = None) -> None:
        self.settings = get_settings()
        self._http = http_client

    @property
    def enabled(self) -> bool:
        return self.settings.image_source_enabled

    def find(self, image: bytes) -> list[ImageSource]:
        """News and state pages that published this photo, most relevant
        first; [] when off, over the month's cap, or on any failure."""
        if not self.enabled or not image:
            return []
        key = hashlib.sha256(image).hexdigest()
        now = time.time()
        with _LOCK:
            cached = _CACHE.get(key)
            if cached and now - cached[0] < self.settings.image_source_cache_ttl_seconds:
                print("[image_source] cache hit")
                return cached[1]
            month = time.strftime("%Y-%m")
            if month != _USAGE["month"]:
                _USAGE.update(month=month, calls=0)
            if _USAGE["calls"] >= self.settings.image_source_monthly_cap:
                print("[image_source] monthly cap reached: not looked up")
                return []
            _USAGE["calls"] += 1
        sources = self._call(image)
        with _LOCK:
            _CACHE[key] = (now, sources)
            # Old entries go when the cache grows: photos are not kept long.
            if len(_CACHE) > 500:
                for stale in [k for k, (t, _) in _CACHE.items() if now - t > self.settings.image_source_cache_ttl_seconds]:
                    _CACHE.pop(stale, None)
        return sources

    def _call(self, image: bytes) -> list[ImageSource]:
        settings = self.settings
        body = {
            "requests": [
                {
                    "image": {"content": base64.b64encode(image).decode()},
                    "features": [{"type": "WEB_DETECTION", "maxResults": 20}],
                }
            ]
        }
        started = time.perf_counter()
        try:
            headers, params = self._auth()
            client = self._http or httpx.Client(
                timeout=settings.image_source_timeout_seconds
            )
            try:
                response = client.post(VISION_URL, json=body, headers=headers, params=params)
            finally:
                if self._http is None:
                    client.close()
            response.raise_for_status()
            result = (response.json().get("responses") or [{}])[0]
            if "error" in result:
                raise RuntimeError(result["error"].get("message", "error"))
        except Exception as exc:  # noqa: BLE001
            print(f"[image_source] Vision call failed: {exc!r}")
            return []
        pages = (result.get("webDetection") or {}).get("pagesWithMatchingImages") or []
        sources: list[ImageSource] = []
        seen: set[str] = set()
        for page in pages:
            url = str(page.get("url") or "")
            site = _site(url)
            title = " ".join(_TAGS.sub("", str(page.get("pageTitle") or "")).split())
            if not (title and _allowed(site, settings.image_source_domains)):
                continue
            if title.casefold() in seen:
                continue
            seen.add(title.casefold())
            sources.append(ImageSource(title=title, site=site, url=url))
            if len(sources) >= settings.image_source_max_pages:
                break
        print(
            f"[image_source] {len(pages)} pages, {len(sources)} kept "
            f"in {(time.perf_counter() - started) * 1000:.0f}ms"
        )
        return sources

    def _auth(self) -> tuple[dict, dict]:
        """An API key restricted to Vision (VISION_API_KEY) when set, else
        the service account the rest of Google Cloud uses."""
        key = self.settings.vision_api_key
        if key:
            return {}, {"key": key}
        import google.auth
        import google.auth.transport.requests

        with _LOCK:
            if "credentials" not in _CREDENTIALS:
                credentials, project = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
                _CREDENTIALS.update(credentials=credentials, project=project)
            credentials = _CREDENTIALS["credentials"]
            project = _CREDENTIALS["project"]
            if not credentials.valid:
                credentials.refresh(google.auth.transport.requests.Request())
        headers = {"Authorization": f"Bearer {credentials.token}"}
        if project or self.settings.gcp_project_id:
            headers["x-goog-user-project"] = str(self.settings.gcp_project_id or project)
        return headers, {}
