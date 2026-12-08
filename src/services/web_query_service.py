"""The web query, written by a lite model that reads the whole conversation
(intent_guard/web_query.md), and what must not leave with it.

Whose a name is, whether the user wants news of a case or help with their
own situation, what is private: all told by the model from the conversation,
never by matching words. The code then does one mechanical check
(WebQuery.sendable): a query carrying a name the model did not clear, a
private detail it listed or the signed-in asker's own name is not sent.
"""

import json
import unicodedata
from dataclasses import dataclass, field, replace

from google.genai import types

from src.core.config import get_settings
from src.core.gemini_provider import GeminiProvider
from src.core.genai_client import build_genai_client
from src.prompts import load_prompt
from src.schemas.token_usage import TokenUsage, usage_from_response
from src.services.attachment_service import ResolvedAttachment, build_multimodal_contents

WEB_QUERY_PROMPT = load_prompt("intent_guard/web_query.md")
# "who" of a name that may be searched (with "sure"): one the press has
# named, or one the user typed to ask for news of a case in the press (a new
# case or a nickname the model cannot know).
USER_NAMED = "nguoi_dung_neu"
CLEARED = ("bao_chi_neu", USER_NAMED)
# The guard's roles (guard.md "event_names"): which agree that a name the user
# typed may be searched, and which protect a name from ever being sent.
GUARD_CLEARED = ("nguoi_dung_neu", "bi_can_bi_cao", "quan_chuc", "ten_vu")
GUARD_PROTECTED = ("bi_hai", "nhan_chung", "duoi_18", "nguoi_than", "chinh_nguoi_hoi")
NEEDS = ("ai", "chi_tiet")
WEB_QUERY_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        # Written first: the model says whose each name is before naming it.
        "reason": types.Schema(type=types.Type.STRING),
        "purpose": types.Schema(type=types.Type.STRING, enum=["tra_tin", "xu_ly"]),
        "names": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "name": types.Schema(type=types.Type.STRING),
                    "who": types.Schema(
                        type=types.Type.STRING,
                        enum=[*CLEARED, "nguoi_hoi", "nguoi_nha", "nan_nhan", "tre_em", "chua_ro"],
                    ),
                    "sure": types.Schema(type=types.Type.BOOLEAN),
                },
                required=["name", "who", "sure"],
            ),
        ),
        "private": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
        "query": types.Schema(type=types.Type.STRING),
        # No enum: Gemini refuses an empty value in one; anything else is "".
        "need": types.Schema(type=types.Type.STRING),
    },
    required=["reason", "purpose", "names", "private", "query", "need"],
    property_ordering=["reason", "purpose", "names", "private", "query", "need"],
)
ATTACHMENT_PREVIEW_CHARS = 4000


def _plain(text: str) -> str:
    """Lowercase, no diacritics, single spaces: a name the model listed is
    found in the query however it was spelled there."""
    decomposed = unicodedata.normalize("NFD", text.casefold()).replace("đ", "d")
    kept = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(kept.split())


@dataclass
class WebQuery:
    purpose: str = "xu_ly"
    names: list[tuple[str, str, bool]] = field(default_factory=list)
    private: list[str] = field(default_factory=list)
    query: str = ""
    need: str = ""
    failed: bool = False

    def agreed_with(self, guard_names) -> "WebQuery":
        """A second opinion on the names the user typed (nguoi_dung_neu): the
        guard reads the same turn on its own (IntentClassification.event_names).
        Such a name is cleared only when the guard also lists it as asked
        about by the user, a defendant, an official or a case; and any name
        the guard gives a protected role (a child, a victim, a relative, the
        asker) is held back, whatever this reading says."""
        agreed, protected = set(), set()
        for name, role in guard_names or ():
            key = _plain(name)
            if not key:
                continue
            if role in GUARD_CLEARED:
                agreed.add(key)
            elif role in GUARD_PROTECTED:
                protected.add(key)

        def same(name: str, keys: set[str]) -> bool:
            plain = _plain(name)
            return any(plain in key or key in plain for key in keys)

        names = []
        for name, who, sure in self.names:
            if same(name, protected) or (who == USER_NAMED and not same(name, agreed)):
                who, sure = "chua_ro", False
            names.append((name, who, sure))
        names += [
            (name, "chua_ro", False)
            for name, role in guard_names or ()
            if role in GUARD_PROTECTED and _plain(name)
        ]
        return replace(self, names=names)

    def disputed(self, guard_names) -> list[str]:
        """Names this reading cleared as typed by the user that the guard
        neither agrees with nor protects: worth a second, stronger reading
        (AskService._web_search_node)."""
        keys = {_plain(n): role for n, role in guard_names or () if _plain(n)}

        def role_of(name: str) -> str:
            plain = _plain(name)
            return next((r for k, r in keys.items() if plain in k or k in plain), "")

        return [
            name
            for name, who, sure in self.names
            if who == USER_NAMED and sure
            and role_of(name) not in GUARD_CLEARED + GUARD_PROTECTED
        ]

    def withheld(self, asker: str = "") -> list[str]:
        """What must not leave: every name not cleared, every private
        detail, the asker's own name."""
        held = [name for name, who, sure in self.names if not (who in CLEARED and sure)]
        held += self.private
        if asker.strip():
            held.append(asker)
        return [item for item in held if _plain(item)]

    def sendable(self, asker: str = "") -> str:
        """The query, or "" when it carries something withheld.

        A name of several words is found however it is spelled (no
        diacritics, any case). A single word ("An", "Lan") keeps its
        diacritics, or every query with "án" or "lan" would be held back."""
        query = " ".join(self.query.split())
        plain = f" {_plain(query)} "
        cased = f" {query.casefold()} "

        def carries(item: str) -> bool:
            item = " ".join(item.split())
            if len(item.split()) > 1:
                return f" {_plain(item)} " in plain
            return f" {item.casefold()} " in cased

        if any(carries(item) for item in self.withheld(asker)):
            print("[web_query] held back: it names what may not leave")
            return ""
        return query


class WebQueryService:
    def __init__(self, provider: GeminiProvider | None = None) -> None:
        self.settings = get_settings()
        self.client = build_genai_client(provider or self.settings.default_gemini_provider)

    def write(
        self,
        question: str,
        history_text: str = "",
        attachments: list[ResolvedAttachment] | None = None,
        asker: str = "",
        recognized: str = "",
        image_sources=(),
        model: str = "",
    ) -> tuple[WebQuery, TokenUsage]:
        prompt = WEB_QUERY_PROMPT.format(
            asker=asker.strip() or "(chưa đăng nhập hoặc không rõ tên)",
            recognized=recognized.strip() or "(không có)",
            image_sources="\n".join(f"- {s.site}: {s.title}" for s in image_sources)
            or "(không có)",
            history_text=history_text.strip() or "(không có)",
            question=question,
        )
        usage = TokenUsage()
        try:
            response = self.client.models.generate_content(
                model=model or self.settings.web_query_model or self.settings.intent_guard_model,
                contents=build_multimodal_contents(
                    prompt, attachments, text_char_limit=ATTACHMENT_PREVIEW_CHARS
                ),
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=WEB_QUERY_SCHEMA,
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=1024 if model else self.settings.web_query_thinking_budget
                    ),
                    max_output_tokens=4096 if model else 1024,
                    http_options=types.HttpOptions(
                        timeout=int((self.settings.web_query_tiebreak_timeout_seconds if model else self.settings.web_query_timeout_seconds) * 1000)
                    ),
                ),
            )
            usage = usage_from_response(response.usage_metadata)
            data = json.loads(response.text or "")
            return (
                WebQuery(
                    purpose=data.get("purpose") or "xu_ly",
                    names=[
                        (str(item.get("name") or ""), str(item.get("who") or ""), bool(item.get("sure")))
                        for item in data.get("names") or []
                        if item.get("name")
                    ],
                    private=[str(item) for item in data.get("private") or [] if item],
                    query=str(data.get("query") or ""),
                    need=data.get("need") if data.get("need") in NEEDS else "",
                ),
                usage,
            )
        except Exception as exc:  # noqa: BLE001
            # Nothing is known about whose names are in it: nothing is searched.
            print(f"[web_query] failed: {exc}")
            return WebQuery(failed=True), usage
