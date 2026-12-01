"""Tests the MY_DATA route of AskService (a lawyer asking about their own
data, fe-be staff-ai-assistant.md): who reaches StaffAssistantService, and
what the stream and the response carry. Fake guard and fake staff assistant
— no Gemini key or backend needed.
"""

from src.schemas.ask import AskIntent, AskLink, AskStatus, Persona
from src.schemas.token_usage import TokenUsage
from src.services.ask_service import AskService
from src.services.intent_guard_service import IntentClassification
from src.services.staff_assistant_service import StaffAnswer

LINKS = [AskLink(label="Thu nhập", href="/lawyer/earnings")]


def _service(monkeypatch, intent=AskIntent.MY_DATA):
    service = AskService()
    monkeypatch.setattr(service, "_maybe_start_speculative_embed", lambda *a: None)
    personas = []

    def _classify(question, history_text="", attachments=None, practice_areas=None, persona=None):
        personas.append(persona)
        return IntentClassification(
            intent=intent,
            is_reformat_only=False,
            is_full_history_summary=False,
            is_greeting=False,
            language="Vietnamese",
            question_vi=question,
            retrieval_query_vi=question,
        )

    monkeypatch.setattr(service.guard, "classify", _classify)
    tokens = []
    # (persona the staff assistant was told, route prefix its client reads)
    prefixes = []

    def _answer(
        question, history_text, language, max_output_tokens, data, now=None, persona="lawyer"
    ):
        tokens.append(data.headers["Authorization"])
        prefixes.append((persona, data.prefix))
        return StaffAnswer(
            answer="Tháng này bạn nhận 2.700.000đ.",
            status=AskStatus.STAFF_DATA.value,
            token_usage=TokenUsage(total_tokens=9),
            links=LINKS,
        )

    monkeypatch.setattr(service.staff_assistant, "answer", _answer)
    service.prefixes = prefixes
    return service, personas, tokens


def test_a_lawyer_with_a_data_token_gets_the_staff_answer(dummy_settings_env, monkeypatch):
    service, personas, tokens = _service(monkeypatch)

    response = service.ask(
        "thu nhập tháng này", [], persona=Persona.LAWYER, data_token="tok"
    )

    assert personas == [Persona.LAWYER]
    assert tokens == ["Bearer tok"]
    assert response.status == AskStatus.STAFF_DATA
    assert response.links == LINKS


def test_the_stream_shows_a_placeholder_then_the_answer_and_links(
    dummy_settings_env, monkeypatch
):
    service, _, _ = _service(monkeypatch)

    events = list(
        service.ask_stream(
            "thu nhập tháng này", [], persona=Persona.LAWYER, data_token="tok"
        )
    )

    assert events[0] == {"type": "status", "text": "Đang xem dữ liệu của bạn..."}
    assert {"type": "chunk", "text": "Tháng này bạn nhận 2.700.000đ."} in events
    done = events[-1]
    assert done["status"] == "staff_data"
    assert done["links"] == [{"label": "Thu nhập", "href": "/lawyer/earnings"}]


def test_no_data_tools_without_a_token_or_for_a_client(dummy_settings_env, monkeypatch):
    for persona, token in [(Persona.CLIENT, "tok"), (Persona.LAWYER, None)]:
        service, _, tokens = _service(monkeypatch)
        # The out-of-scope reply is composed by Gemini; faked here.
        monkeypatch.setattr(
            service.generator,
            "compose_response_stream",
            lambda *a, **k: iter(["Mình chưa hỗ trợ câu này."]),
        )

        response = service.ask("thu nhập tháng này", [], persona=persona, data_token=token)

        assert tokens == []
        assert response.status == AskStatus.OUT_OF_SCOPE
        assert response.links == []


def test_a_lawyer_asking_about_other_lawyers_is_known_to_the_lookup(
    dummy_settings_env, monkeypatch
):
    """Who asks comes from /assistant-data/lawyer/me with the data token:
    the lookup then drops the booking tool and leaves them out. A client
    gets none of it; a failed /me still marks the asker as a lawyer."""
    from src.services import ask_service as ask_module
    from src.services.lawyer_assistant_service import AskingLawyer, LawyerAnswer

    service, _, _ = _service(monkeypatch, intent=AskIntent.LAWYER)
    askers = []

    def _lawyer_answer(*args, asker=None, **kwargs):
        askers.append(asker)
        return LawyerAnswer(
            answer="LS. A", lawyers=[], status="lawyer_info", token_usage=TokenUsage()
        )

    class _Me:
        def __init__(self, token):
            self.token = token

        def get(self, path):
            assert path == "/me"
            if self.token == "broken":
                raise RuntimeError("backend down")
            return {"name": "Nguyễn Minh Tuấn", "slug": "tuan"}

    monkeypatch.setattr(service.lawyer_assistant, "answer", _lawyer_answer)
    monkeypatch.setattr(ask_module, "StaffDataClient", _Me)

    service.ask("luật sư đất đai nào giỏi", [], persona=Persona.LAWYER, data_token="t")
    service.ask("luật sư đất đai nào giỏi", [], persona=Persona.LAWYER, data_token="broken")
    service.ask("luật sư đất đai nào giỏi", [])

    assert askers == [
        AskingLawyer(name="Nguyễn Minh Tuấn", slug="tuan"),
        AskingLawyer(name=None, slug=None),
        None,
    ]


def test_an_admin_reads_the_admin_routes(dummy_settings_env, monkeypatch):
    service, personas, tokens = _service(monkeypatch)

    events = list(
        service.ask_stream("hôm nay cần xử lý gì", [], persona=Persona.ADMIN, data_token="adm")
    )

    assert personas == [Persona.ADMIN]
    assert tokens == ["Bearer adm"]
    assert service.prefixes == [("admin", "/assistant-data/admin")]
    assert events[0] == {"type": "status", "text": "Đang xem số liệu nền tảng..."}
    assert events[-1]["status"] == "staff_data"


def test_an_admin_asking_about_lawyers_gets_no_booking_and_no_lawyer_me(
    dummy_settings_env, monkeypatch
):
    """An admin is not a lawyer: /assistant-data/lawyer/me is never read
    (their token would be refused there); the lookup is told the persona
    and drops the booking tool itself."""
    from src.services import ask_service as ask_module
    from src.services.lawyer_assistant_service import LawyerAnswer

    service, _, _ = _service(monkeypatch, intent=AskIntent.LAWYER)
    calls = []

    def _lawyer_answer(*args, asker=None, persona="client", **kwargs):
        calls.append((asker, persona))
        return LawyerAnswer(
            answer="LS. A", lawyers=[], status="lawyer_info", token_usage=TokenUsage()
        )

    def _no_client(*args, **kwargs):
        raise AssertionError("no data route is read for an admin's lawyer search")

    monkeypatch.setattr(service.lawyer_assistant, "answer", _lawyer_answer)
    monkeypatch.setattr(ask_module, "StaffDataClient", _no_client)

    service.ask("luật sư đất đai nào giỏi", [], persona=Persona.ADMIN, data_token="adm")

    assert calls == [(None, "admin")]
