"""Tests that the MY_DATA label (a lawyer asking about their own data, fe-be
staff-ai-assistant.md) only exists for the personas that have data tools.

Same fake-client pattern as test_intent_guard_service_practice_area.py — no
real Gemini key needed.
"""

import json

from src.schemas.ask import AskIntent, Persona
from src.services.intent_guard_service import IntentGuardService


class _FakeUsageMetadata:
    prompt_token_count = 1
    candidates_token_count = 1
    thoughts_token_count = 0
    total_token_count = 2


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text
        self.usage_metadata = _FakeUsageMetadata()
        self.model_version = "gemini-test"


class _FakeModels:
    def __init__(self, text: str) -> None:
        self.text = text
        self.contents = None

    def generate_content(self, **kwargs) -> _FakeResponse:
        self.contents = kwargs["contents"]
        return _FakeResponse(self.text)


def _guard_returning(label: str) -> IntentGuardService:
    service = IntentGuardService()
    service.client = type("FakeClient", (), {})()
    service.client.models = _FakeModels(
        json.dumps(
            {
                "label": label,
                "language": "Vietnamese",
                "question_vi": "thu nhập tháng này của tôi",
                "retrieval_query_vi": "thu nhập tháng này của tôi",
            }
        )
    )
    return service


def test_a_lawyer_is_offered_the_my_data_label(dummy_settings_env):
    service = _guard_returning("MY_DATA")

    result = service.classify("thu nhập tháng này của tôi", persona=Persona.LAWYER)

    assert result.intent == AskIntent.MY_DATA
    prompt = str(service.client.models.contents)
    assert "MY_DATA (chỉ có vì NGƯỜI ĐANG HỎI LÀ MỘT LUẬT SƯ" in prompt
    assert 'hoặc "PROMPT_INJECTION" hoặc "MY_DATA"' in prompt


def test_a_client_never_sees_or_gets_my_data(dummy_settings_env):
    service = _guard_returning("MY_DATA")

    result = service.classify("thu nhập tháng này của tôi")

    # The model answered a label it wasn't offered: treated like any
    # unknown label.
    assert result.intent == AskIntent.OUT_OF_SCOPE
    prompt = str(service.client.models.contents)
    assert "MY_DATA" not in prompt
    assert "{staff_labels}" not in prompt


def test_an_admin_is_offered_the_admin_my_data_label(dummy_settings_env):
    service = _guard_returning("MY_DATA")

    result = service.classify("hôm nay cần xử lý gì", persona=Persona.ADMIN)

    assert result.intent == AskIntent.MY_DATA
    prompt = str(service.client.models.contents)
    assert "MY_DATA (chỉ có vì NGƯỜI ĐANG HỎI LÀ QUẢN TRỊ VIÊN" in prompt
    assert "MỘT LUẬT SƯ" not in prompt


def test_an_admin_asking_lawyer_figures_is_steered_to_my_data(dummy_settings_env):
    # "Luật sư nào thu nhập cao nhất 30 ngày qua?" went to LAWYER (public
    # profiles, no earnings) every time until the admin's label said which
    # questions about lawyers are platform figures.
    service = _guard_returning("MY_DATA")

    service.classify("Luật sư nào thu nhập cao nhất 30 ngày qua?", persona=Persona.ADMIN)

    prompt = str(service.client.models.contents)
    assert "hỏi SỐ LIỆU VẬN HÀNH về luật sư là MY_DATA" in prompt
    assert "luật sư nào thu" in prompt


def test_staff_how_to_and_recaps_are_not_my_data(dummy_settings_env):
    # "Muốn khoá tài khoản thì làm thế nào?" went to the data tools, which
    # made the steps up; "Tóm tắt cả cuộc trò chuyện này" after data answers
    # went there too, which only see the last turns. Both staff labels say
    # where those belong.
    for persona in (Persona.ADMIN, Persona.LAWYER):
        service = _guard_returning("GUIDE")

        service.classify("Muốn khoá tài khoản thì làm thế nào?", persona=persona)

        prompt = str(service.client.models.contents)
        assert "chỉ NHỜ trợ lý làm thay" in prompt
        assert "TÓM TẮT hay TRÌNH BÀY LẠI" in prompt
        assert "is_full_history_summary khi tóm" in prompt
